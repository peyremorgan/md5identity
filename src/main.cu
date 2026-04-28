#include "cuda_utils.cuh"
#include "md5_runner.hpp"
#include "post_process.hpp"
#include "sieve.cuh"

#include <cuda_runtime.h>

#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr unsigned int kDefaultCandidateCount = 20u;
constexpr int kDefaultThreadsPerBlock = 256;
constexpr unsigned int kDefaultDifficulty = 16u;
constexpr const char* kVersionString = "md5sieve dev";
volatile std::sig_atomic_t g_stop_requested = 0;

void on_sigint(int) {
    g_stop_requested = 1;
}

void print_usage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [options]\n"
              << "Options:\n"
              << "  -o, --offset <value>      Starting candidate offset (default: 0)\n"
              << "  -n, --parallel <value>    Candidate count as power-of-two exponent (default: "
              << kDefaultCandidateCount << ", meaning " << (1u << kDefaultCandidateCount)
              << " candidates)\n"
              << "  -d, --difficulty <value>  Match difficulty in common leading bits, 1..128"
              << " (default: " << kDefaultDifficulty << ")\n"
              << "  -i, --iterations <value>  Outer iterations to run (default: infinite)\n"
              << "  -b, --block-size <value>  CUDA threads per block, 32..1024 (default: "
              << kDefaultThreadsPerBlock << ")\n"
              << "      --help                Show this help message\n"
              << "      --version             Show version information\n";
}

void print_version() {
    std::cout << kVersionString << "\n";
}

bool parse_u64_arg(const char* value_text, std::uint64_t& value) {
    char* parse_end = nullptr;
    const unsigned long long parsed = std::strtoull(value_text, &parse_end, 0);
    if (parse_end == value_text || *parse_end != '\0') {
        return false;
    }
    value = static_cast<std::uint64_t>(parsed);
    return true;
}

bool parse_size_arg(const char* value_text, std::size_t& value) {
    std::uint64_t parsed = 0;
    if (!parse_u64_arg(value_text, parsed) || parsed == 0u) {
        return false;
    }
    value = static_cast<std::size_t>(parsed);
    return true;
}

bool parse_exponent_arg(const char* value_text, unsigned int& value) {
    std::uint64_t parsed = 0;
    if (!parse_u64_arg(value_text, parsed) || parsed > 63u) {
        return false;
    }
    value = static_cast<unsigned int>(parsed);
    return true;
}

bool parse_difficulty_arg(const char* value_text, unsigned int& value) {
    char* parse_end = nullptr;
    const unsigned long parsed = std::strtoul(value_text, &parse_end, 0);
    if (parse_end == value_text || *parse_end != '\0' || parsed < 1u || parsed > 128u) {
        return false;
    }
    value = static_cast<unsigned int>(parsed);
    return true;
}

bool parse_block_size_arg(const char* value_text, int& value) {
    char* parse_end = nullptr;
    const unsigned long parsed = std::strtoul(value_text, &parse_end, 0);
    if (parse_end == value_text || *parse_end != '\0' || parsed < 32u || parsed > 1024u ||
        (parsed % 32u) != 0u) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_sigint);

    std::uint64_t offset = 0;
    unsigned int candidate_exponent = kDefaultCandidateCount;
    unsigned int difficulty = kDefaultDifficulty;
    std::size_t outer_iterations = 0;
    bool has_iteration_limit = false;
    int threads_per_block = kDefaultThreadsPerBlock;

    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];

        if (arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }

        if (arg == "--version") {
            print_version();
            return 0;
        }

        if (arg == "-o" || arg == "--offset") {
            if (index + 1 >= argc || !parse_u64_arg(argv[index + 1], offset)) {
                std::cerr << "Invalid offset: "
                          << ((index + 1 < argc) ? argv[index + 1] : "<missing>") << "\n";
                return 1;
            }
            ++index;
            continue;
        }

        if (arg == "-n" || arg == "--parallel") {
            if (index + 1 >= argc || !parse_exponent_arg(argv[index + 1], candidate_exponent)) {
                std::cerr << "Invalid parallel exponent (must be 0..63): "
                          << ((index + 1 < argc) ? argv[index + 1] : "<missing>") << "\n";
                return 1;
            }
            ++index;
            continue;
        }

        if (arg == "-d" || arg == "--difficulty") {
            if (index + 1 >= argc || !parse_difficulty_arg(argv[index + 1], difficulty)) {
                std::cerr << "Invalid difficulty: "
                          << ((index + 1 < argc) ? argv[index + 1] : "<missing>") << "\n";
                return 1;
            }
            ++index;
            continue;
        }

        if (arg == "-i" || arg == "--iterations") {
            if (index + 1 >= argc || !parse_size_arg(argv[index + 1], outer_iterations)) {
                std::cerr << "Invalid iterations: "
                          << ((index + 1 < argc) ? argv[index + 1] : "<missing>") << "\n";
                return 1;
            }
            has_iteration_limit = true;
            ++index;
            continue;
        }

        if (arg == "-b" || arg == "--block-size") {
            if (index + 1 >= argc || !parse_block_size_arg(argv[index + 1], threads_per_block)) {
                std::cerr << "Invalid block size (must be a multiple of 32 in 32..1024): "
                          << ((index + 1 < argc) ? argv[index + 1] : "<missing>") << "\n";
                return 1;
            }
            ++index;
            continue;
        }

        std::cerr << "Unknown argument: " << arg << "\n";
        print_usage(argv[0]);
        return 1;
    }

    const std::size_t candidate_count = static_cast<std::size_t>(1) << candidate_exponent;
    Md5Runner runner(candidate_count, threads_per_block);

    // Pinned-memory view used as the kernel's persistent scratch input.
    Candidate* const host_input = runner.host_input();

    std::uint64_t value = offset;
    for (std::size_t i = 0; i < candidate_count; ++i, ++value) {
        host_input[i] = make_sequential_candidate(value);
        host_input[i].difficulty = static_cast<char>(difficulty);
    }

    std::uint8_t difficulty_floor = static_cast<std::uint8_t>(difficulty);
    std::vector<Candidate> initial_input(host_input, host_input + candidate_count);
    double total_elapsed_seconds = 0.0;
    constexpr int kStatusLineCount = 6;
    bool status_block_written = false;
    std::string best_input_line = "<none>";
    std::string best_hash_line = "<none>";

    const std::size_t vram_bytes = 2u * candidate_count * sizeof(Candidate);
    const double vram_mib = static_cast<double>(vram_bytes) / (1024.0 * 1024.0);
    std::cout << "Candidates: " << candidate_count << "\n"
              << "VRAM estimate: " << vram_mib << " MiB\n"
              << std::flush;

    auto write_status_block = [&](std::size_t iteration_value, unsigned int difficulty_value,
                                  double elapsed_seconds) {
        if (status_block_written) {
            std::cout << "\x1b[" << kStatusLineCount << "A";
        }

        const double hashes = static_cast<double>(candidate_count) *
                              static_cast<double>(kSelfIterations);
        const double mhs = elapsed_seconds > 0.0
                               ? (hashes / elapsed_seconds) / 1.0e6
                               : 0.0;

        std::cout << "\x1b[2K\rIteration: " << iteration_value << "\n"
              << "\x1b[2K\rDifficulty: " << difficulty_value << "\n"
                  << "\x1b[2K\rElapsed kernel time: " << elapsed_seconds << " s ("
                  << mhs << " MH/s upper bound)\n"
                  << "\x1b[2K\rBest input: " << best_input_line << "\n"
                  << "\x1b[2K\rBest hash:  " << best_hash_line << "\n"
                  << "\x1b[2K\r\n"
                  << std::flush;

        status_block_written = true;
    };

    write_status_block(0u, static_cast<unsigned int>(difficulty_floor), 0.0);

    for (std::size_t pass = 0;
         !g_stop_requested && (!has_iteration_limit || pass < outer_iterations);
         ++pass) {
        const std::size_t iteration_value = display_iteration_from_pass(pass);
        const double elapsed_seconds = runner.run(candidate_count);
        const Candidate* const host_output = runner.host_output();
        total_elapsed_seconds += elapsed_seconds;

        const MaxDifficultyResult max_result =
            find_max_difficulty_candidate(host_output, candidate_count);

        if (!max_result.found) {
            write_status_block(iteration_value,
                               static_cast<unsigned int>(difficulty_floor),
                               elapsed_seconds);
            break;
        }

        const bool pass_succeeded = max_result.difficulty > 0u;
        if (pass_succeeded) {
            const Candidate& best = host_output[max_result.index];
            best_input_line = input_candidate_to_string32(best);
            best_hash_line = hash_to_hex32(best);
        }

        write_status_block(
            iteration_value,
            static_cast<unsigned int>(pass_succeeded ? max_result.difficulty : difficulty_floor),
            elapsed_seconds);

        const bool has_next_iteration =
            !g_stop_requested && (!has_iteration_limit || (pass + 1) < outer_iterations);
        if (has_next_iteration) {
            if (pass_succeeded) {
                difficulty_floor = next_difficulty_floor(max_result.difficulty);
                std::memcpy(host_input, host_output,
                            candidate_count * sizeof(Candidate));
            } else {
                std::memcpy(host_input, initial_input.data(),
                            candidate_count * sizeof(Candidate));
            }
            set_all_candidate_difficulties(host_input, candidate_count, difficulty_floor);
        }
    }

    if (candidate_count > 0u) {
        std::cout << "Total kernel time: " << total_elapsed_seconds << " s\n";
    }

    CUDA_CHECK(cudaDeviceReset());
    return 0;
}
