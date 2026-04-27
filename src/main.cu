#include "cuda_utils.cuh"
#include "md5_reference.hpp"
#include "md5_runner.hpp"
#include "sieve.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kDefaultCandidateCount = 1u << 20;
constexpr int kThreadsPerBlock = 256;
constexpr unsigned int kDefaultDifficulty = 1u;
constexpr const char* kVersionString = "md5sieve dev";

void print_usage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [options]\n"
              << "Options:\n"
              << "  -o, --offset <value>      Starting candidate offset (default: 0)\n"
              << "  -n, --parallel <value>    Number of candidate inputs to hash (default: "
              << kDefaultCandidateCount << ")\n"
              << "  -d, --difficulty <value>  Match difficulty in common leading bits, 1..128"
              << " (default: " << kDefaultDifficulty << ")\n"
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

bool parse_difficulty_arg(const char* value_text, unsigned int& value) {
    char* parse_end = nullptr;
    const unsigned long parsed = std::strtoul(value_text, &parse_end, 0);
    if (parse_end == value_text || *parse_end != '\0' || parsed < 1u || parsed > 128u) {
        return false;
    }
    value = static_cast<unsigned int>(parsed);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::uint64_t offset = 0;
    std::size_t candidate_count = kDefaultCandidateCount;
    unsigned int difficulty = kDefaultDifficulty;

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
            if (index + 1 >= argc || !parse_size_arg(argv[index + 1], candidate_count)) {
                std::cerr << "Invalid candidate_count: "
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

        std::cerr << "Unknown argument: " << arg << "\n";
        print_usage(argv[0]);
        return 1;
    }

    std::vector<Candidate> host_input(candidate_count);

    std::uint64_t value = offset;
    for (std::size_t i = 0; i < candidate_count; ++i, ++value) {
        host_input[i] = make_sequential_candidate(value);
        host_input[i].difficulty = static_cast<char>(difficulty);
    }

    Md5RunResult run_result = run_md5_kernel(host_input, kThreadsPerBlock);
    const std::vector<Candidate>& host_output = run_result.digests;

    std::size_t verified = 0;
    std::size_t matches = 0;
    for (std::size_t i = 0; i < candidate_count; ++i) {
        const Candidate expected = md5_reference::md5_digest(host_input[i]);
        if (same_hash(expected, host_output[i])) {
            ++verified;
            if (candidate_is_match(host_output[i])) {
                ++matches;
            }
            continue;
        }

        std::cerr << "Mismatch at index " << i << " for payload "
                  << input_candidate_to_string32(host_input[i]) << "\n";
        std::cerr << "  expected: " << hash_to_hex32(expected) << "\n";
        std::cerr << "  actual:   " << hash_to_hex32(host_output[i]) << "\n";
        CUDA_CHECK(cudaDeviceReset());
        return 1;
    }

    const double throughput = static_cast<double>(candidate_count) / run_result.elapsed_seconds;

    std::cout << "OK: " << verified << "/" << candidate_count << " digests validated\n";
    std::cout << "Matches at difficulty " << difficulty << ": " << matches << "\n";
    std::cout << "Elapsed kernel time: " << run_result.elapsed_seconds << " s\n";
    std::cout << "Throughput: " << throughput << " candidates/s\n";

    std::cout << "Sample output:\n";
    for (std::size_t i = 0; i < 5 && i < host_output.size(); ++i) {
        std::cout << "  [" << i << "] " << hash_to_hex32(host_output[i]) << "\n";
    }

    CUDA_CHECK(cudaDeviceReset());
    return (verified == candidate_count) ? 0 : 1;
}
