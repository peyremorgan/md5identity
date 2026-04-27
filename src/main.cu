#include "cuda_utils.cuh"
#include "md5_reference.hpp"
#include "md5_runner.hpp"
#include "sieve.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    constexpr std::size_t default_candidate_count = 1u << 20;
    constexpr int threads_per_block = 256;
    constexpr unsigned int default_difficulty = 1u;

    std::uint64_t offset = 0;
    std::size_t candidate_count = default_candidate_count;
    unsigned int difficulty = default_difficulty;
    if (argc > 4) {
        std::cerr << "Usage: " << argv[0] << " [offset] [candidate_count] [difficulty]\n";
        return 1;
    }

    if (argc >= 2) {
        char* parse_end = nullptr;
        offset = std::strtoull(argv[1], &parse_end, 0);
        if (parse_end == argv[1] || *parse_end != '\0') {
            std::cerr << "Invalid offset: " << argv[1] << "\n";
            return 1;
        }
    }

    if (argc >= 3) {
        char* parse_end = nullptr;
        const unsigned long long parsed_count = std::strtoull(argv[2], &parse_end, 0);
        if (parse_end == argv[2] || *parse_end != '\0' || parsed_count == 0u) {
            std::cerr << "Invalid candidate_count: " << argv[2] << "\n";
            return 1;
        }
        candidate_count = static_cast<std::size_t>(parsed_count);
    }

    if (argc == 4) {
        char* parse_end = nullptr;
        const unsigned long parsed_difficulty = std::strtoul(argv[3], &parse_end, 0);
        if (parse_end == argv[3] || *parse_end != '\0' || parsed_difficulty < 1u ||
            parsed_difficulty > 128u) {
            std::cerr << "Invalid difficulty: " << argv[3] << "\n";
            return 1;
        }
        difficulty = static_cast<unsigned int>(parsed_difficulty);
    }

    std::vector<Candidate> host_input(candidate_count);

    std::uint64_t value = offset;
    for (std::size_t i = 0; i < candidate_count; ++i, ++value) {
        host_input[i] = make_sequential_candidate(value);
        host_input[i].difficulty = static_cast<char>(difficulty);
    }

    Md5RunResult run_result = run_md5_kernel(host_input, threads_per_block);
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
