#pragma once

#include "sieve.cuh"

#include <cstddef>
#include <cstdint>
#include <vector>

struct Md5RunResult {
    std::vector<InputCandidate> digests;
    double elapsed_seconds{};
};

InputCandidate make_sequential_candidate(std::uint64_t value);
Md5RunResult run_md5_kernel(const std::vector<InputCandidate>& input, int threads_per_block = 256);
