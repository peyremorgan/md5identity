#include "cuda_utils.cuh"
#include "sieve.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

Candidate make_sequential_candidate(std::uint64_t value) {
    Candidate candidate{};
    candidate.x = 0u;
    candidate.y = 0u;
    candidate.z = static_cast<std::uint32_t>((value >> 32) & 0xffffffffULL);
    candidate.w = static_cast<std::uint32_t>(value & 0xffffffffULL);
    return candidate;
}

bool same_candidate(const Candidate& lhs, const Candidate& rhs) {
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z && lhs.w == rhs.w;
}

}  // namespace

int main(int argc, char** argv) {
    constexpr std::size_t candidate_count = 1u << 20;
    constexpr int threads_per_block = 256;

    std::uint64_t offset = 0;
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [offset]\n";
        return 1;
    }

    if (argc == 2) {
        char* parse_end = nullptr;
        offset = std::strtoull(argv[1], &parse_end, 0);
        if (parse_end == argv[1] || *parse_end != '\0') {
            std::cerr << "Invalid offset: " << argv[1] << "\n";
            return 1;
        }
    }

    std::vector<Candidate> host_input(candidate_count);
    std::vector<Candidate> host_output(candidate_count);

    std::uint64_t value = offset;
    for (std::size_t i = 0; i < candidate_count; ++i, ++value) {
        host_input[i] = make_sequential_candidate(value);
    }

    Candidate* device_input = nullptr;
    Candidate* device_output = nullptr;

    std::size_t byte_count = candidate_count * sizeof(Candidate);
    CUDA_CHECK(cudaMalloc(&device_input, byte_count));
    CUDA_CHECK(cudaMalloc(&device_output, byte_count));

    CUDA_CHECK(cudaMemcpy(device_input, host_input.data(), byte_count, cudaMemcpyHostToDevice));

    int block_count = static_cast<int>((candidate_count + threads_per_block - 1) / threads_per_block);

    auto start = std::chrono::steady_clock::now();
    identity_kernel<<<block_count, threads_per_block>>>(device_input, device_output, candidate_count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(host_output.data(), device_output, byte_count, cudaMemcpyDeviceToHost));

    std::size_t verified = 0;
    for (std::size_t i = 0; i < candidate_count; ++i) {
        if (same_candidate(host_input[i], host_output[i])) {
            ++verified;
        }
    }

    std::chrono::duration<double> elapsed = end - start;
    double throughput = static_cast<double>(candidate_count) / elapsed.count();

    std::cout << "OK: " << verified << "/" << candidate_count << " candidates round-tripped\n";
    std::cout << "Elapsed kernel time: " << elapsed.count() << " s\n";
    std::cout << "Throughput: " << throughput << " candidates/s\n";

    std::cout << "Sample output:\n";
    for (std::size_t i = 0; i < 5 && i < host_output.size(); ++i) {
        std::cout << "  [" << i << "] " << candidate_to_hex32(host_output[i]) << "\n";
    }

    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaDeviceReset());

    return (verified == candidate_count) ? 0 : 1;
}
