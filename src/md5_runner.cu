#include "cuda_utils.cuh"
#include "md5_runner.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <sstream>

InputCandidate make_sequential_candidate(std::uint64_t value) {
    std::ostringstream text;
    text << std::hex << std::setfill('0') << std::nouppercase << std::setw(8) << 0u
         << std::setw(8) << 0u << std::setw(8)
         << static_cast<std::uint32_t>((value >> 32) & 0xffffffffULL) << std::setw(8)
         << static_cast<std::uint32_t>(value & 0xffffffffULL);
    return input_candidate_from_string32(text.str());
}

Md5RunResult run_md5_kernel(const std::vector<InputCandidate>& input, int threads_per_block) {
    Md5RunResult result{};
    result.digests.resize(input.size());

    if (input.empty()) {
        return result;
    }

    InputCandidate* device_input = nullptr;
    InputCandidate* device_output = nullptr;

    const std::size_t input_byte_count = input.size() * sizeof(InputCandidate);
    const std::size_t output_byte_count = result.digests.size() * sizeof(InputCandidate);

    CUDA_CHECK(cudaMalloc(&device_input, input_byte_count));
    CUDA_CHECK(cudaMalloc(&device_output, output_byte_count));
    CUDA_CHECK(cudaMemcpy(device_input, input.data(), input_byte_count, cudaMemcpyHostToDevice));

    const int block_count = static_cast<int>((input.size() + static_cast<std::size_t>(threads_per_block) - 1u) /
                                             static_cast<std::size_t>(threads_per_block));

    auto start = std::chrono::steady_clock::now();
    md5_kernel<<<block_count, threads_per_block>>>(device_input, device_output, input.size());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(result.digests.data(), device_output, output_byte_count, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));

    result.elapsed_seconds = std::chrono::duration<double>(end - start).count();
    return result;
}
