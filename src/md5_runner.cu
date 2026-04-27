#include "cuda_utils.cuh"
#include "md5_runner.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

Candidate make_sequential_candidate(std::uint64_t value) {
    // Hand-rolled lowercase hex formatter: produces "<16 zeroes><16 hex digits of value>".
    // Avoids the std::ostringstream/iomanip allocation path, which dominated host-side cost
    // when called once per candidate per outer iteration.
    static constexpr char kHexDigits[] = "0123456789abcdef";
    Candidate result{};
    std::memset(result.text, '0', 16);
    for (int i = 0; i < 16; ++i) {
        const auto nibble = static_cast<unsigned>((value >> ((15 - i) * 4)) & 0xfU);
        result.text[16 + i] = kHexDigits[nibble];
    }
    return result;
}

namespace {

cudaEvent_t to_event(void* opaque) {
    return reinterpret_cast<cudaEvent_t>(opaque);
}

}  // namespace

Md5Runner::Md5Runner(std::size_t capacity, int threads_per_block)
    : capacity_(capacity), threads_per_block_(threads_per_block) {
    if (capacity_ == 0u) {
        throw std::invalid_argument("Md5Runner capacity must be > 0");
    }
    if (threads_per_block_ <= 0) {
        throw std::invalid_argument("Md5Runner threads_per_block must be > 0");
    }

    const std::size_t bytes = capacity_ * sizeof(Candidate);
    CUDA_CHECK(cudaHostAlloc(&host_input_, bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&host_output_, bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&device_input_, bytes));
    CUDA_CHECK(cudaMalloc(&device_output_, bytes));

    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&stop_event));
    start_event_ = start_event;
    stop_event_ = stop_event;
}

Md5Runner::~Md5Runner() {
    if (start_event_ != nullptr) {
        cudaEventDestroy(to_event(start_event_));
    }
    if (stop_event_ != nullptr) {
        cudaEventDestroy(to_event(stop_event_));
    }
    if (device_output_ != nullptr) {
        cudaFree(device_output_);
    }
    if (device_input_ != nullptr) {
        cudaFree(device_input_);
    }
    if (host_output_ != nullptr) {
        cudaFreeHost(host_output_);
    }
    if (host_input_ != nullptr) {
        cudaFreeHost(host_input_);
    }
}

double Md5Runner::run(std::size_t count) {
    if (count == 0u) {
        return 0.0;
    }
    if (count > capacity_) {
        throw std::invalid_argument("Md5Runner::run count exceeds capacity");
    }

    const std::size_t bytes = count * sizeof(Candidate);
    const int block_count = static_cast<int>(
        (count + static_cast<std::size_t>(threads_per_block_) - 1u) /
        static_cast<std::size_t>(threads_per_block_));

    CUDA_CHECK(cudaMemcpy(device_input_, host_input_, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(to_event(start_event_)));
    md5_kernel<<<block_count, threads_per_block_>>>(device_input_, device_output_, count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(to_event(stop_event_)));
    CUDA_CHECK(cudaEventSynchronize(to_event(stop_event_)));
    CUDA_CHECK(cudaMemcpy(host_output_, device_output_, bytes, cudaMemcpyDeviceToHost));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, to_event(start_event_),
                                    to_event(stop_event_)));
    return static_cast<double>(elapsed_ms) / 1000.0;
}

Md5RunResult Md5Runner::run(const std::vector<Candidate>& input) {
    Md5RunResult result{};
    result.digests.resize(input.size());
    if (input.empty()) {
        return result;
    }

    if (input.size() > capacity_) {
        throw std::invalid_argument("Md5Runner::run input exceeds capacity");
    }

    std::memcpy(host_input_, input.data(), input.size() * sizeof(Candidate));
    result.elapsed_seconds = run(input.size());
    std::memcpy(result.digests.data(), host_output_, input.size() * sizeof(Candidate));
    return result;
}

Md5RunResult run_md5_kernel(const std::vector<Candidate>& input, int threads_per_block) {
    Md5RunResult result{};
    result.digests.resize(input.size());
    if (input.empty()) {
        return result;
    }
    Md5Runner runner(input.size(), threads_per_block);
    return runner.run(input);
}
