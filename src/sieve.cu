#include "sieve.cuh"

__global__ void identity_kernel(const Candidate* input, Candidate* output, std::size_t count) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

    for (std::size_t i = index; i < count; i += stride) {
        output[i] = input[i];
    }
}
