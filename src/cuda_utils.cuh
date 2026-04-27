#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>

inline void cuda_check(cudaError_t error, const char* call, const char* file, int line) {
    if (error != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(error) << " in " << call << " at "
                  << file << ":" << line << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)
