cmake_minimum_required(VERSION 3.18)

project(md5sieve LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(md5sieve
    src/main.cu
    src/sieve.cu
)

target_include_directories(md5sieve PRIVATE src)
set_property(TARGET md5sieve PROPERTY CUDA_ARCHITECTURES 50)
