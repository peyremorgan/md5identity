cmake_minimum_required(VERSION 3.18)

project(md5sieve LANGUAGES CXX CUDA)

enable_testing()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(md5core
    src/md5_runner.cu
    src/sieve.cu
)

target_include_directories(md5core PUBLIC src)
set_property(TARGET md5core PROPERTY CUDA_ARCHITECTURES 50)

target_compile_options(md5core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra -Xptxas=-v -lineinfo>
)

add_executable(md5sieve
    src/main.cu
)

target_link_libraries(md5sieve PRIVATE md5core)
set_property(TARGET md5sieve PROPERTY CUDA_ARCHITECTURES 50)

target_compile_options(md5sieve PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

add_executable(md5_tests
    tests/md5_tests.cu
)

target_link_libraries(md5_tests PRIVATE md5core)
set_property(TARGET md5_tests PROPERTY CUDA_ARCHITECTURES 50)

target_compile_options(md5_tests PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

add_test(NAME md5_tests COMMAND md5_tests)
