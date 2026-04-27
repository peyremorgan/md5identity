#include "cuda_utils.cuh"
#include "md5_reference.hpp"
#include "md5_runner.hpp"
#include "sieve.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Md5Vector {
    std::string text;
    std::string digest_hex;
};

InputCandidate candidate_from_text(std::string_view text) {
    return input_candidate_from_string32(std::string(text));
}

bool check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << message << '\n';
        return false;
    }
    return true;
}

}  // namespace

int main() {
    bool ok = true;

    const std::vector<Md5Vector> reference_vectors = {
        {"00000000000000000000000000000000", "cd9e459ea708a948d5c2f5a6ca8838cf"},
        {"00000000000000000000000000000001", "e629f196dc612509ea9a61df552423a0"},
        {"abcdefghijklmnopqrstuvwxyzABCDEF", "dd2596a4d6ab3b9da8e7b19d448cf35a"},
        {"0123456789abcdef0123456789abcdef", "8516ac99dc60603295de7bdb6a153530"},
    };

    for (const Md5Vector& vector : reference_vectors) {
        const InputCandidate input = candidate_from_text(vector.text);
        const InputCandidate expected = hash_from_hex32(vector.digest_hex);
        const InputCandidate actual = md5_reference::md5_digest(input);
        ok &= check(same_hash(expected, actual),
                    "Reference digest mismatch for payload: " + vector.text +
                        " expected=" + vector.digest_hex +
                        " actual=" + hash_to_hex32(actual));
    }

    const std::vector<Md5Vector> rfc_vectors = {
        {"", "d41d8cd98f00b204e9800998ecf8427e"},
        {"a", "0cc175b9c0f1b6a831c399e269772661"},
        {"abc", "900150983cd24fb0d6963f7d28e17f72"},
        {"message digest", "f96b697d7cb7938d525a2f31aaf161d0"},
        {"abcdefghijklmnopqrstuvwxyz", "c3fcd3d76192e4007dfb496cca67e13b"},
        {"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
         "d174ab98d277d9f5a5611c2c9f419d9f"},
        {"12345678901234567890123456789012345678901234567890123456789012345678901234567890",
         "57edf4a22be3c955ac49da2e2107b67a"},
    };

    for (const Md5Vector& vector : rfc_vectors) {
        const InputCandidate expected = hash_from_hex32(vector.digest_hex);
        const InputCandidate actual = md5_reference::md5_digest(vector.text);
        ok &= check(same_hash(expected, actual),
                    "RFC vector mismatch for payload: " + vector.text +
                        " expected=" + vector.digest_hex +
                        " actual=" + hash_to_hex32(actual));
    }

    const InputCandidate generated = make_sequential_candidate(0x1234abcd55aaeeffULL);
    ok &= check(input_candidate_to_string32(generated) == "00000000000000001234abcd55aaeeff",
                "Sequential candidate formatting mismatch");

    std::vector<InputCandidate> gpu_inputs = {
        candidate_from_text("00000000000000000000000000000000"),
        candidate_from_text("00000000000000000000000000000001"),
        candidate_from_text("abcdefghijklmnopqrstuvwxyzABCDEF"),
        candidate_from_text("0123456789abcdef0123456789abcdef"),
        make_sequential_candidate(0x0000000000000002ULL),
        make_sequential_candidate(0x00000000000000ffULL),
        make_sequential_candidate(0x0000000000000100ULL),
        make_sequential_candidate(0x0000000100000000ULL),
        make_sequential_candidate(0xffffffffffffffffULL),
        make_sequential_candidate(0x123456789abcdef0ULL),
        make_sequential_candidate(0x123456789abcdef1ULL),
        make_sequential_candidate(0x123456789abcdef2ULL),
        make_sequential_candidate(0x123456789abcdef3ULL),
    };

    gpu_inputs[0].difficulty = 3;
    gpu_inputs[1].difficulty = 7;

    const Md5RunResult gpu_result = run_md5_kernel(gpu_inputs, 256);
    ok &= check(gpu_result.digests.size() == gpu_inputs.size(), "GPU digest vector size mismatch");
    ok &= check(gpu_result.elapsed_seconds >= 0.0, "GPU elapsed time should be non-negative");

    for (std::size_t index = 0; index < gpu_inputs.size(); ++index) {
        const InputCandidate expected = md5_reference::md5_digest(gpu_inputs[index]);
        ok &= check(same_hash(expected, gpu_result.digests[index]),
                    "GPU digest mismatch at index " + std::to_string(index) +
                        " payload=" + input_candidate_to_string32(gpu_inputs[index]) +
                        " expected=" + hash_to_hex32(expected) +
                        " actual=" + hash_to_hex32(gpu_result.digests[index]));
        ok &= check(input_candidate_to_string32(gpu_result.digests[index]) ==
                        input_candidate_to_string32(gpu_inputs[index]),
                    "GPU output text mismatch at index " + std::to_string(index));
        ok &= check(gpu_result.digests[index].difficulty == gpu_inputs[index].difficulty,
                    "GPU output difficulty mismatch at index " + std::to_string(index));
    }

    const Md5RunResult empty_result = run_md5_kernel({}, 256);
    ok &= check(empty_result.digests.empty(), "Empty GPU run should return no digests");

    // Non-block-multiple count to validate grid-stride loop edge case.
    constexpr std::size_t stride_count = 300u;
    std::vector<InputCandidate> stride_inputs;
    stride_inputs.reserve(stride_count);
    for (std::size_t idx = 0; idx < stride_count; ++idx) {
        stride_inputs.push_back(make_sequential_candidate(idx));
    }
    const Md5RunResult stride_result = run_md5_kernel(stride_inputs, 256);
    ok &= check(stride_result.digests.size() == stride_count, "Stride test digest vector size mismatch");
    for (std::size_t idx = 0; idx < stride_count; ++idx) {
        const InputCandidate expected = md5_reference::md5_digest(stride_inputs[idx]);
        ok &= check(same_hash(expected, stride_result.digests[idx]),
                    "Stride test digest mismatch at index " + std::to_string(idx) +
                        " expected=" + hash_to_hex32(expected) +
                        " actual=" + hash_to_hex32(stride_result.digests[idx]));
    }

    CUDA_CHECK(cudaDeviceReset());
    if (!ok) {
        return EXIT_FAILURE;
    }

    std::cout << "MD5 tests passed\n";
    return EXIT_SUCCESS;
}
