#include "cuda_utils.cuh"
#include "md5_reference.hpp"
#include "md5_runner.hpp"
#include "post_process.hpp"
#include "sieve.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Md5Vector {
    std::string text;
    std::string digest_hex;
};

Candidate candidate_from_text(std::string_view text) {
    return input_candidate_from_string32(std::string(text));
}

bool check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << message << '\n';
        return false;
    }
    return true;
}

// Host oracle that mirrors the kernel's difficulty metric: interpret both the
// text and the hash as 32-char lowercase hex strings (i.e. two 128-bit
// numbers in big-endian form) and count the number of common leading bits.
// Returns 128 if the two values are equal. Assumes valid hex; otherwise the
// result is unspecified but bounded.
std::uint32_t kernel_common_leading_bits(const Candidate& value) {
    auto nibble = [](char ch) -> std::uint32_t {
        const std::uint32_t c = static_cast<unsigned char>(ch);
        return (c & 0x0fu) + ((c & 0x40u) >> 6) * 9u;
    };
    for (std::size_t hex_index = 0; hex_index < 32; ++hex_index) {
        const std::uint32_t t = nibble(value.text[hex_index]);
        const std::uint32_t h = nibble(value.hash[hex_index]);
        const std::uint32_t diff = t ^ h;
        if (diff != 0u) {
            std::uint32_t bits = static_cast<std::uint32_t>(hex_index) * 4u;
            for (int bit = 3; bit >= 0; --bit) {
                if (((diff >> bit) & 0x1u) != 0u) {
                    return bits;
                }
                ++bits;
            }
        }
    }
    return 128u;
}

Candidate simulate_iterative_kernel(const Candidate& seed) {
    const std::uint32_t floor = static_cast<std::uint32_t>(
        static_cast<std::uint8_t>(seed.difficulty));

    Candidate state = seed;
    for (int iteration = 0; iteration < kSelfIterations; ++iteration) {
        Candidate digest = md5_reference::md5_digest(state);
        const std::uint32_t matching = kernel_common_leading_bits(digest);

        if (matching >= floor) {
            digest.difficulty = static_cast<char>(matching);
            return digest;
        }

        if (iteration + 1 < kSelfIterations) {
            state = input_candidate_from_string32(hash_to_hex32(digest));
            state.difficulty = seed.difficulty;
        } else {
            digest.difficulty = static_cast<char>(0);
            return digest;
        }
    }

    return seed;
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
        const Candidate input = candidate_from_text(vector.text);
        const Candidate expected = hash_from_hex32(vector.digest_hex);
        const Candidate actual = md5_reference::md5_digest(input);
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
        const Candidate expected = hash_from_hex32(vector.digest_hex);
        const Candidate actual = md5_reference::md5_digest(vector.text);
        ok &= check(same_hash(expected, actual),
                    "RFC vector mismatch for payload: " + vector.text +
                        " expected=" + vector.digest_hex +
                        " actual=" + hash_to_hex32(actual));
    }

    const Candidate generated = make_sequential_candidate(0x1234abcd55aaeeffULL);
    ok &= check(input_candidate_to_string32(generated) == "00000000000000001234abcd55aaeeff",
                "Sequential candidate formatting mismatch");

    Candidate all_zero_match{};
    all_zero_match.difficulty = static_cast<char>(128);
    const Candidate all_zero_hash = hash_from_hex32("00000000000000000000000000000000");
    std::memcpy(all_zero_match.hash, all_zero_hash.hash, sizeof(all_zero_match.hash));
    ok &= check(common_leading_bits(all_zero_match) == 128u,
                "Common leading bits should be 128 for identical zero bytes");
    ok &= check(candidate_is_match(all_zero_match),
                "All-zero candidate should satisfy difficulty 128");

    Candidate three_bit_match{};
    three_bit_match.difficulty = static_cast<char>(3);
    std::memset(three_bit_match.text, 0, sizeof(three_bit_match.text));
    const Candidate three_bit_hash = hash_from_hex32("10000000000000000000000000000000");
    std::memcpy(three_bit_match.hash, three_bit_hash.hash, sizeof(three_bit_match.hash));
    ok &= check(common_leading_bits(three_bit_match) == 3u,
                "Common leading bits should stop at the first differing bit");
    ok &= check(candidate_is_match(three_bit_match),
                "Three-bit prefix should satisfy difficulty 3");
    three_bit_match.difficulty = static_cast<char>(4);
    ok &= check(!candidate_is_match(three_bit_match),
                "Three-bit prefix should not satisfy difficulty 4");

    const MaxDifficultyResult empty_max = find_max_difficulty_candidate({});
    ok &= check(!empty_max.found, "Empty difficulty scan should not report a candidate");

    std::vector<Candidate> difficulty_probe(4);
    difficulty_probe[0].difficulty = static_cast<char>(3);
    difficulty_probe[1].difficulty = static_cast<char>(17);
    difficulty_probe[2].difficulty = static_cast<char>(8);
    difficulty_probe[3].difficulty = static_cast<char>(17);
    const MaxDifficultyResult max_probe = find_max_difficulty_candidate(difficulty_probe);
    ok &= check(max_probe.found, "Non-empty difficulty scan should report a candidate");
    ok &= check(max_probe.index == 1u,
                "Difficulty scan should return first index with maximum value");
    ok &= check(max_probe.difficulty == 17u,
                "Difficulty scan should report the maximum difficulty value");

    ok &= check(next_difficulty_floor(0u) == 1u,
                "Next difficulty floor should increment low scores");
    ok &= check(next_difficulty_floor(127u) == 128u,
                "Next difficulty floor should reach max at 127");
    ok &= check(next_difficulty_floor(128u) == 128u,
                "Next difficulty floor should clamp at max");

    ok &= check(display_iteration_from_pass(0u) == 1u,
                "Display iteration should be 1-based for pass 0");
    ok &= check(
        display_iteration_from_pass(std::numeric_limits<std::size_t>::max() - 1u) ==
            std::numeric_limits<std::size_t>::max(),
        "Display iteration should increment pass without overflow at boundary");

    std::vector<Candidate> floor_update(3);
    floor_update[0].difficulty = static_cast<char>(1);
    floor_update[1].difficulty = static_cast<char>(2);
    floor_update[2].difficulty = static_cast<char>(3);
    set_all_candidate_difficulties(floor_update, 42u);
    for (std::size_t idx = 0; idx < floor_update.size(); ++idx) {
        ok &= check(static_cast<std::uint8_t>(floor_update[idx].difficulty) == 42u,
                    "set_all_candidate_difficulties should update every element");
    }

    std::vector<Candidate> empty_difficulty_update;
    set_all_candidate_difficulties(empty_difficulty_update, 7u);
    ok &= check(empty_difficulty_update.empty(),
                "set_all_candidate_difficulties should handle empty vectors");

    std::vector<Candidate> gpu_inputs = {
        candidate_from_text("00000000000000000000000000000000"),
        candidate_from_text("00000000000000000000000000000001"),
        candidate_from_text("abcdef0123456789abcdef0123456789"),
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

    gpu_inputs[0].difficulty = static_cast<char>(0);
    gpu_inputs[1].difficulty = static_cast<char>(4);
    gpu_inputs[2].difficulty = static_cast<char>(128);
    gpu_inputs[3].difficulty = static_cast<char>(7);
    gpu_inputs[4].difficulty = static_cast<char>(32);
    gpu_inputs[5].difficulty = static_cast<char>(1);
    gpu_inputs[6].difficulty = static_cast<char>(16);
    gpu_inputs[7].difficulty = static_cast<char>(8);
    gpu_inputs[8].difficulty = static_cast<char>(64);
    gpu_inputs[9].difficulty = static_cast<char>(5);
    gpu_inputs[10].difficulty = static_cast<char>(24);
    gpu_inputs[11].difficulty = static_cast<char>(2);
    gpu_inputs[12].difficulty = static_cast<char>(48);

    const Md5RunResult gpu_result = run_md5_kernel(gpu_inputs, 256);
    ok &= check(gpu_result.digests.size() == gpu_inputs.size(), "GPU digest vector size mismatch");
    ok &= check(gpu_result.elapsed_seconds >= 0.0, "GPU elapsed time should be non-negative");

    for (std::size_t index = 0; index < gpu_inputs.size(); ++index) {
        const Candidate expected = simulate_iterative_kernel(gpu_inputs[index]);
        ok &= check(same_hash(expected, gpu_result.digests[index]),
                    "GPU digest mismatch at index " + std::to_string(index) +
                        " payload=" + input_candidate_to_string32(gpu_inputs[index]) +
                        " expected=" + hash_to_hex32(expected) +
                        " actual=" + hash_to_hex32(gpu_result.digests[index]));
        ok &= check(input_candidate_to_string32(gpu_result.digests[index]) ==
                        input_candidate_to_string32(expected),
                    "GPU output text mismatch at index " + std::to_string(index));
        const std::uint32_t expected_difficulty =
            static_cast<std::uint32_t>(static_cast<std::uint8_t>(expected.difficulty));
        const std::uint32_t actual_difficulty =
            static_cast<std::uint8_t>(gpu_result.digests[index].difficulty);
        ok &= check(actual_difficulty == expected_difficulty,
                    "GPU output difficulty mismatch at index " + std::to_string(index) +
                        " expected=" + std::to_string(expected_difficulty) +
                        " actual=" + std::to_string(actual_difficulty));
    }

    const Md5RunResult empty_result = run_md5_kernel({}, 256);
    ok &= check(empty_result.digests.empty(), "Empty GPU run should return no digests");

    // Non-block-multiple count to validate grid-stride loop edge case.
    constexpr std::size_t stride_count = 300u;
    std::vector<Candidate> stride_inputs;
    stride_inputs.reserve(stride_count);
    for (std::size_t idx = 0; idx < stride_count; ++idx) {
        stride_inputs.push_back(make_sequential_candidate(idx));
    }
    const Md5RunResult stride_result = run_md5_kernel(stride_inputs, 256);
    ok &= check(stride_result.digests.size() == stride_count, "Stride test digest vector size mismatch");
    for (std::size_t idx = 0; idx < stride_count; ++idx) {
        const Candidate expected = md5_reference::md5_digest(stride_inputs[idx]);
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
