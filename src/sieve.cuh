#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

struct alignas(16) Candidate {
    char text[32]{};
    char hash[32]{};
    char difficulty{};
};

static_assert(sizeof(Candidate) == 80,
              "Candidate must remain a 16-byte aligned record with text/hash/difficulty");

// Number of MD5 self-iterations performed per candidate per kernel launch.
// Exposed so host code can compute throughput and tests can mirror behaviour.
inline constexpr int kSelfIterations = 1 << 13;

inline Candidate input_candidate_from_string32(const std::string& text) {
    if (text.size() != 32) {
        throw std::invalid_argument("input candidate string must be 32 characters");
    }

    Candidate value{};
    std::memcpy(value.text, text.data(), sizeof(value.text));
    return value;
}

inline std::string input_candidate_to_string32(const Candidate& value) {
    return std::string(value.text, sizeof(value.text));
}

inline Candidate hash_from_hex32(const std::string& hex) {
    if (hex.size() != 32) {
        throw std::invalid_argument("hash hex string must be 32 characters");
    }

    Candidate value{};
    std::memcpy(value.hash, hex.data(), sizeof(value.hash));
    return value;
}

inline std::string hash_to_hex32(const Candidate& value) {
    return std::string(value.hash, sizeof(value.hash));
}

inline bool same_hash(const Candidate& lhs, const Candidate& rhs) {
    return std::memcmp(lhs.hash, rhs.hash, sizeof(lhs.hash)) == 0;
}

inline std::uint8_t hex_nibble_value(char hex_digit) {
    if (hex_digit >= '0' && hex_digit <= '9') {
        return static_cast<std::uint8_t>(hex_digit - '0');
    }
    if (hex_digit >= 'a' && hex_digit <= 'f') {
        return static_cast<std::uint8_t>(hex_digit - 'a' + 10);
    }
    if (hex_digit >= 'A' && hex_digit <= 'F') {
        return static_cast<std::uint8_t>(hex_digit - 'A' + 10);
    }
    throw std::invalid_argument("hash hex string must contain only hexadecimal characters");
}

inline std::uint8_t hash_byte_at(const Candidate& value, std::size_t byte_index) {
    const std::size_t hex_index = byte_index * 2;
    return static_cast<std::uint8_t>((hex_nibble_value(value.hash[hex_index]) << 4) |
                                     hex_nibble_value(value.hash[hex_index + 1]));
}

inline std::size_t common_leading_bits(const Candidate& value) {
    constexpr std::size_t comparable_bytes = 16;

    for (std::size_t byte_index = 0; byte_index < comparable_bytes; ++byte_index) {
        const std::uint8_t text_byte = static_cast<std::uint8_t>(value.text[byte_index]);
        const std::uint8_t hash_byte = hash_byte_at(value, byte_index);
        const std::uint8_t difference = static_cast<std::uint8_t>(text_byte ^ hash_byte);

        if (difference == 0u) {
            continue;
        }

        std::size_t matching_bits = byte_index * 8u;
        for (int bit_index = 7; bit_index >= 0; --bit_index) {
            if (((difference >> bit_index) & 0x01u) != 0u) {
                return matching_bits;
            }
            ++matching_bits;
        }
    }

    return comparable_bytes * 8u;
}

inline bool candidate_is_match(const Candidate& value) {
    return common_leading_bits(value) >= static_cast<unsigned char>(value.difficulty);
}

// Hashes each candidate on GPU with iterative self-chaining and threshold early
// exit. On each iteration, if the score is below difficulty, the digest becomes
// the next input text. Stops when score >= difficulty or max iterations reached.
__global__ void md5_kernel(const Candidate* input, Candidate* output, std::size_t count);
