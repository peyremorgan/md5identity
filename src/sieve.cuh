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

__global__ void md5_kernel(const Candidate* input, Candidate* output, std::size_t count);
