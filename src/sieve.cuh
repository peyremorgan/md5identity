#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

struct alignas(16) InputCandidate {
    char text[32]{};
};

struct Digest {
    char text[32]{};
};

static_assert(sizeof(InputCandidate) == 32, "InputCandidate must remain a 32-byte payload");
static_assert(sizeof(Digest) == 32, "Digest must remain a 32-byte hex string");

inline InputCandidate input_candidate_from_string32(const std::string& text) {
    if (text.size() != 32) {
        throw std::invalid_argument("input candidate string must be 32 characters");
    }

    InputCandidate value{};
    std::memcpy(value.text, text.data(), sizeof(value.text));
    return value;
}

inline std::string input_candidate_to_string32(const InputCandidate& value) {
    return std::string(value.text, sizeof(value.text));
}

inline Digest digest_from_hex32(const std::string& hex) {
    if (hex.size() != 32) {
        throw std::invalid_argument("digest hex string must be 32 characters");
    }

    Digest value{};
    std::memcpy(value.text, hex.data(), 32);
    return value;
}

inline std::string digest_to_hex32(const Digest& value) {
    return std::string(value.text, sizeof(value.text));
}

inline bool same_digest(const Digest& lhs, const Digest& rhs) {
    return std::memcmp(lhs.text, rhs.text, sizeof(lhs.text)) == 0;
}

__global__ void md5_kernel(const InputCandidate* input, Digest* output, std::size_t count);
