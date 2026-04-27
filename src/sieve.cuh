#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

struct alignas(16) InputCandidate {
    char text[32]{};
};

struct Digest {
    std::uint32_t x{};
    std::uint32_t y{};
    std::uint32_t z{};
    std::uint32_t w{};
};

static_assert(sizeof(InputCandidate) == 32, "InputCandidate must remain a 32-byte payload");
static_assert(sizeof(Digest) == 16, "Digest must remain 128 bits");

__host__ __device__ inline std::uint32_t byte_swap32(std::uint32_t value) {
    return ((value & 0x000000ffu) << 24) | ((value & 0x0000ff00u) << 8) |
           ((value & 0x00ff0000u) >> 8) | ((value & 0xff000000u) >> 24);
}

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
    value.x = static_cast<std::uint32_t>(std::stoul(hex.substr(0, 8), nullptr, 16));
    value.y = static_cast<std::uint32_t>(std::stoul(hex.substr(8, 8), nullptr, 16));
    value.z = static_cast<std::uint32_t>(std::stoul(hex.substr(16, 8), nullptr, 16));
    value.w = static_cast<std::uint32_t>(std::stoul(hex.substr(24, 8), nullptr, 16));
    return value;
}

inline std::string digest_to_hex32(const Digest& value) {
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::nouppercase << std::setw(8) << value.x
           << std::setw(8) << value.y << std::setw(8) << value.z << std::setw(8) << value.w;
    return output.str();
}

inline bool same_digest(const Digest& lhs, const Digest& rhs) {
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z && lhs.w == rhs.w;
}

__global__ void md5_kernel(const InputCandidate* input, Digest* output, std::size_t count);
