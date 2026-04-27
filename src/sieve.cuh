#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

using Candidate = uint4;

inline Candidate candidate_from_hex32(const std::string& hex) {
    if (hex.size() != 32) {
        throw std::invalid_argument("candidate hex string must be 32 characters");
    }

    Candidate value{};
    value.x = static_cast<std::uint32_t>(std::stoul(hex.substr(0, 8), nullptr, 16));
    value.y = static_cast<std::uint32_t>(std::stoul(hex.substr(8, 8), nullptr, 16));
    value.z = static_cast<std::uint32_t>(std::stoul(hex.substr(16, 8), nullptr, 16));
    value.w = static_cast<std::uint32_t>(std::stoul(hex.substr(24, 8), nullptr, 16));
    return value;
}

inline std::string candidate_to_hex32(const Candidate& value) {
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::nouppercase << std::setw(8) << value.x
           << std::setw(8) << value.y << std::setw(8) << value.z << std::setw(8) << value.w;
    return output.str();
}

__global__ void identity_kernel(const Candidate* input, Candidate* output, std::size_t count);
