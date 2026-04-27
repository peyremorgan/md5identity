#pragma once

#include "sieve.cuh"

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace md5_reference {
namespace detail {

inline std::uint32_t byte_swap32(std::uint32_t value) {
    return ((value & 0x000000ffu) << 24) | ((value & 0x0000ff00u) << 8) |
           ((value & 0x00ff0000u) >> 8) | ((value & 0xff000000u) >> 24);
}

inline constexpr std::array<std::uint32_t, 64> kShift = {
    7u, 12u, 17u, 22u, 7u, 12u, 17u, 22u, 7u, 12u, 17u, 22u, 7u, 12u, 17u, 22u,
    5u, 9u, 14u, 20u, 5u, 9u, 14u, 20u, 5u, 9u, 14u, 20u, 5u, 9u, 14u, 20u,
    4u, 11u, 16u, 23u, 4u, 11u, 16u, 23u, 4u, 11u, 16u, 23u, 4u, 11u, 16u, 23u,
    6u, 10u, 15u, 21u, 6u, 10u, 15u, 21u, 6u, 10u, 15u, 21u, 6u, 10u, 15u, 21u,
};

inline constexpr std::array<std::uint32_t, 64> kTable = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au,
    0xa8304613u, 0xfd469501u, 0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
    0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u, 0xf61e2562u, 0xc040b340u,
    0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u,
    0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
    0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u, 0x289b7ec6u, 0xeaa127fau,
    0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u,
    0xffeff47du, 0x85845dd1u, 0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
    0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u,
};

inline std::uint32_t md5_f(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return (x & y) | (~x & z);
}

inline std::uint32_t md5_g(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return (x & z) | (y & ~z);
}

inline std::uint32_t md5_h(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return x ^ y ^ z;
}

inline std::uint32_t md5_i(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return y ^ (x | ~z);
}

inline std::uint32_t rotate_left(std::uint32_t value, std::uint32_t shift) {
    return (value << shift) | (value >> (32u - shift));
}

inline std::uint32_t load_word_le(const std::uint8_t* bytes) {
    return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
}

inline void transform_block(const std::uint8_t* block, std::uint32_t& a, std::uint32_t& b,
                            std::uint32_t& c, std::uint32_t& d) {
    std::uint32_t words[16];
    for (int index = 0; index < 16; ++index) {
        words[index] = load_word_le(block + (index * 4));
    }

    const std::uint32_t initial_a = a;
    const std::uint32_t initial_b = b;
    const std::uint32_t initial_c = c;
    const std::uint32_t initial_d = d;

    for (int step = 0; step < 64; ++step) {
        std::uint32_t mix = 0u;
        int message_index = 0;

        if (step < 16) {
            mix = md5_f(b, c, d);
            message_index = step;
        } else if (step < 32) {
            mix = md5_g(b, c, d);
            message_index = (5 * step + 1) & 0x0f;
        } else if (step < 48) {
            mix = md5_h(b, c, d);
            message_index = (3 * step + 5) & 0x0f;
        } else {
            mix = md5_i(b, c, d);
            message_index = (7 * step) & 0x0f;
        }

        const std::uint32_t next =
            b + rotate_left(a + mix + kTable[step] + words[message_index], kShift[step]);
        a = d;
        d = c;
        c = b;
        b = next;
    }

    a += initial_a;
    b += initial_b;
    c += initial_c;
    d += initial_d;
}

}  // namespace detail

inline InputCandidate md5_digest(std::string_view input) {
    const std::uint64_t bit_length = static_cast<std::uint64_t>(input.size()) * 8u;
    const std::size_t pad_length = (56u + 64u - ((input.size() + 1u) % 64u)) % 64u;

    std::vector<std::uint8_t> padded(input.size() + 1u + pad_length + 8u, 0u);
    for (std::size_t index = 0; index < input.size(); ++index) {
        padded[index] = static_cast<std::uint8_t>(input[index]);
    }
    padded[input.size()] = 0x80u;

    for (int byte_index = 0; byte_index < 8; ++byte_index) {
        padded[padded.size() - 8u + static_cast<std::size_t>(byte_index)] =
            static_cast<std::uint8_t>((bit_length >> (byte_index * 8)) & 0xffu);
    }

    std::uint32_t a = 0x67452301u;
    std::uint32_t b = 0xefcdab89u;
    std::uint32_t c = 0x98badcfeu;
    std::uint32_t d = 0x10325476u;

    for (std::size_t offset = 0; offset < padded.size(); offset += 64u) {
        detail::transform_block(padded.data() + offset, a, b, c, d);
    }

    InputCandidate digest{};
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%08x%08x%08x%08x",
                  detail::byte_swap32(a), detail::byte_swap32(b),
                  detail::byte_swap32(c), detail::byte_swap32(d));
    std::memcpy(digest.hash, buf, sizeof(digest.hash));
    return digest;
}

inline InputCandidate md5_digest(const InputCandidate& input) {
    InputCandidate digest = input;
    const InputCandidate hashed = md5_digest(std::string_view(input.text, sizeof(input.text)));
    std::memcpy(digest.hash, hashed.hash, sizeof(digest.hash));
    return digest;
}

}  // namespace md5_reference
