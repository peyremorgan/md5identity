#include "sieve.cuh"

namespace {

constexpr int kSelfIterations = 1 << 13;

__device__ __forceinline__ std::uint32_t byte_swap32(std::uint32_t value) {
    return ((value & 0x000000ffu) << 24) | ((value & 0x0000ff00u) << 8) |
           ((value & 0x00ff0000u) >> 8) | ((value & 0xff000000u) >> 24);
}

__device__ __forceinline__ char nibble_to_hex(std::uint32_t nibble) {
    return nibble < 10u ? static_cast<char>('0' + nibble) : static_cast<char>('a' + nibble - 10u);
}

__device__ __forceinline__ void write_hex_word(char* out, std::uint32_t word) {
    for (int i = 0; i < 8; ++i) {
        out[i] = nibble_to_hex((word >> (28 - i * 4)) & 0xfu);
    }
}

__device__ __constant__ std::uint32_t kMd5Shift[64] = {
    7u, 12u, 17u, 22u, 7u, 12u, 17u, 22u, 7u, 12u, 17u, 22u, 7u, 12u, 17u, 22u,
    5u, 9u, 14u, 20u, 5u, 9u, 14u, 20u, 5u, 9u, 14u, 20u, 5u, 9u, 14u, 20u,
    4u, 11u, 16u, 23u, 4u, 11u, 16u, 23u, 4u, 11u, 16u, 23u, 4u, 11u, 16u, 23u,
    6u, 10u, 15u, 21u, 6u, 10u, 15u, 21u, 6u, 10u, 15u, 21u, 6u, 10u, 15u, 21u,
};

__device__ __constant__ std::uint32_t kMd5Table[64] = {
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

__device__ __forceinline__ std::uint32_t md5_f(std::uint32_t x, std::uint32_t y,
                                               std::uint32_t z) {
    return (x & y) | (~x & z);
}

__device__ __forceinline__ std::uint32_t md5_g(std::uint32_t x, std::uint32_t y,
                                               std::uint32_t z) {
    return (x & z) | (y & ~z);
}

__device__ __forceinline__ std::uint32_t md5_h(std::uint32_t x, std::uint32_t y,
                                               std::uint32_t z) {
    return x ^ y ^ z;
}

__device__ __forceinline__ std::uint32_t md5_i(std::uint32_t x, std::uint32_t y,
                                               std::uint32_t z) {
    return y ^ (x | ~z);
}

__device__ __forceinline__ std::uint32_t rotate_left(std::uint32_t value, std::uint32_t shift) {
    return (value << shift) | (value >> (32u - shift));
}

__device__ __forceinline__ std::uint32_t load_word_le(const char* bytes, int offset) {
    const unsigned char* word_bytes = reinterpret_cast<const unsigned char*>(bytes + offset);
    return static_cast<std::uint32_t>(word_bytes[0]) |
           (static_cast<std::uint32_t>(word_bytes[1]) << 8) |
           (static_cast<std::uint32_t>(word_bytes[2]) << 16) |
           (static_cast<std::uint32_t>(word_bytes[3]) << 24);
}

// Decode 8 lowercase hex chars (big-endian, MSB first) into a 32-bit word.
// Branchless nibble decode: digits '0'..'9' (0x30..0x39) and lowercase
// letters 'a'..'f' (0x61..0x66) both yield the correct value via
// `(c & 0x0f) + ((c & 0x40) >> 6) * 9`. The expression compiles to a few
// AND/SHR/IMAD ops with no divergence.
__device__ __forceinline__ std::uint32_t hex_word_be(const char* bytes) {
    std::uint32_t word = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t ch = static_cast<unsigned char>(bytes[i]);
        const std::uint32_t nibble = (ch & 0x0fu) + ((ch & 0x40u) >> 6) * 9u;
        word = (word << 4) | nibble;
    }
    return word;
}

// Count common leading bits between two 128-bit values, each laid out as
// four big-endian 32-bit words (most-significant word first). Early-exits on
// the first non-zero XOR word, which is the common case at low difficulty.
__device__ __forceinline__ std::uint32_t common_leading_bits_128(const std::uint32_t lhs[4],
                                                                 const std::uint32_t rhs[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t diff = lhs[i] ^ rhs[i];
        if (diff != 0u) {
            return static_cast<std::uint32_t>(i) * 32u + static_cast<std::uint32_t>(__clz(diff));
        }
    }
    return 128u;
}

__device__ __forceinline__ void copy_bytes_32(char* dst, const char* src) {
#pragma unroll
    for (int idx = 0; idx < 32; ++idx) {
        dst[idx] = src[idx];
    }
}

__device__ __forceinline__ std::uint32_t md5_digest_fixed32(const char* text, char* hash_out) {
    std::uint32_t words[16];

#pragma unroll
    for (int word_index = 0; word_index < 8; ++word_index) {
        words[word_index] = load_word_le(text, word_index * 4);
    }

    words[8] = 0x00000080u;
#pragma unroll
    for (int word_index = 9; word_index < 14; ++word_index) {
        words[word_index] = 0u;
    }
    words[14] = 32u * 8u;
    words[15] = 0u;

    std::uint32_t a = 0x67452301u;
    std::uint32_t b = 0xefcdab89u;
    std::uint32_t c = 0x98badcfeu;
    std::uint32_t d = 0x10325476u;

    const std::uint32_t initial_a = a;
    const std::uint32_t initial_b = b;
    const std::uint32_t initial_c = c;
    const std::uint32_t initial_d = d;

#pragma unroll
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

        const std::uint32_t next = b + rotate_left(a + mix + kMd5Table[step] + words[message_index],
                                                   kMd5Shift[step]);
        a = d;
        d = c;
        c = b;
        b = next;
    }

    a += initial_a;
    b += initial_b;
    c += initial_c;
    d += initial_d;

    // Big-endian view of the 128-bit digest: matches the order the hex string
    // is written, and matches how `text` is interpreted as a 128-bit number.
    const std::uint32_t hash_be[4] = {
        byte_swap32(a),
        byte_swap32(b),
        byte_swap32(c),
        byte_swap32(d),
    };

    const std::uint32_t text_be[4] = {
        hex_word_be(text +  0),
        hex_word_be(text +  8),
        hex_word_be(text + 16),
        hex_word_be(text + 24),
    };

    const std::uint32_t matching = common_leading_bits_128(text_be, hash_be);

    write_hex_word(hash_out +  0, hash_be[0]);
    write_hex_word(hash_out +  8, hash_be[1]);
    write_hex_word(hash_out + 16, hash_be[2]);
    write_hex_word(hash_out + 24, hash_be[3]);
    return matching;
}

}  // namespace

__global__ void md5_kernel(const Candidate* input, Candidate* output, std::size_t count) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

    for (std::size_t i = index; i < count; i += stride) {
        const Candidate seed = input[i];
        const std::uint32_t floor =
            static_cast<std::uint32_t>(static_cast<std::uint8_t>(seed.difficulty));

        char text_a[32];
        char text_b[32];
        copy_bytes_32(text_a, seed.text);

        char* text_ptr = text_a;
        char* hash_ptr = text_b;

        std::uint32_t achieved = floor;
        bool solved = false;

        for (int iteration = 0; iteration < kSelfIterations; ++iteration) {
            const std::uint32_t matching = md5_digest_fixed32(text_ptr, hash_ptr);
            if (matching >= floor) {
                achieved = matching;
                solved = true;
                break;
            }

            if (iteration + 1 < kSelfIterations) {
                char* tmp = text_ptr;
                text_ptr = hash_ptr;
                hash_ptr = tmp;
            }
        }

        Candidate result = seed;
        copy_bytes_32(result.text, text_ptr);
        copy_bytes_32(result.hash, hash_ptr);
        result.difficulty = static_cast<char>(solved ? achieved : 0u);
        output[i] = result;
    }
}
