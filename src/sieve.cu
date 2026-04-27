#include "sieve.cuh"

namespace {

__device__ __forceinline__ std::uint32_t byte_swap32(std::uint32_t value) {
    return ((value & 0x000000ffu) << 24) | ((value & 0x0000ff00u) << 8) |
           ((value & 0x00ff0000u) >> 8) | ((value & 0xff000000u) >> 24);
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

// MD5 round mixing functions. The expressions are written in their
// canonical RFC-1321 form; on sm_50+ NVCC fuses each three-input boolean
// expression into a single LOP3.LUT instruction (verified via SASS).
__device__ __forceinline__ std::uint32_t md5_f(std::uint32_t x, std::uint32_t y,
                                               std::uint32_t z) {
    // Equivalent bitselect form: z ^ (x & (y ^ z)). Both compile to one LOP3.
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
    // SHF.L on Maxwell+; equivalent to (value << s) | (value >> (32 - s)).
    return __funnelshift_l(value, value, shift);
}

// Convert a 16-bit value `u` (4 hex nibbles, MSB-first: n0 n1 n2 n3) into a
// 32-bit word holding the corresponding 4 ASCII characters in little-endian
// byte order: byte 0 = ascii(n0), byte 3 = ascii(n3). Branchless: nibbles
// land in separate byte lanes via shift+mask, then a SIMD-byte compare/add
// applies the digit-or-letter offset (+0x30 for 0..9, +0x57 for a..f).
__device__ __forceinline__ std::uint32_t hex4_to_ascii_le(std::uint32_t u) {
    const std::uint32_t spread = ((u >> 12) & 0x0000000fu) | ((u <<  0) & 0x00000f00u) |
                                 ((u << 12) & 0x000f0000u) | ((u << 24) & 0x0f000000u);
    const std::uint32_t letter_bias = __vcmpgtu4(spread, 0x09090909u) & 0x27272727u;
    return __vadd4(__vadd4(spread, 0x30303030u), letter_bias);
}

// From a BE-encoded 128-bit state (4 words; word 0 holds the most-significant
// nibbles of the 32-char hex text), produce 8 little-endian MD5 message words
// equal to the ASCII representation. Inverse: each msg pair encodes one state
// word's upper / lower 4 nibbles.
__device__ __forceinline__ void state_to_msg_words(const std::uint32_t state[4],
                                                   std::uint32_t msg[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        msg[2 * i + 0] = hex4_to_ascii_le(state[i] >> 16);
        msg[2 * i + 1] = hex4_to_ascii_le(state[i] & 0xffffu);
    }
}

// Count common leading bits between two 128-bit BE-encoded values. Early-exits
// at the first differing word, which is the dominant case at low difficulty.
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

// Decode 8 lowercase hex chars (big-endian, MSB first) into a 32-bit word.
// Branchless nibble decode: digits '0'..'9' (0x30..0x39) and lowercase
// letters 'a'..'f' (0x61..0x66) both yield the correct value via
// `(c & 0x0f) + ((c & 0x40) >> 6) * 9`.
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

// One MD5 compression run on a 64-byte block whose words[0..7] are the
// supplied ASCII text and words[8..15] are the standard 32-byte fixed
// padding (one bit, zeros, length=256). Returns the four state words after
// adding the IV, in MD5's native little-endian register order.
__device__ __forceinline__ void md5_compress_fixed32(const std::uint32_t msg[8],
                                                     std::uint32_t& a_out,
                                                     std::uint32_t& b_out,
                                                     std::uint32_t& c_out,
                                                     std::uint32_t& d_out) {
    std::uint32_t words[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        words[i] = msg[i];
    }
    words[8] = 0x00000080u;
#pragma unroll
    for (int i = 9; i < 14; ++i) {
        words[i] = 0u;
    }
    words[14] = 32u * 8u;
    words[15] = 0u;

    constexpr std::uint32_t kInitA = 0x67452301u;
    constexpr std::uint32_t kInitB = 0xefcdab89u;
    constexpr std::uint32_t kInitC = 0x98badcfeu;
    constexpr std::uint32_t kInitD = 0x10325476u;

    std::uint32_t a = kInitA;
    std::uint32_t b = kInitB;
    std::uint32_t c = kInitC;
    std::uint32_t d = kInitD;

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

    a_out = a + kInitA;
    b_out = b + kInitB;
    c_out = c + kInitC;
    d_out = d + kInitD;
}

// Materialise a 32-char hex representation of a BE-encoded 128-bit value into
// a 32-byte buffer using the same nibble-to-ASCII expansion as the inner
// loop. Stores are 32-bit aligned (Candidate is alignas(16)) so the writes
// coalesce as four 8-byte halves per record.
__device__ __forceinline__ void write_hex32(char* out, const std::uint32_t value[4]) {
    auto* out32 = reinterpret_cast<std::uint32_t*>(out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out32[2 * i + 0] = hex4_to_ascii_le(value[i] >> 16);
        out32[2 * i + 1] = hex4_to_ascii_le(value[i] & 0xffffu);
    }
}

}  // namespace

__global__ void md5_kernel(const Candidate* input, Candidate* output, std::size_t count) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

    for (std::size_t i = index; i < count; i += stride) {
        const Candidate seed = input[i];
        const std::uint32_t floor =
            static_cast<std::uint32_t>(static_cast<std::uint8_t>(seed.difficulty));

        // The 128-bit current value lives entirely in registers as four
        // big-endian 32-bit words. The seed's text bytes are the hex
        // representation of these words.
        std::uint32_t state[4] = {
            hex_word_be(seed.text +  0),
            hex_word_be(seed.text +  8),
            hex_word_be(seed.text + 16),
            hex_word_be(seed.text + 24),
        };

        std::uint32_t hash_be[4] = {0u, 0u, 0u, 0u};
        std::uint32_t achieved = floor;
        bool solved = false;

        for (int iteration = 0; iteration < kSelfIterations; ++iteration) {
            std::uint32_t msg[8];
            state_to_msg_words(state, msg);

            std::uint32_t a;
            std::uint32_t b;
            std::uint32_t c;
            std::uint32_t d;
            md5_compress_fixed32(msg, a, b, c, d);

            // Big-endian view of the digest, matching how `state` is laid out.
            hash_be[0] = byte_swap32(a);
            hash_be[1] = byte_swap32(b);
            hash_be[2] = byte_swap32(c);
            hash_be[3] = byte_swap32(d);

            const std::uint32_t matching = common_leading_bits_128(state, hash_be);
            if (matching >= floor) {
                achieved = matching;
                solved = true;
                break;
            }

            // Fold digest back into the state for the next iteration. Skip on
            // the very last iteration so `state` still holds the text that
            // produced `hash_be`, matching the host oracle's contract for the
            // unsolved case (text = last input, hash = last digest).
            if (iteration + 1 < kSelfIterations) {
                state[0] = hash_be[0];
                state[1] = hash_be[1];
                state[2] = hash_be[2];
                state[3] = hash_be[3];
            }
        }

        // Single committal write to global memory at exit. `state` holds the
        // text that produced `hash_be`; together with `achieved` they are the
        // full result for this candidate.
        Candidate* out = &output[i];
        write_hex32(out->text, state);
        write_hex32(out->hash, hash_be);
        out->difficulty = static_cast<char>(solved ? achieved : 0u);
    }
}
