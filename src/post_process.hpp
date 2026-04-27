#pragma once

#include "sieve.cuh"

#include <cstddef>
#include <cstdint>
#include <vector>

struct MaxDifficultyResult {
    std::size_t index{};
    std::uint8_t difficulty{};
    bool found{};
};

inline constexpr std::uint8_t kMaxDifficultyBits = 128u;

inline MaxDifficultyResult find_max_difficulty_candidate(
    const std::vector<Candidate>& candidates) {
    MaxDifficultyResult result{};
    if (candidates.empty()) {
        return result;
    }

    result.index = 0;
    result.difficulty = static_cast<std::uint8_t>(candidates[0].difficulty);
    result.found = true;

    for (std::size_t i = 1; i < candidates.size(); ++i) {
        const std::uint8_t current = static_cast<std::uint8_t>(candidates[i].difficulty);
        if (current > result.difficulty) {
            result.index = i;
            result.difficulty = current;
        }
    }

    return result;
}

inline std::uint8_t next_difficulty_floor(std::uint8_t best_difficulty) {
    if (best_difficulty < kMaxDifficultyBits) {
        return static_cast<std::uint8_t>(best_difficulty + 1u);
    }
    return kMaxDifficultyBits;
}

inline void set_all_candidate_difficulties(std::vector<Candidate>& candidates,
                                           std::uint8_t difficulty) {
    for (Candidate& candidate : candidates) {
        candidate.difficulty = static_cast<char>(difficulty);
    }
}
