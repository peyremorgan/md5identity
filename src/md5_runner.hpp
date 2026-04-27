#pragma once

#include "sieve.cuh"

#include <cstddef>
#include <cstdint>
#include <vector>

struct Md5RunResult {
    std::vector<Candidate> digests;
    double elapsed_seconds{};
};

Candidate make_sequential_candidate(std::uint64_t value);

// One-shot helper: allocates, copies, launches, copies back, frees. Convenient
// for tests; for tight loops prefer Md5Runner which keeps buffers live.
Md5RunResult run_md5_kernel(const std::vector<Candidate>& input, int threads_per_block = 256);

// Persistent runner: pinned host staging + device buffers reused across
// launches, kernel time measured with cudaEvent_t. Capacity is fixed at
// construction.
class Md5Runner {
 public:
    explicit Md5Runner(std::size_t capacity, int threads_per_block = 256);
    ~Md5Runner();

    Md5Runner(const Md5Runner&) = delete;
    Md5Runner& operator=(const Md5Runner&) = delete;
    Md5Runner(Md5Runner&&) = delete;
    Md5Runner& operator=(Md5Runner&&) = delete;

    std::size_t capacity() const noexcept { return capacity_; }

    // Mutable view of the pinned input staging buffer; fill before run().
    Candidate* host_input() noexcept { return host_input_; }
    // Read-only view of the pinned output buffer; valid after run().
    const Candidate* host_output() const noexcept { return host_output_; }

    // Launches the kernel on `count` candidates from host_input(). Returns the
    // GPU-measured kernel time in seconds (excluding H2D/D2H copies).
    double run(std::size_t count);

    // Convenience wrapper: copies into the staging buffer, runs, returns a
    // newly-allocated result vector. Used by run_md5_kernel and tests.
    Md5RunResult run(const std::vector<Candidate>& input);

 private:
    std::size_t capacity_;
    int threads_per_block_;
    Candidate* host_input_{nullptr};
    Candidate* host_output_{nullptr};
    Candidate* device_input_{nullptr};
    Candidate* device_output_{nullptr};
    void* start_event_{nullptr};
    void* stop_event_{nullptr};
};
