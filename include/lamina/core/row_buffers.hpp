// include/lamina/core/row_buffers.hpp - the two passes of an engine's list of its rows' buffers (a template that calls
// take(buffer, count) for each): CountBytes adds up the VRAM they would take, as cudaMalloc rounds them (a plan's), and
// AllocZero allocates them zeroed (dzero).
#pragma once

#include "lamina/core/run_owned.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace lamina::core {

inline constexpr size_t kAllocGrain = 2u << 20;   ///< cudaMalloc's granularity: a counted buffer rounded up to it

struct CountBytes {
    size_t bytes = 0;
    void add(size_t b) { bytes += (std::max(b, kMinAllocBytes) + kAllocGrain - 1) / kAllocGrain * kAllocGrain; }
    template <class T> void operator()(T*& /*p*/, size_t n) { add(n * sizeof(T)); }
    void operator()(void*& /*p*/, size_t n) { add(n); }
};

struct AllocZero {
    template <class T> void operator()(T*& p, size_t n) { p = dzero<T>(n); }
    void operator()(void*& p, size_t n) { p = dzero<uint8_t>(n); }
};

}   // namespace lamina::core
