// include/lamina/core/arena_place.hpp - --arena-place's pieces, for the arenas of Flash-Next (ArenaExpertSource) and
// Hy4-flash: the places timed by the RAM's read rate (every physical core reading a share of one place at a time, as
// the CPU pool reads an expert; on this PC two 32 GB and two 48 GB modules leave 32 GB read from one channel, ~37 GB/s
// against ~58), and the swaps that give the fast places to the experts that deserve them.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <utility>
#include <vector>

namespace lamina::core {

/// The places' read rates: each place's in GB/s (the better of its runs), the first pass's 90th percentile, median and
/// 10th percentile, the bound under which a place is slow (85% of that 90th percentile), the cores that read
struct PlaceRates {
    std::vector<float> gbs;
    float fast = 0.f, median = 0.f, p10 = 0.f, cut = 0.f;
    int cores = 1;
};
/// Each of `n` places timed once - bytes(q) at addr(q), every physical core reading a share - then the slow ones a
/// second time
PlaceRates time_places(size_t n, const std::function<const uint8_t*(size_t)>& addr,
                       const std::function<uint64_t(size_t)>& bytes);

/// Trades the `bytes` at `a` and at `b` through `tmp` (room for `bytes`)
inline void swap_blobs(uint8_t* a, uint8_t* b, size_t bytes, uint8_t* tmp) {
    std::memcpy(tmp, a, bytes);
    std::memcpy(a, b, bytes);
    std::memcpy(b, tmp, bytes);
}

/// The swaps that give the fast places to the experts that deserve them: in each class of places (those one swap may
/// trade), the places ordered by their experts' keys (each one's own: the lowest deserves most), the first as many as
/// the class has fast places to take them - (slow place, fast place) pairs, class by class, each in key order.
/// class_of(q) and key(q) take a place's index; slow(q): it is slow.
template <class ClassOf, class Key, class Slow>
std::vector<std::pair<size_t, size_t>> plan_place_swaps(size_t n, ClassOf class_of, Key key, Slow slow) {
    std::map<int64_t, std::vector<size_t>> classes;
    for (size_t q = 0; q < n; ++q) classes[(int64_t) class_of(q)].push_back(q);
    std::vector<std::pair<size_t, size_t>> swaps;
    for (auto& [c, by_key] : classes) {
        std::sort(by_key.begin(), by_key.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
        size_t nf = 0;
        for (const size_t q : by_key) nf += !slow(q);
        std::vector<size_t> out, in;   // the experts that deserve fast places in slow ones, the others in fast ones
        for (size_t k = 0; k < by_key.size(); ++k) {
            if (k < nf && slow(by_key[k])) out.push_back(by_key[k]);
            if (k >= nf && !slow(by_key[k])) in.push_back(by_key[k]);
        }
        for (size_t k = 0; k < out.size() && k < in.size(); ++k) swaps.emplace_back(out[k], in[k]);
    }
    return swaps;
}

}   // namespace lamina::core
