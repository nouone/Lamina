// include/lamina/core/layer_split.hpp - a model's layers split over GPUs, for the engine paths that hold every weight
// in VRAM (Gemma 4, NemoChonk): the fewest cards that hold the layers, each card's share in proportion to its room,
// --layer-split's counts, the context every card holds and a prompt chunk's rows.  Header-only and GPU-free (the
// engines' plans and lamina check's share it).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::core {

/// Where a model's layers go: the GPUs a layer split may take, in order (the first the current one), the layers each
/// takes (empty: the fewest that hold the model, each its share), the VRAM each leaves free (one a GPU), and the
/// context's cells and a prompt chunk's rows the plan keeps room for
struct Placement {
    std::vector<int> devs;
    std::vector<int> split;
    std::vector<uint64_t> reserve;
    int64_t ctx = 0;
    int chunk = 0;
};

/// A layer split as placed: each stage's GPU and the layer after its last, in order (one GPU: one stage)
struct Stages {
    std::vector<int> dev;
    std::vector<int> end;
    int count() const { return (int) dev.size(); }
    int of(int64_t l) const {
        int s = 0;
        while (l >= end[(size_t) s]) ++s;
        return s;
    }
    int begin(int s) const { return s == 0 ? 0 : end[(size_t) s - 1]; }
};

/// A prompt chunk's rows: doubled from `rows` up to `most` while every card's free bytes hold its `keep` (its reserve,
/// rings and the whole context's cells) and the rows' buffers (bytes(rows))
template <class Bytes>
int grown_rows(int rows, int most, const std::vector<uint64_t>& free, const std::vector<uint64_t>& keep, Bytes bytes) {
    for (int t = rows * 2; t <= most; t *= 2) {
        const uint64_t b = bytes(t);
        for (size_t s = 0; s < free.size(); ++s)
            if (free[s] < keep[s] + b) return rows;
        rows = t;
    }
    return rows;
}

/// The context every card holds, up to `most` cells: its free bytes past its `keep` (its reserve and rings) in whole
/// chunks of `chunk_cells` cells, `chunk[s]` bytes each.  `short_card`: the first card at which the context falls below
/// a chunk (-1: none)
inline int64_t context_cells(int64_t most, int64_t chunk_cells, const std::vector<uint64_t>& free,
                             const std::vector<uint64_t>& keep, const std::vector<uint64_t>& chunk, int& short_card) {
    short_card = -1;
    for (size_t s = 0; s < free.size(); ++s) {
        const uint64_t room = free[s] > keep[s] ? free[s] - keep[s] : 0;
        most = std::min<int64_t>(most, (int64_t) (room / chunk[s]) * chunk_cells);
        if (most < chunk_cells) {
            short_card = (int) s;
            return most;
        }
    }
    return most;
}

/// The most cells, whole chunks of `chunk_cells` up to `most`, at which `fits(cells)` holds, where it holds at fewer
/// cells too (a plan whose layers and cells take more room the longer the context); 0 where it holds at none
template <class Fits> int64_t most_cells(int64_t chunk_cells, int64_t most, Fits fits) {
    int64_t lo = 0, hi = most / chunk_cells;   // (in chunks: it holds at lo, 0 none yet; not past hi)
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) / 2;
        if (fits(mid * chunk_cells)) lo = mid;
        else hi = mid - 1;
    }
    return lo * chunk_cells;
}

/// --layer-split's layer counts, a GPU each, as the stages' ends; empty with `err` where they do not split the model
inline std::vector<int> counted_stages(const std::vector<int>& counts, size_t n_gpus, int n_layers, int last_from,
                                       std::string& err) {
    if (counts.size() != n_gpus) {
        err = "--layer-split takes a layer count for every GPU (" + std::to_string(n_gpus) + ")";
        return {};
    }
    std::vector<int> ends;
    int end = 0;
    for (const int c : counts) {
        if (c < 1) {
            err = "--layer-split: every GPU takes at least one layer";
            return {};
        }
        ends.push_back(end += c);
    }
    if (end != n_layers)
        err = "--layer-split: the counts add up to " + std::to_string(end) + " layers, the model has " +
              std::to_string(n_layers);
    else if (ends.size() < 2 || ends[ends.size() - 2] > last_from)
        err = "--layer-split: the last GPU takes the layers from " + std::to_string(last_from) +
              " on (the drafter reads them)";
    if (!err.empty()) return {};
    return ends;
}

/// The stages' ends (the layer after each card's last) on the fewest of the cards, in order, whose room (bytes) holds
/// the layers, layer l taking cost[l]: each card but the last filled in turn while a layer remains for every card
/// after it, the last taking the rest, `last` bytes besides and at least the layers from `last_from` (those whose
/// cells or rows the drafter reads).  Empty: they do not hold them.  (A card filled to its room reads most of a token's
/// weights: the 31B's Q8_0 over three cards decoded 21.0 tok/s so, 23.9 spread by split_stages.)
inline std::vector<int> fill_stages(const std::vector<uint64_t>& cost, const std::vector<uint64_t>& room, uint64_t last,
                                    int last_from) {
    const int nl = (int) cost.size();
    const int last_start = std::min(last_from, nl - 1);   // the last card's first layer, at the latest
    for (size_t n = 1; n <= room.size() && (int) n <= nl; ++n) {
        std::vector<int> ends;
        int l = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            const int most = last_start - (int) (n - 2 - i);   // (a layer left for each card before the last)
            uint64_t used = 0;
            const int first = l;
            while (l < most && used + cost[(size_t) l] <= room[i]) used += cost[(size_t) l++];
            if (l == first) return {};   // a card that holds no layer: more cards do not help
            ends.push_back(l);
        }
        uint64_t need = last;
        for (int k = l; k < nl; ++k) need += cost[(size_t) k];
        if (need <= room[n - 1]) {
            ends.push_back(nl);
            return ends;
        }
    }
    return {};
}

/// fill_stages' cards, each card's bytes (the last's `last` among them) in proportion to its room, a layer on the card
/// where most of it falls; fill_stages' ends where the layers' sizes do not allow it
inline std::vector<int> split_stages(const std::vector<uint64_t>& cost, const std::vector<uint64_t>& room,
                                     uint64_t last, int last_from) {
    const std::vector<int> filled = fill_stages(cost, room, last, last_from);
    const size_t n = filled.size();
    if (n < 2) return filled;
    const int nl = (int) cost.size();
    const int last_start = std::min(last_from, nl - 1);
    double total = (double) last, rooms = 0;
    for (const uint64_t c : cost) total += (double) c;
    for (size_t i = 0; i < n; ++i) rooms += (double) room[i];
    std::vector<int> ends;
    int l = 0;
    double done = 0, room_before = 0;
    for (size_t i = 0; i + 1 < n; ++i) {
        room_before += (double) room[i];
        const double target = total * room_before / rooms;   // the bytes the cards up to this one take
        const int most = last_start - (int) (n - 2 - i);
        const int first = l;
        uint64_t used = 0;
        while (l < most && used + cost[(size_t) l] <= room[i] &&
               (l == first || done + (double) cost[(size_t) l] / 2 <= target)) {
            used += cost[(size_t) l];
            done += (double) cost[(size_t) l++];
        }
        if (l == first) return filled;
        ends.push_back(l);
    }
    uint64_t need = last;
    for (int k = l; k < nl; ++k) need += cost[(size_t) k];
    if (need > room[n - 1]) return filled;
    ends.push_back(nl);
    return ends;
}

}   // namespace lamina::core
