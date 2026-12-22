// include/lamina/core/layer_split.hpp - a model's layers split over GPUs, for the engine paths that hold every weight
// in VRAM (Gemma 4, NemoChonk): the fewest cards that hold the layers, each card's share in proportion to its room,
// --layer-split's counts, the context every card holds and a prompt chunk's rows.  Header-only and GPU-free (the
// engines' plans and lamina check's share it).
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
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

/// A layer split whose cards may leave MoE layers' routed experts in RAM, read across their links (Layer::in_ram on
/// Gemma 4 and Mistral 5 Nano): each layer's weights (its routed experts' bytes, `experts`, among them) and its bytes
/// a cell of the context, the last card's bytes besides (`last`, and a cell `last_cell`), each card's room past its
/// reserve, the engine's buffers on each card at a context (`buffers`), and a card's window stage where its layers
/// keep experts in RAM (`window` blobs of its widest such layer's)
struct RamSplit {
    std::vector<uint64_t> weights, per_cell, experts, room;
    uint64_t last = 0, last_cell = 0;
    int64_t n_expert = 1, window = 0;
    int last_from = 0;
    std::function<uint64_t(int64_t cells)> buffers;
    std::vector<char> ram;   // [layer]: its experts stay in RAM

    uint64_t last_at(int64_t cells) const { return last + last_cell * (uint64_t) cells; }
    std::vector<uint64_t> cost_at(int64_t cells) const {
        std::vector<uint64_t> c = weights;
        for (size_t l = 0; l < c.size(); ++l) c[l] += per_cell[l] * (uint64_t) cells - (ram[l] ? experts[l] : 0);
        return c;
    }
    std::vector<uint64_t> room_at(int64_t cells) const {
        const uint64_t b = buffers(cells);
        std::vector<uint64_t> r;
        for (const uint64_t x : room) r.push_back(x > b ? x - b : 0);
        return r;
    }
    /// The window's stage layer l's card takes where its experts stay in RAM
    uint64_t stage_of(size_t l) const { return ram[l] ? (uint64_t) window * (experts[l] / (uint64_t) n_expert) : 0; }
    /// split_stages' ends at `cells` where each of their cards holds its layers, else none.  The layers in RAM are the
    /// last MoE ones, so the last card's share counts their stage: left out, the split fills that card to its room and
    /// the stage then overflows it.
    std::vector<int> split_at(int64_t cells) const {
        uint64_t stage = 0;
        for (size_t l = 0; l < ram.size(); ++l) stage = std::max(stage, stage_of(l));
        std::vector<int> ends = split_stages(cost_at(cells), room_at(cells), last_at(cells) + stage, last_from);
        return !ends.empty() && overflow(ends, cells) < 0 ? ends : std::vector<int>{};
    }
    /// The first of the stages `ends` whose card does not hold its layers at `cells` (and its window's stage), -1: none
    int overflow(const std::vector<int>& ends, int64_t cells) const {
        const std::vector<uint64_t> c = cost_at(cells), r = room_at(cells);
        int lo = 0;
        for (size_t s = 0; s < ends.size(); ++s) {
            uint64_t need = s + 1 == ends.size() ? last_at(cells) : 0, stage = 0;
            for (int l = lo; l < ends[s]; ++l) {
                need += c[(size_t) l];
                stage = std::max(stage, stage_of((size_t) l));
            }
            if (need + stage > r[s]) return (int) s;
            lo = ends[s];
        }
        return -1;
    }
    /// The stages at `cells`: --layer-split's (`fixed`) where their cards hold them, else split_at's
    std::vector<int> ends_at(const std::vector<int>& fixed, int64_t cells) const {
        if (fixed.empty()) return split_at(cells);
        return overflow(fixed, cells) < 0 ? fixed : std::vector<int>{};
    }
    /// Experts in RAM, a layer at a time, until the stages hold at `cells`: the last MoE layer whose experts are on its
    /// card, of the whole model, or with `fixed` of the first card that overflows
    void fill_ram(const std::vector<int>& fixed, int64_t cells) {
        while (ends_at(fixed, cells).empty()) {
            const int s = fixed.empty() ? -1 : overflow(fixed, cells);
            const int lo = s <= 0 ? 0 : fixed[(size_t) s - 1], hi = s < 0 ? (int) ram.size() : fixed[(size_t) s];
            int l = hi;
            while (l-- > lo && (experts[(size_t) l] == 0 || ram[(size_t) l])) {}
            if (l < lo) return;
            ram[(size_t) l] = 1;
        }
    }
};

}   // namespace lamina::core
