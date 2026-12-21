// include/lamina/gemma4/split.hpp - Gemma 4's layer split over GPUs (lamina/core/layer_split.hpp) and the facts both
// plans size it by (the engine's, src/gemma4/gemma4_load.cpp, and lamina check's, src/server/model_config.cpp).
// Header-only and GPU-free.
#pragma once

#include "lamina/core/layer_split.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/gemma4/kernel_sizes.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::gemma4 {

inline constexpr int64_t kPlanCells = 32768;   ///< the context a split's plan keeps room for without --max-context

/// E2B and E4B stay on one GPU: their per-layer inputs and the cells their last layers share cross every layer
inline bool one_card(const Geometry& g) { return g.n_ple > 0 || g.n_kv_layers < g.n_layers; }

/// A window layer's cells: its window and a decode or verify forward's rows past it
inline int64_t ring_cells(const Geometry& g) { return g.n_swa + sizes::kMaxT; }

/// A cell's K (or V) of layer l in FP16: its KV heads' values
inline uint64_t kv_cell_bytes(const Geometry& g, int64_t l) { return (uint64_t) g.kv_width(l) * sizeof(uint16_t); }

/// Layer l's own K and V: a cell's (a full layer's) or its ring's (a window layer's); none where it reads another
/// layer's cells
inline uint64_t cell_bytes(const Geometry& g, int64_t l) {
    return l < g.n_kv_layers ? 2 * kv_cell_bytes(g, l) * (uint64_t) (g.full(l) ? 1 : ring_cells(g)) : 0;
}

/// The first layer the last card takes: from the last window and full layers on with a drafter (it reads their
/// cells), else the last alone
inline int last_card_from(const Geometry& g, bool drafter) {
    return (int) (drafter ? std::min(g.last_full(), g.last_swa()) : g.n_layers - 1);
}

using lamina::core::context_cells;
using lamina::core::counted_stages;
using lamina::core::fill_stages;
using lamina::core::grown_rows;
using lamina::core::split_stages;

}   // namespace lamina::gemma4
