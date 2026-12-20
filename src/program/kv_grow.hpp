// src/program/kv_grow.hpp - the elastic K/V of Flash-Next's serve loop (--kv-grow, KvGrow): the K/V takes the main
// GPU's expert-cache slots as the context grows and gives them back to short requests; the same slots give their VRAM
// back while Windows' budget for the engine is short (kv_grow.cpp).
#pragma once

#include "prompt_buffers.hpp"

#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace lamina::program {

/// THE ELASTIC K/V (--kv-grow; vmm.hpp; after Niko1221/Strata 0.1.40, 2fbe321 + 4da8a57).  Allocated for the whole
/// --max-context up front, the K/V takes VRAM the expert cache could hold more experts in (at 200K, int8: 7,222 ->
/// 6,142 slots on a 3090, -14% decode).  Now the K/V pools hold physical memory only for the cells the requests reach.
/// When a request needs more, the slots just below the prompt path's loan give up their experts (the CPU computes those
/// from RAM, like any miss) and their whole chunks are mapped into the K/V; a later short request hands them back and
/// the slots refill with the hottest experts.  Neither side's addresses move, so every captured graph stays
/// valid.  The K/V's precision is unchanged.
///
/// WINDOWS' VRAM BUDGET (platform/vram_budget.hpp).  When other programs need the main GPU's VRAM, the same slots give
/// their experts up and their chunks are freed, until the engine is within the budget again; once it has room again
/// for a while, new chunks take them back and they refill with the hottest experts.  Without that the OS moves memory
/// of its own choosing to system RAM, and the windows' kernels slow to the link's speed.
class KvGrow {
public:
    /// What the K/V and the expert cache trade through: the main GPU's cache, its residency table and the table's
    /// device copy, the profile and the adaptive tiers' routing counts (an expert's heat: the counts, then the
    /// profile's rank), the experts in RAM and their layout, the main GPU's adaptive tier, and the quiesce: nothing
    /// running on the device, the adaptive tiers' copies landed (a swap in flight could still be writing a slot given
    /// up here), and no adaptation round in progress
    struct Home {
        lamina::core::ExpertCache* cache = nullptr;
        std::vector<int32_t>* res = nullptr;
        int32_t* d_res = nullptr;
        const std::vector<std::pair<int32_t, int32_t>>* profile = nullptr;
        const std::vector<float>* usage = nullptr;   // (empty: no adaptive tier)
        lamina::core::ExpertSource* src = nullptr;
        const lamina::kernels::cpu::ExpertLayout* lay = nullptr;
        int64_t n_expert = 0;
        lamina::core::AdaptiveTier* tier = nullptr;
        std::function<void()> quiesce;
    };

    bool on = false;
    int64_t top = 0, lo = 0;   // slots [lo, top) hold no expert; their whole chunks may be with the K/V
    int64_t floor = 128;       // the cache keeps at least these slots
    int64_t step = 8192;       // the K/V grows in whole steps of cells
    int64_t cells = 0;         // what every K/V pool holds now

    /// The start's sizing, once the prompt path is set up: the slots below `bound` (below every loan the prompt path
    /// can take) may go to the K/V while the cache keeps `pins` slots at least (its experts only in VRAM); the step
    /// and the floor as LAMINA_KV_GROW_STEP and LAMINA_KV_GROW_FLOOR (tests) set them.  The whole context's K/V must
    /// fit, in those slots and the VRAM free past `vram_reserve_mib`, or with `fit_auto` (no --max-context given) the
    /// longest context that does, in whole steps (context()); without a cache that can give slots up, it is mapped
    /// now.  False, said: it cannot be.
    bool init(const Home& home, int64_t bound, int64_t pins, int64_t max_context, int vram_reserve_mib, bool fit_auto);
    /// The context the K/V holds: init's, or the longest that fits
    int64_t context() const { return max_context_; }
    /// Room for `cells` cells (rounded up to a step); false: no VRAM is left.
    bool ensure(int64_t cells);
    /// A request that needs far fewer cells than the K/V holds gives the rest back: the slots refill with the
    /// hottest experts the GPU does not hold.  False: a CUDA failure left the tier half-changed.
    bool trim(int64_t cells);
    /// Before a request of `n` prompt tokens, `live` the cells of the live sequence (the prompt cache may stash all of
    /// them next): room for its prompt before the prompt cache restores or the prompt path writes a cell (the decode
    /// grows it further).  A K/V far longer than the request is given back only after two such requests in a row: an
    /// agent's short side requests (a title, a summary) between the turns of a long conversation would otherwise
    /// shrink it and grow it again every turn.  Null, else the ERR's words (the tier may be half-changed: the engine
    /// stops, as for a CUDA failure).
    const char* fit(int64_t n, int64_t live);
    /// Whether the loan `l` of the main GPU's cache reaches the slots the K/V may take.
    bool reaches(const SlotLoan& l) const { return on && l.cache == home_.cache && l.first >= 0 && l.first < top; }
    /// Windows' budget short: `bytes` of the cache's VRAM freed - the pool's chunks first, then slots given up as for
    /// the K/V, their chunks freed.  `freed` what it freed (0 at the floor, where it quiesces nothing), `slots` the
    /// slots given up, `moved` the hotter experts moved.  False: a CUDA failure left the tier half-changed.
    bool give_vram(uint64_t bytes, uint64_t& freed, int64_t& slots, int64_t& moved);
    /// The budget's room back: new VRAM for up to `bytes` of what give_vram freed; `got` what was mapped, `slots` the
    /// slots refilled.  False: a CUDA failure left the tier half-changed.
    bool take_vram(uint64_t bytes, uint64_t& got, int64_t& slots);
    /// What give_vram freed and take_vram has not taken back
    uint64_t lent_bytes() const { return (uint64_t) lent_ * lamina::core::vmm_granularity(); }

private:
    /// The mapped chunks wholly inside [lo, top) (a chunk a live slot shares stays), and the unmapped ones from lo's
    int64_t freeable() const;
    int64_t unmapped() const;
    /// Each expert's heat, by its residency index: the adaptive tiers' routing counts, then the profile's rank
    std::vector<float> heats() const;
    /// Slots below `lo` given up until the pool and freeable() make `want` chunks, or to the floor: a hotter expert
    /// in one moves to the loan region's coldest one's slot.  Then every whole chunk in [lo, top) is unmapped into the
    /// pool.  `gave` the slots given up, `moved` the experts moved; false: a CUDA failure.
    bool give_slots(int64_t want, int64_t& gave, int64_t& moved);
    /// `n` chunks mapped from `lo` up, each `take()`'s or new; the slots now wholly mapped refill with the hottest
    /// experts the GPU does not hold (heats()): those just given up first, as the routing counts them.  `back` those
    /// slots, `mapped` the chunks mapped; false: a CUDA failure.
    bool take_slots(int64_t n, const std::function<lamina::core::VmmChunk()>& take, int64_t& back, int64_t& mapped);

    Home home_;
    int64_t max_context_ = 0;
    int64_t lent_ = 0;   // chunks give_vram freed and take_vram has not taken back
    // out of the cache, not (yet) in the K/V; freed at the engine's end: they belong to no range (the in-process
    // engine starts again in this process)
    lamina::core::VmmPool spare_;
    int short_ = 0;   // requests in a row far shorter than the K/V holds (trim after two)
};

}   // namespace lamina::program
