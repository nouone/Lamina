// include/lamina/core/tier_gpu.hpp - a GPU as another expert tier (--second-gpu's GPUs, one object each).
//
// It holds experts no GPU before it holds (the profile's next ranks, then the conversation's, through its own
// AdaptiveTier) and computes them for each layer of a verify window while the CPU pool computes the misses.
// It never spins on host memory: per layer the host launches captured graphs once the CPU pool's workers have
// started (copy the plan and the activations in, the grouped experts, their rows out), and the last one writes
// the rows into the window's own rows in mapped host memory and raises a flag there, which the first GPU waits for;
// so it keeps its latency on a GPU that also drives a display (a graph spinning there stalls whenever the desktop
// draws).  The rows cross PCIe in 16-byte stores: written one float at a time they took ~0.2 ms a layer and slowed the
// CPU pool's RAM reads.  One graph per format pair, group-count bucket and part, every one captured at the start
// (init, init_prefetch: a capture on first use, 0.02-0.7 ms, held up the token's window): the grouped kernels' grids
// are sized for the bucket.  Native packs only: the kernels are the first GPU's hit path.
//
// Prefetch: between a layer's CPU pool and the next layer's ring the RAM is idle (the first GPU's serial part, ~0.28 ms
// a layer), and this GPU's x16 link copies ~12 MiB in that time: 4 UD-Q4_K_XL or ~7 IQ3_XXS experts.  The next layer's
// likeliest experts that neither GPU holds go into a few slots of their own, and that layer's share takes them from
// there: its own experts start at once, the prefetched ones once their copies have landed.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace lamina::core {

/// A layer's share of a tier: group g is the expert in slot `slots[g]` (of its cache, or a prefetch slot's code),
/// its entries `entries[starts[g] .. starts[g + 1])`, each a routed entry of the window (token * k + j)
struct TierShare {
    const int32_t* slots = nullptr;
    const int32_t* starts = nullptr;
    const int32_t* entries = nullptr;
    int n_groups = 0;
};

class TierGpu {
public:
    TierGpu() = default;
    ~TierGpu();
    TierGpu(const TierGpu&) = delete;
    TierGpu& operator=(const TierGpu&) = delete;

    /// Buffers for windows of up to `max_t` tokens with `k` routed experts each, on `device`; the caller then opens
    /// and fills `cache()` with that device current.  The device current before a call is current again after it.
    /// `lay`: the model's experts' layout (the run's, which outlives the tier).
    bool init(int device, int64_t n_embd, int64_t n_ff, int max_t, int64_t k,
              const lamina::kernels::cpu::ExpertLayout& lay, std::string& err);
    ExpertCache& cache() { return cache_; }
    int device() const { return dev_; }

    /// The prefetched experts a tier holds at most
    static constexpr int kPrefetchMax = 16;
    /// Room for `slots` prefetched experts (at most kPrefetchMax) of up to `blob_bytes`, and the graphs that read them.
    /// After init().
    bool init_prefetch(int slots, uint64_t blob_bytes, std::string& err);
    int prefetch_slots() const { return pre_max_; }
    /// Starts copying `layer`'s experts ids[0..n) (n <= prefetch_slots(), `bytes` each from the pinned blobs `src`)
    /// into the prefetch slots, once the last submitted layer is done with them.
    bool prefetch(int64_t layer, const int32_t* ids, const uint8_t* const* src, int n, uint64_t bytes,
                  std::string& err);
    /// A share's slot for prefetch slot p: below -1, the cache's slots counting from 0 and none being -1
    static constexpr int32_t prefetch_code(int p) { return -2 - p; }
    /// The prefetch slot holding (`layer`, `expert`) as its code, or -1
    int32_t prefetched_slot(int64_t layer, int32_t expert) const {
        if (layer != pre_layer_) return -1;
        for (int p = 0; p < pre_n_; ++p)
            if (pre_ids_[p] == expert) return prefetch_code(p);
        return -1;
    }

    /// One layer's share: `x` holds the window's native gate/up activation rows and `x_stride` is the source row
    /// stride.  Native K layers use Q8_K rows; legacy layers use q8_1 rows.  Entry i's row goes to row i of `out`
    /// (n_embd floats, mapped host memory), and then `*flag` is set to `ring`.
    bool submit(int64_t layer, const uint8_t* x, int64_t x_stride, int n_tok, const TierShare& share, float* out,
                uint32_t* flag, uint32_t ring, std::string& err);
    /// False, with the reason, when its work so far failed; does not wait.
    bool healthy(std::string& err) const;
    /// Recorded after the last submitted share: the last work that may read its cache and prefetch slots.
    cudaEvent_t done_event() const { return ev_; }

    int64_t layers = 0, experts = 0, entries_done = 0;
    int64_t prefetch_copied = 0, prefetch_used = 0;   ///< experts copied ahead / of those, computed here

private:
    static constexpr bool is_prefetch(int32_t slot) { return slot < -1; }
    static constexpr int prefetch_index(int32_t slot) { return -2 - slot; }
    const lamina::kernels::cpu::ExpertLayout* lay_ = nullptr;   // init's
    /// Whether two layers' formats take the same graphs (the kernels' types, their activations and Q5_K rounding)
    static bool same_graphs(const lamina::kernels::cpu::NativeFmt& a, const lamina::kernels::cpu::NativeFmt& b);
    /// A share's graph of format `f` for `groups` (a bucket), of `part`; `prep`: it copies the plan and the
    /// activations in (the first launch of a layer)
    bool record_graph(const lamina::kernels::cpu::NativeFmt& f, int groups, int part, bool prep, GraphExec& exec,
                      std::string& err);
    /// The graphs of `kind` for every format pair and bucket
    bool capture(int kind, std::string& err);
    /// `layer`'s graph of `kind` for `groups` (1..cap_)
    cudaGraphExec_t graph(int64_t layer, int groups, int kind) const;
    /// The plan of `share` in mapped memory, `ng` its groups of each part
    void fill_plan(const TierShare& share, float* out, uint32_t* flag, uint32_t ring, int ng[2]);

    int dev_ = -1, max_t_ = 0;
    int64_t n_embd_ = 0, n_ff_ = 0, k_ = 0, cap_ = 0;   // k_: the routed experts a token
    ExpertCache cache_;
    Stream s_;
    Event ev_;
    // pinned staging (portable, mapped): the activations (q8_1 rows) and the plan
    Mapped<uint8_t> x_, plan_;
    DeviceBuffer d_xq_, d_plan_, d_scratch_;
    DeviceBuffer d_rows_;    // floats: the rows, then copied out in full transactions
    DeviceBuffer d_count_;   // the rows-out kernel's block counter
    DeviceBuffer d_signs_;   // the rotated experts' down sign vector, n_ff floats (null: identity or none)
    // part 0: the experts in its cache, launched at once (with the plan's and the activations' copy in); part 1: the
    // prefetched ones, after their copies - with that copy where part 0 has no groups, else after part 0
    enum Kind { kOwn, kPrefetchFirst, kPrefetchAfter, kKinds };
    std::vector<int> fmt_of_;          // a layer's format pair
    std::vector<int64_t> fmt_layer_;   // a format pair's first layer
    std::vector<int> buckets_;         // the group counts the grids are sized for, ascending, the last cap_
    std::vector<uint8_t> bucket_of_;   // a group count's bucket
    std::vector<GraphExec> graphs_;    // [format pair][bucket][kind]
    // prefetch slots, their copy stream, and the event of the last copies
    DeviceBuffer d_pre_;
    uint64_t pre_cap_ = 0;
    int pre_max_ = 0, pre_n_ = 0;
    int64_t pre_layer_ = -1;
    int32_t pre_ids_[kPrefetchMax] = {};
    Stream pre_s_;
    Event pre_ev_;
};

}   // namespace lamina::core
