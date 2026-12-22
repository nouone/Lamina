// include/lamina/prefill/experts.hpp - the prompt path's routed experts on one GPU.
//
// A prompt chunk uses nearly every expert of every layer.  Its experts go through in batches of consecutive ones in the
// order run_layer gets them (Prefill: by row count with offload or in a later stage, else by id): per batch one
// submission of staging copies, one for each run of adjacent arena blobs among the experts the GPU's cache does not
// hold, one dequantization launch, one gather of the batch's rows, the two GEMMs of each expert with a SwiGLU between
// them, and one ordered add of every row, times its routing weight, into its token's sum.  A token's experts add up in
// the order of the batches.  A chunk uses many of the experts a layer streams, so they are copied ahead
// (`prefetch_*`), the likeliest first, while the prompt path's dense work runs and before the routing is known; the
// ones the routing picks that did not make it stream batch by batch.
//
// Local: on the prompt path's own GPU and stream, reading the chunk's MoE input and adding into its MoE output there.
// Remote: on another GPU. The first GPU copies the chunk's MoE input (FP16, or a short chunk's rounded to q8_1 as the
// experts read it: rounds_input) to pinned host memory; the second copies it in, computes the experts the first one's
// cache lacks - from its own cache when it holds them - and returns their sums (FP16: they stay below ~20) the same
// way, while the first computes the experts its cache holds.  Where the two GPUs have peer access (core::PeerLinks;
// Windows gives GeForce cards none) the input and the sums cross by peer copies instead, one buffer straight into the
// other (set_peer).  A remote runner without staging (`streams` false) is a later tier's: it takes the experts its
// cache holds alone, from the same host copy of the input (set_host_input), so the second GPU streams fewer
// (Prefill::set_helpers); on a card behind an x4 link its rows cross two such links, which pays where the experts it
// spares the second GPU are large (UD-Q4_K_XL's: a 2-4K-token part 15% sooner; IQ3_S's 4-10% later).
#pragma once

#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/prefill/transfer_policy.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lamina::prefill {

/// A runner's share of a layer's routed rows, one run_layer call's: expert experts[j] serves rows [off[j], off[j + 1]),
/// row r being token src[r] with routing weight w[r].
struct ExpertPass {
    std::vector<int32_t> experts, off, src;
    std::vector<float> w;
    /// None: no experts, off {0}.
    void clear() {
        experts.clear();
        src.clear();
        w.clear();
        off.assign(1, 0);
    }
};

class ExpertRunner {
public:
    static constexpr int64_t kInputPieceTokens = 2048;
    ExpertRunner();
    ~ExpertRunner();
    ExpertRunner(const ExpertRunner&) = delete;
    ExpertRunner& operator=(const ExpertRunner&) = delete;
    /// A runner taken over whole (a new one in a failed one's place: `r = ExpertRunner()`), the one held before ended;
    /// a runner moved from is only ended or assigned.
    ExpertRunner(ExpertRunner&&) noexcept;
    ExpertRunner& operator=(ExpertRunner&&) noexcept;

    /// For chunks of up to `max_chunk` tokens on `device`.  `stream`: the prompt path's stream on that device (local),
    /// or null (remote: its own streams; `main_device` is made current again after every call).  `cache`/`res`: the
    /// device's expert cache and its residency (n_layers x n_expert slots, -1 when not held), or null.  `streams`:
    /// whether experts its cache does not hold come its way (staging buffers).
    bool init(int device, int main_device, void* stream, core::ExpertSource* src, const core::ExpertCache* cache,
              const int32_t* res, int64_t n_expert, int64_t max_chunk, bool streams, std::string& err);
    /// Device bytes of the buffers for chunks of `chunk` tokens, of the model's experts' layout `lay`.
    static uint64_t bytes_needed(const lamina::kernels::cpu::ExpertLayout& lay, int64_t chunk, int64_t n_expert,
                                 bool remote, bool streams);
    /// The same with its prefetch area (prefetch_area).
    uint64_t bytes_for(int64_t chunk, const int32_t* skip) const;
    /// The prefetch area for chunks of `chunk` tokens, for the residency `skip` (see prefetch_need) and its own as
    /// they are now: the measured copy-ahead window, or space for reuse between two passes, at most prefetch_need.
    /// A larger area lends more cache slots, refilled after the prompt.
    uint64_t prefetch_area(int64_t chunk, const int32_t* skip) const;
    /// Host-pumped copies for a local pipeline stage. Remote runners always use this scheduling. Before init.
    void set_incremental(bool on);
    /// Measured host-to-device rate for this device. Before init; independent of scheduling.
    void set_transfer(TransferPolicy policy);
    /// Dense-work microseconds per token, used at the next sizing/binding, never midway through a binding.
    void set_overlap(double us);
    /// The buffers for chunks of up to `chunk` tokens, carved from `region` (`bytes` long, e.g. lent cache slots), or
    /// with a null region from its own allocation (made once, for `max_chunk` tokens).  Before the first layer of
    /// every prompt that uses a region, and of the next one.  `area`: device
    /// memory for the prefetched blobs; null: what the region has left.
    bool bind(void* region, uint64_t bytes, int64_t chunk, std::string& err, void* area = nullptr,
              uint64_t area_bytes = 0);
    /// Bytes of prefetch area that hold a layer's streamed experts: the largest layer's experts that neither its
    /// cache nor `skip` (another GPU's residency, n_layers x n_expert, or null) holds, and a margin.
    uint64_t prefetch_need(const int32_t* skip) const;
    /// The same before a runner exists: `res` its cache's residency, `streams` as init's, `shift` set_shift's.
    static uint64_t prefetch_need(const lamina::kernels::cpu::ExpertLayout& lay, const int32_t* res,
                                  const int32_t* skip, int64_t n_expert, bool streams, double shift = 0.0);
    /// --prompt-shift (Prefill::set_shift): a layer's prefetch area also holds that share of the experts `skip` holds,
    /// for chunks of kShiftMinTokens and more.
    void set_shift(double fraction);
    /// The shortest chunk --prompt-shift applies to: below it (IQ3_S, both GPUs: +3.3% time at 2K tokens, +1.4% at 4K,
    /// -1.1% at 8K) copying an expert costs the second GPU more than computing it saves the first.
    static constexpr int64_t kShiftMinTokens = 8192;
    /// Copies ahead while the dense steps run.  `prefetch_begin`, before the routing of a layer of a chunk of `chunk`
    /// tokens: the experts to copy, the likeliest first (those its cache holds are skipped), up to the area's bytes
    /// and the bound transfer budget.  A second GPU's runner then takes them a piece at a time in that order:
    /// `prefetch_next` queues the next piece (~1 ms of copies) into the prefetch area on its copy stream,
    /// `prefetch_pending` counts the pieces that have not landed, `prefetch_left` whether experts remain that fit.
    /// The main GPU's queues the ones that fit at once, in id order (its host thread can sit in a full launch queue
    /// through the dense steps; its batches run in id order and wait only for their own copies).  run_layer of that
    /// layer reads them there and streams the rest.
    bool prefetch_begin(int64_t layer, int64_t chunk, const std::vector<int32_t>& experts, std::string& err);
    bool prefetch_next(std::string& err);
    int prefetch_pending() const;
    bool prefetch_left() const;
    /// After the routing, before run_layer of the layer's first pass: `experts`, which both passes read.  Those its
    /// cache does not hold and that were not copied ahead stream into the copy-ahead area's free room in their
    /// batch's staging copies, where the second pass reads them; staging would copy them once a pass.
    void keep_for_pass(const std::vector<int32_t>& experts);

    /// Remote: pinned [max_chunk, n_embd]: the MoE input goes in here, the sums come out here (both FP16).
    uint16_t* host_input() const;
    uint16_t* host_sum() const;
    /// Remote: its input comes from `host`, another remote runner's host_input (the stage's GPU fills it once for all
    /// of them), in place of a buffer of its own.  After init.
    void set_host_input(uint16_t* host);
    /// Remote, before a layer's stage_input and run_layer calls: `input`, the caller's FP16 MoE input [T, n_embd] on
    /// its GPU (init's main_device), which stage_input copies the rows from, and `sums`, the caller's FP16 buffer
    /// [T, n_embd], which run_layer copies its sums into: peer copies, made by the card whose context has the other's
    /// memory (core::PeerLinks).  Null: through host memory (host_input, host_sum).  `input_q8`: the caller's rows of
    /// round_input, for a stage_input of those (or null).
    void set_peer(const uint16_t* input, uint16_t* sums, const void* input_q8 = nullptr);
    /// Whether set_peer gave it the caller's buffers: its sums reach the caller's own at piece_done
    bool peer() const;
    /// Its GPU (init's device)
    int device() const;
    /// Whether `layer`'s experts read their input rounded to q8_1, at any count of a kInputPieceTokens chunk's rows:
    /// its rows can cross to it as round_input's, 44% fewer bytes than in FP16.
    bool rounds_input(int64_t layer) const;
    /// Local: `rows` rows of the MoE input `x` (FP16) rounded once for `layer`'s experts, their signs in them, into
    /// `out` (mmq::q8_row_bytes a row), on the prompt path's stream.
    void round_input(int64_t layer, const uint16_t* x, void* out, int64_t rows);
    /// Whether its cache holds `layer`'s expert `e`.
    bool holds(int64_t layer, int32_t e) const;
    /// Remote, before run_layer of the same layer: rows [t0, t0 + rows) of the input, copied in once `ready` (an
    /// event of the first GPU, recorded once host_input holds them, or with set_peer's input once they are written
    /// there) has passed; a chunk's rows in pieces, as they reach host_input or are written.  `q8`: rows of
    /// round_input (every runner's rounds_input), a chunk's one piece.
    void stage_input(int64_t t0, int64_t rows, cudaEvent_t ready, bool q8 = false);

    /// Layer `layer` of a chunk of T tokens, the rows `pass` holds of tokens [t_begin, t_end): each row times its
    /// weight adds to its token's sum.  Local: reads `input` [T, n_embd] (FP16) and adds into `sum` [T, n_embd],
    /// queued on the prompt path's stream.  Remote: `input` and `sum` are null, the input came through stage_input,
    /// and the sums of [t_begin, t_end) reach host_sum (with set_peer the caller's sums buffer) in pieces of `piece`
    /// rows (t_begin a multiple of it), piece_done(k) recorded as piece k lands; a layer's calls cover [0, T) in
    /// order.  Returns once the work is queued.
    bool run_layer(int64_t layer, int64_t T, int64_t t_begin, int64_t t_end, const ExpertPass& pass, int64_t piece,
                   const uint16_t* input, float* sum, std::string& err);
    cudaEvent_t piece_done(int64_t k) const;
    /// Called after each batch's work is queued (Prefill::set_pacing; false: stop, the caller's error), or null.
    void set_pace(std::function<bool()> f);

    int64_t experts_resident = 0;     ///< expert-layer groups served from its cache
    int64_t experts_streamed = 0;     ///< expert blobs copied from the arena
    int64_t experts_prefetched = 0;   ///< ...of which ahead of the routing
    double ms_host = 0;               ///< host time queuing its work
    double ms_gpu = 0;                ///< remote: its GPU time from the input's arrival (all layers but the last)

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}   // namespace lamina::prefill
