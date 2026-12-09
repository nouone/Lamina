// include/lamina/core/expert_source.hpp - the expert pool's adapter to the host loop.
//
// The verify window's ring hands the pool, per layer and token group, the NORMED activation rows `x_f`, each token's k
// routed expert ids and their router weights, and takes `n_tok * k` rows of n_embd back.  This is the piece that turns
// those into the pool's native runs.  Nothing here is clever, and that is the point: the pool, the kernel and the
// window are each verified, so this file has exactly one job - get the CONTRACT between them right.
//
// THE CONTRACT, and each clause is a way to be wrong:
//
//   1. **`x_f` IS THE SAME PINNED BUFFER EVERY LAYER.**  Its ADDRESS never changes, so the `ActQ` cannot be
//      cached by pointer - a cache keyed on `x_f` would quantize layer 0 and reuse it for every later layer, which
//      is a finite, plausible, completely wrong token.  There is no cache here at all: the conversion is one pass
//      over a row, and a correct answer is worth more than the microseconds.
//   2. **THE POOL DOES NOT APPLY THE ROUTER WEIGHT.**  The combine (`native_moe_gather_combine`) sums
//      `w[i] * parts[i]` on the device.  Applying it here as well would apply the weight twice, which is
//      invisible in a single layer and compounds over the layers.
//   3. **EACH LAYER'S BLOBS ARE ITS LAYOUT'S** (`ExpertLayout`, read from the pack): formats, widths and blob size,
//      and a model whose expert tensors do not match them is REFUSED rather than mis-indexed - a blob read with
//      another layer's sizes walks into the next expert's bytes without faulting.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/platform/slice_read.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::platform {
class MadeGate;
}

namespace lamina::core {

class TierGpu;

/// GPUs that hold experts beside the main GPU's cache (--second-gpu A[,B,C]): up to three, each computing the experts
/// it holds of a verify window's layer beside the CPU pool.
constexpr int kMaxGpuTiers = 3;

/// Where one routed expert's bytes come from: the resident arena (ArenaExpertSource) in the engine.
class ExpertSource {
public:
    virtual ~ExpertSource() = default;

    /// The blob (layout().blob_bytes(layer) bytes) for `(layer, expert)`, or nullptr if it cannot be produced.  Callers
    /// hold many at once (a window's jobs, a cache's fills): it stays valid while the source is open, until the source
    /// moves its blobs (ArenaExpertSource's placement: before generation and between requests, nothing reading them).
    virtual const uint8_t* blob(int64_t layer, int64_t expert) = 0;

    /// The experts' layout: each layer's formats and blob bytes (the model's, as its run read them from the pack).
    virtual const lamina::kernels::cpu::ExpertLayout& layout() const = 0;
    /// Blobs touched, for the driver to report.  A source that does not count returns 0.
    virtual int64_t reads() const { return 0; }

    /// Whether `blob(layer, expert)` lies in page-locked, CUDA-registered memory, so an
    /// asynchronous host-to-device copy can DMA it directly (no staging copy on the CPU).
    virtual bool pinned(int64_t layer, int64_t expert) const {
        (void) layer;
        (void) expert;
        return false;
    }

    /// The DEVICE address of a pinned, mapped blob (the GPU can read it over PCIe), or null.
    virtual const uint8_t* device_alias(int64_t layer, int64_t expert) const {
        (void) layer;
        (void) expert;
        return nullptr;
    }
    /// Whether `layer`'s blobs in RAM have device aliases (the PCIe share can read them).  Not device_alias(layer, 0):
    /// that expert may live only in VRAM.
    virtual bool layer_mapped(int64_t layer) const { return device_alias(layer, 0) != nullptr; }

    /// Whether `blob(layer, expert)` exists.  False for an expert that lives only in VRAM (--vram-pin-gib): a GPU
    /// holds it for good and computes it, so no path may ask the RAM for it.
    virtual bool in_ram(int64_t layer, int64_t expert) const {
        (void) layer;
        (void) expert;
        return true;
    }
};

/// How a PCIe group reaches the main GPU (--pcie-mode): the copy engine stages it (DMA: `GpuPlanSink::fetch`), the
/// grouped kernel reads the mapped arena directly, or a copy kernel stages it inside the window's graph.
enum class PcieMode : int { Dma, Direct, Kernel };

/// `ExpertDispatch::pcie_num`'s unit: 1 / (1 << kPcieShareBits) of a layer's distinct missed experts
constexpr int kPcieShareBits = 8;
constexpr int kPcieShareOne = 1 << kPcieShareBits;

/// The PCIe share of a verify window's layer - missed experts the main GPU reads over PCIe - written by
/// the pool (mapped host memory) right after the ring and published before the CPU starts its own share.  (The
/// experts in its VRAM tier the window decides itself, from the residency the pool reads too.)  Groups of entries
/// that share a blob: `ptr2[q]` is staging slot q (DMA) or the arena's device alias, its entries dst/tok
/// [start2[q], start2[q + 1]).  counts[1] = entries, counts[2] = groups.
/// The GPU tiers' list's header (GpuPlanSink::gpu2_list): the entries' count, then each tier's end
constexpr int kTierListHeader = 1 + kMaxGpuTiers;
struct GpuPlanSink {
    int32_t* counts = nullptr;
    int32_t* dst = nullptr;               ///< cap: the entry's row of parts (token * k + j)
    int32_t* tok = nullptr;               ///< cap: the entry's token
    unsigned long long* ptr2 = nullptr;   ///< cap
    int32_t* start2 = nullptr;            ///< cap + 1
    unsigned long long staging = 0;
    int64_t staging_cap = 0;
    int64_t cap = 0;
    /// Whether the window takes a PCIe share (`--pcie-frac` > 0): the pool publishes one every layer, else none.
    bool pcie = false;
    void (*publish)(void* ctx) = nullptr;
    /// Starts the DMA copies of `n` host blobs (pinned) into staging slots 0..n-1 and signals the GPU when they land.
    void (*fetch)(void* ctx, const uint8_t* const* src, int n, size_t bytes) = nullptr;
    void* ctx = nullptr;
    /// How a PCIe group reaches the GPU: but by DMA (`fetch`), `ptr2` holds the arena's device alias.
    PcieMode pcie_mode = PcieMode::Dma;
    /// The GPU tiers' shares of this token group (mapped; null without a tier): their entries, tier by tier,
    /// [n, each tier's end (kTierListHeader words so far), entries], and per tier the flag its graph raises to `ring`
    /// once its rows are in `out`, which the main GPU waits for.  The pool raises a tier's flag itself when that tier
    /// takes no share, and sets its `tier_ring` to `ring` once the flag is raised or a share is submitted.
    int32_t* gpu2_list = nullptr;
    uint32_t* tier_flag[kMaxGpuTiers] = {};
    uint32_t ring = 0, tier_ring[kMaxGpuTiers] = {};
    /// Per tier, where its rows go in place of `out` (the same rows of parts): the main GPU's own rows of the token
    /// group, which the tier's kernel stores into over its peer access (core::PeerLinks), so that the main GPU takes
    /// none from host memory; null: `out`.
    float* tier_out[kMaxGpuTiers] = {};
    /// This token group's activations as the window's router wrote them (mapped): the rows the pool takes, `xk_stride`
    /// bytes apart, when it takes them so: ggml's Q8_K rows (`pool_takes_q8k`) or the q8_1 rows (`pool_takes_q8_1`),
    /// else null (the pool quantizes the floats); and the q8_1 rows (n_embd / 32 blocks each) the GPU tiers take.
    const uint8_t* xk = nullptr;
    int64_t xk_stride = 0;
    const uint8_t* x1 = nullptr;
};

/// Whether the pool takes a native layer's gate/up activation as ggml's Q8_K rows (`GpuPlanSink::xk`): its format's
/// vec_dot_type (the i-quants', the K-quants'), and not the Q2_0 kernels' own.
inline bool pool_takes_q8k(const lamina::kernels::cpu::NativeFmt& f) {
    return f.gu_type != GgmlType::Q2_0 && f.gu_act == GgmlType::Q8_K;
}
/// Whether it takes the q8_1 rows: a Hadamard-folded layer's, rotated on the GPU for its own experts.
inline bool pool_takes_q8_1(const lamina::kernels::cpu::NativeFmt& f) { return f.had_gu; }

/// The adapter's own state.  One per session, reused every layer so the token path allocates nothing.
struct ExpertDispatch {
    lamina::kernels::cpu::ExpertPool* pool = nullptr;
    ExpertSource* src = nullptr;
    int64_t n_expert = lamina::kernels::cpu::NE;

    /// The layer being dispatched (the window's ring sets it before each call).
    int64_t layer = 0;

    /// The verify windows' routed (token, expert) entries the main GPU's VRAM held, and those it read over PCIe (its
    /// share of the misses, below); the tiers' and the CPU's are tier_entries and multi_entries: every routed entry
    /// is one of the four (vram_entries, routed_entries).
    int64_t cache_hits = 0;
    int64_t pcie_entries = 0;
    /// The routed entries a GPU's VRAM held (the main GPU's cache, the tiers'): the hits a request's DONE counts
    int64_t vram_entries() const { return cache_hits + tier_entries; }
    /// Every routed entry: the VRAM's, the PCIe share's and the CPU's (a request's lookups)
    int64_t routed_entries() const { return vram_entries() + pcie_entries + multi_entries; }
    /// The residency table (`n_layers x n_expert`, slot or -1): the host's copy of what the device hit path reads
    /// (`Verifier::residency`).  The pool leaves a resident expert's rows to the GPU.
    const int32_t* host_res = nullptr;
    /// The verify window: one quantized activation per token, the multi-token jobs, and each expert's last entry
    /// while a layer's entries are grouped by expert (-1 between layers).
    std::vector<lamina::kernels::cpu::ActQ> act_multi;
    /// A native pack's per-token activations (MAXT x kNativeActBytes).
    std::vector<uint8_t> nact_multi;
    std::vector<lamina::kernels::cpu::ExpertJobMulti> jobs_multi;
    std::vector<int16_t> last_of;
    /// The verify window's plan (required: a window without one is refused), its PCIe share: `pcie_num` /
    /// kPcieShareOne of each layer's distinct missed experts (the last ones in routing order) read by the GPU over
    /// PCIe.
    GpuPlanSink* plan = nullptr;
    int pcie_num = 0;
    int64_t pcie_experts = 0;                                   ///< distinct experts the GPU read
                                                                ///< over PCIe in verify windows
    double ms_plan = 0, ms_actq = 0, ms_jobs = 0, ms_run = 0;   ///< verify-window dispatch sections
    /// Decayed routing counts per (layer, expert) during decode (sized by the caller; empty = off),
    /// which the driver uses to swap the most-routed missing experts into the VRAM tier between rounds.
    std::vector<float> usage;
    int64_t multi_misses = 0;    ///< distinct (layer, expert) pairs the CPU computed in verify windows
    int64_t multi_entries = 0;   ///< routed (token, expert) entries the CPU served in verify windows
    /// Routed (token, expert) entries per (layer, expert) in verify windows, when the caller sizes it: how many of
    /// the entries a cache of the N most-routed experts would serve.
    std::vector<uint32_t> routed;
    /// The GPU tiers past the main GPU (verify windows), in order: an expert the main GPU's cache does not hold is
    /// computed on the first tier that holds it (`res`, n_layers x n_expert, slot or -1) or has prefetched it, beside
    /// the CPU pool.
    struct GpuTier {
        TierGpu* gpu = nullptr;
        const int32_t* res = nullptr;
        uint64_t prefetch_bytes = 0;   ///< per layer, its likeliest experts no GPU holds, copied there ahead
        int64_t entries = 0;           ///< routed entries it served
        /// Left out for now (--second-gpu-sleep-us: its GPU sleeps, or its clocks' lock is still on its way): the
        /// experts it holds go to the tiers after it or to the CPU, but for one that only its VRAM holds.
        bool asleep = false;
        int64_t groups = 0;   ///< distinct (layer, expert) pairs it computed
        int64_t slept = 0;    ///< ... it holds and left to others while asleep
    };
    GpuTier tiers[kMaxGpuTiers];
    int n_tiers = 0;
    int64_t tier_entries = 0;      ///< routed entries the tiers served, all of them
    int64_t tier_skipped = 0;      ///< layers the CPU took the tiers' shares of (it was quicker)
    uint64_t tier_min_bytes = 0;   ///< a layer's miss bytes from which the tiers take their shares
    std::string tier_err;          ///< `fail` points here when a tier's GPU failed
    /// Set when the dispatch could not produce an answer.  The window's ring has no error channel, so this is
    /// where a source failure surfaces: the driver checks it after the window rather than the engine computing
    /// from a half-filled `out`.
    ///
    /// **`failed` LATCHES AND `fail` IS ONLY THE MESSAGE.**  Clearing the message must not re-arm the adapter:
    /// a window that failed at layer 5 has already fed the combine whatever `out` held, so every layer after it
    /// is built on a hole - and resuming into a plausible-looking token is the exact outcome this whole
    /// mechanism exists to prevent.  `failed` is what the short-circuit reads.
    bool failed = false;
    const char* fail = nullptr;
    int64_t fail_layer = -1;
    int64_t fail_expert = -1;
};

/// The pool for a verify window of `n_tok` tokens.  `x_f` is (n_tok, n_embd), `ids` (n_tok, k) and
/// `out` (n_tok * k, n_embd).  Each distinct missed expert is computed once for all the tokens routed to it;
/// resident experts' rows are the main GPU's (left unwritten: it reads its own from VRAM), and each
/// GPU tier writes its share's rows itself, after this returns (`GpuPlanSink::tier_flag`).
void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out);
/// Copies `layer`'s likeliest experts that no GPU holds to the tiers' prefetch slots (each tier's `prefetch_bytes`,
/// the first tier's filled first), where that layer's dispatch finds them; `ids`/`w` (n_tok, k) are the layer's
/// predicted routing (`Verifier::set_predict`).
void expert_prefetch_multi(ExpertDispatch& d, int64_t layer, const int32_t* ids, const float* w, int64_t n_tok,
                           int64_t k);

// =================================== THE RESIDENT ARENA ====================================
//
// A mapping of the experts' file ran the pool at ~19 GB/s against 42.8 GB/s from resident memory: mapped,
// file-backed pages are the ones the OS drops from the standby list when it wants memory, and the expert stream then
// re-faults from disk.  So the arena reads the experts from the model's GGUF once at startup into anonymous memory
// the OS has no cheaper reason to evict: one pinned block per layer (cudaHostAlloc, portable and mapped), which the
// GPUs need for cache fills, the prompt path and the PCIe share of the misses.  Registering one reserved range
// instead (cudaHostRegister) is limited to ~42 GiB on Windows once a second GPU's context exists, and past that limit
// every CUDA allocation fails; allocated blocks reach ~75 GiB with one or two GPUs.  The layers past the pinning
// budget share one locked, pageable range; the note says how many layers were pinned.
class ArenaExpertSource : public ExpertSource {
public:
    ArenaExpertSource() = default;
    ~ArenaExpertSource() override;
    ArenaExpertSource(const ArenaExpertSource&) = delete;
    ArenaExpertSource& operator=(const ArenaExpertSource&) = delete;

    /// Allocates the arena and reads the experts into it from set_gguf's shards.  Prints nothing; the caller reports
    /// `note()` and the load rate, because those are the two numbers that say whether the arena is the one that was
    /// asked for.
    bool open(int64_t n_layers, int64_t n_expert, int threads, std::string& err);
    /// Before open(): the model's experts' layout (the run's, which outlives the arena).
    void set_layout(const lamina::kernels::cpu::ExpertLayout& lay) { lay_ = &lay; }
    const lamina::kernels::cpu::ExpertLayout& layout() const override { return *lay_; }
    /// Before open(): the model's GGUF shards (lamina::gguf_split_paths), whose expert tensors are found by name.
    void set_gguf(const std::vector<std::string>& shards) { gguf_ = shards; }
    /// Before open(): the experts (n_layers x n_expert, non-zero) that live only in VRAM.  The arena leaves them
    /// out (a 119.5 GiB Q8_0 then fits a 125.7 GiB machine), blob() has none for them, and `read_file_blob` reads
    /// one from the model for the GPU that keeps it.
    void set_vram_only(std::vector<uint8_t> mask) { vram_only_ = std::move(mask); }
    /// Before open(), --no-file-cache: the experts read from the GGUF past the OS file cache (Windows: unbuffered
    /// reads; Linux: the pages read dropped from the page cache), read_file_blob's too, which then keeps no second
    /// copy of them.  Where the RAM holds the arena and the cached file together, the cache settles on pages the
    /// later starts' arenas would have had (on this PC the faster ones).  Each start reads the experts from the drive.
    void set_uncached(bool on) { uncached_ = on; }
    void close();

    bool mapped() const { return !layer_base_.empty(); }
    const uint8_t* blob(int64_t layer, int64_t expert) override;
    int64_t reads() const override { return reads_.load(std::memory_order_relaxed); }
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    bool layer_mapped(int64_t layer) const override {
        return layer >= 0 && layer < pinned_layers_ && layer_dev_[(size_t) layer] != nullptr;
    }
    bool in_ram(int64_t layer, int64_t expert) const override {
        return idx_.empty() || idx_[(size_t) (layer * n_expert_ + expert)] >= 0;
    }
    /// One expert's blob read from the model into `dst` (blob_bytes(layer) bytes; any expert, thread-safe): a read a
    /// role from the model's shards, a handle each reading thread holds until release_files.
    bool read_file_blob(int64_t layer, int64_t expert, uint8_t* dst, std::string& err) const;
    /// read_file_blob's handles closed once the start's reads are done (a later read opens them again): under Windows
    /// a cached handle held on a shard slowed the PLE table's unbuffered reads in it, IQ3_S's verify windows by 2.6 ms.
    void release_files() {
        for (lamina::platform::FileAt& f : files_) f.release();
    }
    /// The bytes the arena left out (set_vram_only).
    uint64_t vram_only_bytes() const { return vram_only_bytes_; }
    /// --arena-place (off by default: for RAM whose regions read at different rates, as unpaired DIMMs make):
    /// times each blob's place in the pinned blocks (every physical core reading it; the slow ones again), then swaps
    /// the experts on no GPU out of the slow places with GPU-resident ones in fast places of the same size, in any
    /// pinned layer: the GPU-resident ones the hottest first (the last to move to the CPU as the tiers adapt), the
    /// others the coldest first.  `rank` and `on_gpu` per (layer, expert): the profile's rank (lower: routed more),
    /// whether it stays on a GPU.  Before generation (nothing may read the arena meanwhile).  `line`: what it found
    /// and did, for the startup print; false: LAMINA_LOAD_VERIFY found a moved blob unlike the model's, or could not
    /// read one.
    bool place(const std::vector<int32_t>& rank, const std::vector<uint8_t>& on_gpu, std::string& line);
    /// Between requests, after place(): the swaps for `rank` and `on_gpu` as they are now, on the places it timed
    /// (none with LAMINA_ARENA_PLACE_DRY), the CPU's hottest experts' first; returns how many.  replace_some() makes
    /// up to `max` of them on the calling thread (nothing may read the arena meanwhile) and returns how many are left.
    size_t replan(const std::vector<int32_t>& rank, const std::vector<uint8_t>& on_gpu);
    size_t replace_some(size_t max);

    /// What backing was obtained and why, for the startup print.  "The engine adapts to the machine it is on" is
    /// only true if the engine says what it got.
    const std::string& note() const { return note_; }
    double load_gib_per_second() const { return gib_per_s_; }

private:
    // open()'s steps, its state between them (expert_source.cpp)
    struct OpenState;
    bool index_kept(OpenState& st, std::string& err);
    void map_anonymous(OpenState& st);
    void place_blocks(OpenState& st, lamina::platform::MadeGate& gate);
    void place_tail(OpenState& st, int64_t first);
    void load_layers(OpenState& st, int threads);
    bool settle(OpenState& st, std::string& err);
    void settle_anonymous(OpenState& st);
    bool verify_loaded(const OpenState& st, std::string& err);
    /// LAMINA_LOAD_VERIFY=1: the arena's blobs read again from the model and compared, after the load and each move
    /// (a test)
    static bool load_verify();
    void compose_note(const OpenState& st);
    bool open_files(const OpenState& st, std::string& err);

    const lamina::kernels::cpu::ExpertLayout* lay_ = nullptr;   ///< set_layout's
    std::vector<uint8_t*> layer_base_;        ///< each layer's experts: a pinned block, or a part of `tail_`
    std::vector<const uint8_t*> layer_dev_;   ///< the device alias of each pinned layer (null for the others)
    std::vector<uint8_t*> blocks_;            ///< the pinned blocks, owned (layers [0, blocks_.size()))
    void* tail_ = nullptr;                    ///< the layers past the pinning budget, locked resident, owned
    uint64_t tail_bytes_ = 0;
    uint64_t tail_locked_ = 0;   // of it, what lock_resident locked
    /// Linux (LAMINA_PIN_AFTER_COPY, default on): the arena as one anonymous range the load's threads write into,
    /// each layer page-locked with cudaHostRegister after the load (cudaHostAlloc zeroes and locks it on one thread
    /// first: ~16 s for 55 GiB).  The layers past the first refused registration are locked resident instead.
    void* anon_ = nullptr;
    uint64_t anon_bytes_ = 0;
    std::vector<std::pair<uint8_t*, uint64_t>> registered_;
    uint8_t* anon_lock_ = nullptr;
    uint64_t anon_lock_bytes_ = 0;
    int64_t pinned_layers_ = 0;   ///< layers [0, pinned_layers_) are page-locked and mapped
    int64_t n_expert_ = 0;
    std::atomic<int64_t> reads_{0};   ///< (a counter only; two threads can read blobs at once)
    std::string note_;
    double gib_per_s_ = 0.0;
    std::vector<std::string> gguf_;
    std::vector<uint8_t> vram_only_;
    bool uncached_ = false;
    /// per (layer, expert): its place among its layer's blobs in the arena, -1 for one only in VRAM (empty: all
    /// in the arena, at their expert index)
    std::vector<int32_t> idx_;
    /// per (layer, expert): the pinned block its blob is in once place() moved some (empty: its layer's)
    std::vector<int32_t> blk_;
    /// place()'s places (the mapped blocks' blobs): each block's first, whether each is slow, the (layer, expert) in
    /// each; the swaps replan() left to make
    std::vector<int64_t> place_off_;
    std::vector<uint8_t> place_slow_;
    std::vector<int32_t> place_occ_;
    std::vector<std::pair<size_t, size_t>> pending_;
    size_t pending_at_ = 0;
    std::vector<uint8_t> swap_buf_;
    bool place_dry_ = false;
    int64_t place_block(size_t q) const;
    uint8_t* place_addr(size_t q) const;
    void note_swap(size_t q1, size_t q2);
    // place()'s steps (arena_place.cpp)
    size_t index_places();
    int64_t cpu_places(const std::vector<uint8_t>& on_gpu, bool slow_only) const;
    void swap_places(size_t q1, size_t q2, uint8_t* tmp);
    uint64_t swap_now(const std::vector<std::pair<size_t, size_t>>& swaps);
    bool swap_verified(size_t q1, size_t q2, uint8_t* buf, std::string& why);
    bool verify_swaps(const std::vector<std::pair<size_t, size_t>>& swaps, std::string& line);
    std::vector<std::pair<size_t, size_t>> plan_swaps(const std::vector<int32_t>& rank,
                                                      const std::vector<uint8_t>& on_gpu) const;
    uint64_t vram_only_bytes_ = 0;
    std::vector<std::pair<size_t, uint64_t>> spans_;   ///< per (layer, role): its shard and the tensor's offset
    std::vector<lamina::platform::FileAt> files_;      ///< the shards, read by read_file_blob
};

}   // namespace lamina::core
