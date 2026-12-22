// include/lamina/core/expert_cache.hpp - the VRAM-resident expert tier.
//
// The routed experts a GPU holds, so the CPU pool reads only the others: the SLOT STORAGE and the RESIDENCY TABLE.  It
// allocates a card's slots, fills them from the host arena, and answers `(layer, expert) -> slot or kNotResident`.  It
// computes nothing itself: the GPU computes the experts it holds (the verify window's grouped kernels, the prompt
// path's hit/miss split), the CPU pool the rest.  Which experts it holds: a profile ranked by routing frequency
// (read_expert_profile), learned anew as a run goes (blend_learned_profile).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "lamina/core/device_memory.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/platform/units.hpp"

namespace lamina::core {

/// Where one expert's VRAM lives, or -1.  `int32_t` and not a bool because the slot index is what the kernel
/// needs, and a table that has to be re-derived from a bitmask is a table that will be re-derived differently
/// in the two places that use it.
inline constexpr int32_t kNotResident = -1;

/// --expert-profile builtin: the profile of the model's shape among those built into the programs
/// (data/expert-profiles: Qwen3.8-Flash-Next's 48 x 512, Qwen4-35B-A3B's 40 x 256, Inkling 2 Mini's 24 x 128;
/// Hy4-flash's in the hy4 path's own format), the one --serve starts from when no profile is named.
inline constexpr const char* kBuiltinExpertProfile = "builtin";
/// Its bytes (a profile file's); empty when no built-in profile ranks a model of that shape.
std::string_view builtin_expert_profile(int64_t n_layers, int64_t n_expert);
/// An earlier install's config names Flash-Next's profile as a file of the clone, data/expert-profile.bin, which
/// has moved (data/expert-profiles/qwen3.8-flash-next.bin): true for such a path that is not there.  The built-in
/// profile takes its place (read_expert_profile says so once).
bool legacy_expert_profile_path(const std::string& path);

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` frequency table.
///
/// A profile ranked over a whole trace, rather than the first experts a run happens to route: those are whatever its
/// first prompt touched.  The frequency table is not returned: it is the profile's own working, and the engine measures
/// `h` by running rather than by re-deriving what the file claims.  `path` kBuiltinExpertProfile reads the built-in one
/// of this shape.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

/// Lamina's learned profile: every (layer, expert) pair ranked by its share of its layer's routing counted in this run
/// (`heat`, n_layers x n_expert) plus `w` times a share estimated from `prior` (the profile the engine started from: a
/// pair's 1 / (rank + 1), normalized over its layer), then by its prior rank, then by index. Against upstream's order
/// (the experts resident in VRAM first, then the counts) it keeps the generally routed experts a start places on the
/// GPUs: on content other than the run's it lost less (UD-Q4_K_XL after a 16K prompt +2.0% a round against +8.0%).
/// `per_layer` false: both shares taken over all pairs instead (a model whose looped layers count each visit), the
/// prior's sum added up place by place.
std::vector<std::pair<int32_t, int32_t>> blend_learned_profile(int64_t n_layers, int64_t n_expert,
                                                               const std::vector<double>& heat,
                                                               const std::vector<std::pair<int32_t, int32_t>>& prior,
                                                               double w = 1.0, bool per_layer = true);

/// #477: writes `ranked` in tools/make_profile.py's format, byte for byte: `STRP`, `1, n_layers, n_expert,
/// n_ranked, n_ranked` (uint32), the pairs (uint16 layer, uint16 expert), then the n_layers x n_expert int32 table
/// of each pair's rank (-1: not ranked).  Atomically: a `<path>.tmp` beside it, renamed over `path` once complete,
/// so a reader (the next start) never sees half a file.  False with `err` when it could not be written.  `tail`: bytes
/// after the table, which read_expert_profile passes over (expert_placement.hpp's counts).
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err,
                          std::string_view tail = {});

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    /// Allocates `n_slots * blob_bytes` of DEVICE memory and a `n_layers * n_expert` residency table, and
    /// **CHECKS THE ALLOCATION AGAINST WHAT THE CARD ACTUALLY HAS** rather than assuming the planner was right.
    /// A cache that silently allocates less than it was asked for would report a hit rate for slots it does
    /// not have, which is the shape of error this project keeps paying for.
    /// `vmm`, for the elastic K/V (--kv-grow): the arena in a VMM range (vmm.hpp) instead of one cudaMalloc, so the K/V
    /// can take single chunks of it and give them back; one cudaMalloc where VMM is not available.  The arena is
    /// zeroed, and resident, when it returns (the device waited for).
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err,
              bool vmm = false);
    /// Slots of the given sizes, back to back (a native pack's blobs differ per layer, and a
    /// profile-filled tier never moves an expert to another layer's slot, so each slot keeps its first size), each
    /// taking slot_stride of its blob.
    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err,
                    bool vmm = false);
    /// A sized slot's bytes: its blob, then room for the bytes the prompt path's MMQ reads past the blob's last
    /// matrix where it reads the expert in its slot (prefill/experts.cpp; Q8_0's down 136), 256-byte aligned.  Every
    /// place that sizes slots counts them with it.
    static constexpr int64_t kSlotGuard = 256;
    static int64_t slot_stride(int64_t blob) { return (blob + kSlotGuard + 255) / 256 * 256; }
    /// Byte offset of each slot in the arena (null for uniform slots).
    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
    void close();

    /// The slots `open` allocated.
    int64_t slots() const { return slots_; }
    /// The bytes of every slot.
    int64_t bytes() const { return slot_end(slots_); }
    double gib() const { return (double) bytes() / kGiB; }

    /// `(layer, expert)` -> slot index, or `kNotResident`.  Bounds-checked: a bad layer or expert returns
    /// `kNotResident` rather than reading whatever is adjacent in the table.
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for `(layer, expert)`: the start's placement.  Returns the slot, or `kNotResident`
    /// when the cache is full - it never evicts.  The adaptive tier (`adaptive_tier.hpp`) moves experts later in a
    /// residency table of its own, writing their slots through `device_slot`.
    int32_t admit(int64_t layer, int64_t expert);

    /// One slot's fill from the host: `bytes` of `blob` (its own size where it is smaller than the slot, a native
    /// pack's; 0: the slot's).
    struct SlotFill {
        int32_t slot = -1;
        const uint8_t* blob = nullptr;
        int64_t bytes = 0;
        bool pinned = false;   ///< the blob in pinned host memory: sent with the other pinned ones as one submission
    };

    /// The device address of one slot.
    uint8_t* device_slot(int32_t slot);
    const uint8_t* device_slot(int32_t slot) const;

    /// The fills queued on `stream`, those of pinned blobs as one submission and the others a copy each (copy_runs);
    /// nothing waits for them: a kernel or verify_slot reads the slots once the stream has passed them (verify_slot's
    /// legacy stream is not ordered against a `cudaStreamNonBlocking` one).  False before any copy where a slot is
    /// outside the arena, a blob is null or larger than its slot (slot_room), rather than writing past it; false with
    /// the runtime's error where a copy is refused (those before it queued).
    bool fill_slots(const std::vector<SlotFill>& fills, void* stream, std::string& err);

    /// Reads `bytes` of `slot` (0: its room) back to the host and compares them to `host_blob`, byte for byte.
    /// **THE ONLY THING THAT SAYS THE CACHE HOLDS THE EXPERT IT CLAIMS TO.**  A slot table that is right about
    /// indices and wrong about bytes produces a plausible token, which is exactly the failure this project has paid
    /// for most often.  False where `bytes` passes the slot's room.
    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// The bytes slot `slot` (a valid one) holds: a sized slot's stride less its guard, a uniform slot's blob
    int64_t slot_room(int32_t slot) const {
        return off_.empty() ? blob_ : (int64_t) (off_[(size_t) slot + 1] - off_[(size_t) slot]) - kSlotGuard;
    }

    /// The arena's range (null: one cudaMalloc).
    VmmRange* vmm_range() { return vmm_.get(); }
    /// Byte offset of slot `s` in the arena (s == slots(): the end).
    uint64_t slot_offset(int64_t s) const { return off_.empty() ? (uint64_t) s * (uint64_t) blob_ : off_[(size_t) s]; }

private:
    bool make_arena(uint64_t want, const std::string& what, bool vmm, std::string& err);
    void set_slots(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes);
    int64_t slot_end(int64_t n) const { return off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n]; }
    uint8_t* base_ = nullptr;
    std::unique_ptr<VmmRange> vmm_;    ///< the arena's range when it is in VMM (open's `vmm`)
    std::vector<int32_t> residency_;   ///< [n_layers * n_expert] -> slot or kNotResident
    int64_t slots_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t blob_ = 0;
    int64_t next_free_ = 0;
    std::vector<uint64_t> off_;   ///< slot offsets (slots + 1 entries) when sized
};

/// Copies `n` pinned host blobs into VRAM on `stream` as one submission (cudaMemcpyBatchAsync: the copies in any
/// order, the batch in the stream's).  Under WDDM a copy submitted alone raises an interrupt when it completes, on the
/// CPU its GPU's interrupts go to (~10 us there, in the ISR and a DPC); a batch raises one.
bool copy_blobs(void* const* dst, const void* const* src, const size_t* bytes, size_t n, void* stream);
/// The same `n` copies as one submission where every source is `pinned` (copy_blobs), else - and where the runtime
/// refuses the batch - one cudaMemcpyAsync each (a pageable source is staged by the driver).  False when a copy fails
/// (its error the thread's last).
bool copy_runs(void* const* dst, const void* const* src, const size_t* bytes, size_t n, bool pinned, void* stream);

}   // namespace lamina::core
