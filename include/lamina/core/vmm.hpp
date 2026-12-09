#pragma once
// CUDA virtual memory (the elastic K/V, --kv-grow): an address range reserved once, whose physical memory is mapped and
// unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks the
// expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls
// are reached through the runtime's entry-point query, so nothing links the driver library.

#include <cstdint>
#include <vector>

namespace lamina::core {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// Card `reader`'s context has card `owner`'s memory (peer access, core::PeerLinks) or no longer has it: a range is
/// readable and writable by its card and by every reader of that card - the chunks mapped from now on, and with `on`
/// those of the ranges mapped already - since cudaDeviceEnablePeerAccess leaves virtual memory out (its access is
/// cuMemSetAccess's alone: without it a peer's kernels fault on the range, and the driver stages a copy between the
/// cards through host memory).  LAMINA_P2P_VMM=0 (an A/B): the card alone, as before.
void vmm_peer(int owner, int reader, bool on);

/// The current device supports it (each card asked once) and the driver's entry points resolved, the first call's
/// card supporting it too.
bool vmm_available();
/// The chunk size (0 when not available): the first call's card's (the cards of one PC have had one size).
uint64_t vmm_granularity();
/// A new physical chunk on card `device` (-1: the current one; 0: out of memory), and its release (none once a fault
/// lost the contexts: the process's end frees them).
VmmChunk vmm_chunk_new(int device = -1);
void vmm_chunk_free(VmmChunk h);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.  A range is the card's that is
    /// current when it is reserved: its chunks are made on that card and opened to it (and to its readers, vmm_peer)
    /// whichever card is current when they are mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);

private:
    friend void vmm_peer(int owner, int reader, bool on);
    bool map_one(int64_t i, VmmChunk h);
    /// The mapped chunks readable and writable by `reader` too (vmm_peer)
    void grant_mapped(int reader);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    int dev_ = -1;              // its card (reserve's current one)
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
};

/// Physical chunks out of every range for now - an expert cache's slots given up, a K/V shrunk, a buffer let go - that
/// the next range to grow takes back, the last given first; the rest freed at the end.  A pool is one device's: its
/// chunks are freed, and mapped by the ranges that take them, with that device current.
class VmmPool {
public:
    VmmPool() = default;
    ~VmmPool() { release_all(); }
    VmmPool(const VmmPool&) = delete;
    VmmPool& operator=(const VmmPool&) = delete;

    void give(VmmChunk h) {
        if (h != 0) h_.push_back(h);
    }
    /// The last chunk given, 0 when there is none (a range's map takes a new chunk then)
    VmmChunk take() {
        if (h_.empty()) return 0;
        const VmmChunk h = h_.back();
        h_.pop_back();
        return h;
    }
    int64_t size() const { return (int64_t) h_.size(); }
    bool empty() const { return h_.empty(); }
    /// The chunks of `r` in [lo, hi) that are mapped, unmapped into the pool
    void unmap_from(VmmRange& r, int64_t lo, int64_t hi) {
        for (int64_t c = lo; c < hi; ++c)
            if (r.mapped(c)) give(r.unmap(c));
    }
    /// The chunks a range could map now: the pool's, and those of the VRAM free (`free_bytes`, cudaMemGetInfo's) above
    /// `reserve` bytes
    int64_t room(uint64_t free_bytes, uint64_t reserve) const {
        const uint64_t g = vmm_granularity();
        return size() + (free_bytes > reserve && g > 0 ? (int64_t) ((free_bytes - reserve) / g) : 0);
    }
    /// Every chunk back to the driver
    void release_all() {
        for (const VmmChunk h : h_) vmm_chunk_free(h);
        h_.clear();
    }

private:
    std::vector<VmmChunk> h_;
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new(dev_);
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}   // namespace lamina::core
