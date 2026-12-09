// include/lamina/core/disk_tier.hpp - the prompt caches' disk tier (SequenceCache's park, every path's): parked
// conversations in files of a folder of this process's own, within a budget, read and written past the file cache
// through a pinned stage of two halves.
//
// A conversation's files: its K/V cells in blocks, each a range of cells laid out as the engine copies that range
// (Copy: the engine's own copy, with what it knows of where its cells are - on several GPUs, on cell cards), and
// records of a fixed size (checkpoints, snapshots) in slots of a second file.  A block is at most a stage half, so it
// is read and written whole, and the next block's copy to or from the GPUs runs beside the last one's file I/O.  A
// conversation that keeps its file while it is live appends a block from where the file stops holding its sequence.
#pragma once

#include "lamina/platform/spill.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace lamina::core {

/// One conversation's files.
struct DiskFile {
    uint64_t serial = 0;
    std::string kv_path, ck_path;
    struct Block {
        int64_t lo, hi;   ///< its cells [lo, hi)
        uint64_t off;     ///< where it starts in the K/V file
        uint64_t bytes;   ///< its layout's bytes
    };
    std::vector<Block> blocks;                         ///< lo ascending; a later block's cells over an earlier one's
    int64_t cells = 0;                                 ///< the blocks hold the sequence's cells [0, cells)
    uint64_t kv_end = 0;                               ///< where the next block goes in the K/V file (whole pages)
    uint64_t kv_size = 0;                              ///< the K/V file's length
    std::vector<std::pair<int64_t, uint32_t>> slots;   ///< a record's key and its slot
    uint32_t n_slots = 0;
    std::vector<uint32_t> free_slots;   ///< slots of records that went
    const uint32_t* slot(int64_t key) const {
        for (const auto& [k, s] : slots)
            if (k == key) return &s;
        return nullptr;
    }
    /// Where the next block goes once the blocks from cell `lo` on go (they hold cells the sequence rewrote).
    uint64_t end_at(int64_t lo) const {
        uint64_t end = kv_end;
        for (size_t b = blocks.size(); b-- > 0 && blocks[b].lo >= lo;) end = blocks[b].off;
        return end;
    }
    /// The records whose key `held` keeps stay; the others go, their slots free for the next ones in slot order.
    template <class Held> void retain(Held held) {
        for (size_t i = 0; i < slots.size();) {
            if (held(slots[i].first)) {
                ++i;
                continue;
            }
            free_slots.push_back(slots[i].second);
            slots.erase(slots.begin() + (std::ptrdiff_t) i);
        }
    }
    /// The record `key` goes: its slot is free for the next one.
    void forget(int64_t key) {
        for (size_t i = 0; i < slots.size(); ++i)
            if (slots[i].first == key) {
                free_slots.push_back(slots[i].second);
                slots.erase(slots.begin() + (std::ptrdiff_t) i);
                return;
            }
    }
    /// Its sequence is rewritten from `at` on: the blocks hold it up to there.
    void cut(int64_t at) { cells = std::min(cells, at); }
};

class DiskTier {
public:
    /// The engine's copy of cells [lo, hi) between its device(s) and `host`, laid out as its copy of cells [lo, held)
    /// (hi <= held; the RAM park's copy is lo = 0).  To the device the ranges come in order, from the first block's.
    using Copy = std::function<bool(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host)>;
    /// That layout's bytes for cells [lo, held).
    using Bytes = std::function<uint64_t(int64_t lo, int64_t held)>;
    /// Cells [lo, hi) of a copy in RAM into `out`, laid out as Copy lays out [lo, hi).
    using Pack = std::function<void(int64_t lo, int64_t hi, uint8_t* out)>;
    static constexpr uint64_t kFloor = uint64_t(4) << 30;   ///< the disk's free bytes the tier never takes

    DiskTier() = default;
    ~DiskTier();
    DiskTier(const DiskTier&) = delete;
    DiskTier& operator=(const DiskTier&) = delete;

    /// A folder of this process's own under `root` (the ended engines' folders there removed), its budget (0: min(32
    /// GiB, a quarter of the disk's free space)) never into kFloor, records of `slot_bytes`, the stage.  false, with
    /// `msg` saying why; else `msg` says where and how much.
    bool open(const std::string& root, uint64_t budget, uint64_t slot_bytes, std::string& msg);
    uint64_t budget() const { return budget_; }
    uint64_t slot_bytes() const { return slot_; }
    /// A file's bytes on the disk: its K/V file and its records' slots.
    uint64_t bytes(const DiskFile& f) const { return f.kv_size + (uint64_t) f.n_slots * slot_; }
    /// The bytes the disk can still take: its free bytes above kFloor (UINT64_MAX: unknown).
    uint64_t room() const;
    /// open()'s and room()'s arithmetic for a disk with `free` bytes free (SpillDir::kFreeUnknown where they cannot be
    /// read): the bytes above kFloor (UINT64_MAX when unknown); a budget asked for (0: min(32 GiB, a quarter of the
    /// free bytes; 32 GiB when unknown)) within that room.
    static uint64_t room_of(uint64_t free);
    static uint64_t budget_of(uint64_t asked, uint64_t free);
    /// A new conversation's files (made when first written).
    std::unique_ptr<DiskFile> make();
    /// Its files go (the object stays the caller's).
    void remove(const DiskFile& f);
    /// Its K/V file goes, its records stay: the next put_cells writes its cells from 0.
    void drop_cells(DiskFile& f);

    /// The bytes put_cells takes in a file for cells [lo, hi): its blocks, each in whole pages.
    uint64_t size_of(int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes) const;
    /// The bytes `f` grows by with a block of `block` bytes from cell `lo` on and `records` new records (its free
    /// slots taken first).
    uint64_t growth(const DiskFile& f, int64_t lo, uint64_t block, size_t records) const {
        const uint64_t end = f.end_at(lo), slots = f.free_slots.size();
        return (end + block > f.kv_size ? end + block - f.kv_size : 0) +
               (records > slots ? records - slots : 0) * slot_;
    }
    /// Cells [lo, hi) from the device to the end of `f`, in blocks of whole `unit`s of cells (the last may be short);
    /// `f.cells` is then hi.  `lo` a multiple of `unit`, at most `f.cells` (else refused: the file would claim cells
    /// it never held).
    bool put_cells(DiskFile& f, int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes, const Copy& copy);
    /// Cells [lo, hi) of a copy in RAM to the end of `f`, as put_cells lays them out (`pack` reads them from the copy).
    bool put_copy(DiskFile& f, int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes, const Pack& pack);
    /// The cells of a block from `lo` on: whole units whose layout fits a stage half (put_cells' and put_copy's
    /// blocks; fewer where [lo, hi) holds fewer).
    int64_t block_cells(int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes) const {
        return std::min(hi - lo, step(lo, hi, unit, bytes));
    }
    /// The first `cells` cells of `f`'s blocks to the device, in order (each block up to where the next one starts);
    /// more than `f.cells` refused.
    bool get_cells(const DiskFile& f, int64_t cells, const Copy& copy);
    /// A record of `key`, the `n` bytes at `p` (slot_bytes() at most), in a slot of `f`'s own; and back.  `fits`: the
    /// buffer has room for n rounded up to whole pages, so a page-aligned one is written or read as it is; else
    /// through the stage.
    bool put_record(DiskFile& f, int64_t key, const void* p, uint64_t n, bool fits = false);
    bool get_record(const DiskFile& f, int64_t key, void* p, uint64_t n, bool fits = false);

private:
    /// Cells per block: whole units whose layout fits a stage half (one block where [lo, hi) fits whole).
    int64_t step(int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes) const;
    bool append(DiskFile& f, int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes,
                const std::function<bool(int64_t lo, int64_t hi, uint8_t* host)>& fill);

    lamina::platform::SpillDir dir_;
    uint64_t budget_ = 0, slot_ = 0, half_ = uint64_t(64) << 20;
    uint8_t* stage_[2] = {nullptr, nullptr};
    bool registered_[2] = {false, false};
    uint64_t serial_ = 0;
};

}   // namespace lamina::core
