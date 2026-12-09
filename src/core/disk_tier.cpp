// src/core/disk_tier.cpp - see include/lamina/core/disk_tier.hpp.
#include "lamina/core/disk_tier.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <future>

namespace lamina::core {

namespace {
using lamina::platform::kSpillAlign;
using lamina::platform::spill_align_up;

double mib(uint64_t b) { return (double) b / kMiB; }

bool failed(const std::string& why) {
    std::fprintf(stderr, "lamina serve: prompt cache: the disk tier: %s\n", why.c_str());
    return false;
}
}   // namespace

DiskTier::~DiskTier() {
    for (int h = 0; h < 2; ++h) {
        if (registered_[h]) cudaHostUnregister(stage_[h]);
        lamina::platform::spill_free(stage_[h]);
    }
}

uint64_t DiskTier::room_of(uint64_t free) {
    if (free == lamina::platform::SpillDir::kFreeUnknown) return UINT64_MAX;   // (the budget alone)
    return free > kFloor ? free - kFloor : 0;
}

uint64_t DiskTier::budget_of(uint64_t asked, uint64_t free) {
    const uint64_t most = uint64_t(32) << 30;
    const bool known = free != lamina::platform::SpillDir::kFreeUnknown;
    return std::min(room_of(free), asked > 0 ? asked : known ? std::min(most, free / 4) : most);
}

bool DiskTier::open(const std::string& root, uint64_t budget, uint64_t slot_bytes, std::string& msg) {
    int cleaned = 0;
    if (!dir_.open(root, msg, &cleaned)) return false;
    const uint64_t free = dir_.free_bytes();
    const bool known = free != lamina::platform::SpillDir::kFreeUnknown;
    budget_ = budget_of(budget, free);
    slot_ = spill_align_up(slot_bytes);
    char b[200], disk[80] = "its disk's free space unknown";
    if (known) std::snprintf(disk, sizeof disk, "%.0f MiB free on its disk", mib(free));
    if (budget_ < 2 * std::max(slot_, half_)) {
        if (known)
            std::snprintf(b, sizeof b, ": %s, %.0f MiB of them past the last %.0f MiB", disk, mib(room_of(free)),
                          mib(kFloor));
        else std::snprintf(b, sizeof b, ": a budget of %.0f MiB, %s", mib(budget_), disk);
        msg = "too little room in " + root + b;
        dir_.close();
        return false;
    }
    for (int h = 0; h < 2; ++h) {
        stage_[h] = static_cast<uint8_t*>(lamina::platform::spill_alloc(half_));
        if (stage_[h] == nullptr) {
            msg = "its stage could not be allocated";
            dir_.close();
            return false;
        }
        // pinned for every GPU's copies (portable); pageable where the driver refuses: the copies wait for themselves
        registered_[h] = cudaHostRegister(stage_[h], (size_t) half_, cudaHostRegisterPortable) == cudaSuccess;
        if (!registered_[h]) (void) cudaGetLastError();
    }
    std::snprintf(b, sizeof b, ", up to %.0f MiB (%s)%s", mib(budget_), disk,
                  registered_[0] && registered_[1] ? "" : ", through a pageable stage");
    msg = dir_.path() + b;
    if (cleaned > 0)
        msg += ", " + std::to_string(cleaned) + " folder" + (cleaned == 1 ? "" : "s") + " of ended engines removed";
    return true;
}

uint64_t DiskTier::room() const { return room_of(dir_.free_bytes()); }

std::unique_ptr<DiskFile> DiskTier::make() {
    auto f = std::make_unique<DiskFile>();
    f->serial = ++serial_;
    f->kv_path = dir_.file(std::to_string(f->serial) + ".kv");
    f->ck_path = dir_.file(std::to_string(f->serial) + ".ckpt");
    return f;
}

void DiskTier::remove(const DiskFile& f) {
    lamina::platform::spill_remove(f.kv_path);
    lamina::platform::spill_remove(f.ck_path);
}

void DiskTier::drop_cells(DiskFile& f) {
    lamina::platform::spill_remove(f.kv_path);
    f.blocks.clear();
    f.cells = 0;
    f.kv_end = f.kv_size = 0;
}

int64_t DiskTier::step(int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes) const {
    if (bytes(lo, hi) <= half_) return std::max<int64_t>(hi - lo, unit);   // (one block)
    // a unit's bytes over a sample of them (the layout's fixed parts spread over it), then fewer until a block fits
    const int64_t probe = std::max<int64_t>(unit, std::min<int64_t>(hi - lo, unit * 1024) / unit * unit);
    const uint64_t per = std::max<uint64_t>(1, bytes(lo, lo + probe) / (uint64_t) (probe / unit));
    int64_t n = std::max<int64_t>(1, (int64_t) ((half_ - (uint64_t(1) << 20)) / per)) * unit;
    while (n > unit && bytes(lo, std::min(hi, lo + n)) > half_) n = std::max(unit, n / unit * 7 / 8 * unit);
    return n;
}

uint64_t DiskTier::size_of(int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes) const {
    if (lo >= hi || unit <= 0) return 0;   // (put_cells refuses such a unit)
    const int64_t n = step(lo, hi, unit, bytes);
    uint64_t total = 0;
    for (int64_t c0 = lo; c0 < hi; c0 += n) total += spill_align_up(bytes(c0, std::min(c0 + n, hi)));
    return total;
}

bool DiskTier::append(DiskFile& f, int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes,
                      const std::function<bool(int64_t lo, int64_t hi, uint8_t* host)>& fill) {
    // cells from where the file holds its sequence or before (no gap the file would claim), on the unit's grid
    if (unit <= 0 || lo < 0 || hi < lo || lo % unit != 0 || lo > f.cells)
        return failed("cells [" + std::to_string(lo) + ", " + std::to_string(hi) + ") in units of " +
                      std::to_string(unit) + " cannot follow a file of " + std::to_string(f.cells));
    // the blocks from `lo` on hold cells the sequence has rewritten since: the new ones go in their place
    f.kv_end = f.end_at(lo);
    while (!f.blocks.empty() && f.blocks.back().lo >= lo) f.blocks.pop_back();
    f.cells = std::min(f.cells, lo);
    if (lo >= hi) {
        f.cells = std::max(f.cells, hi);
        return true;
    }
    lamina::platform::SpillFile file;
    std::string err, io_err;
    if (!file.open(f.kv_path, true, err)) return failed(err);
    const int64_t n = step(lo, hi, unit, bytes);
    std::future<bool> io;   // the last block's write, beside the next block's fill
    bool ok = true, filled = true;
    int h = 0;
    for (int64_t c0 = lo; ok && c0 < hi; c0 += n, h ^= 1) {
        const int64_t c1 = std::min(c0 + n, hi);
        const uint64_t b = bytes(c0, c1), padded = spill_align_up(b);
        if (padded > half_) {
            ok = failed("a block of " + std::to_string(c1 - c0) + " cells is past the stage");
            break;
        }
        ok = filled = fill(c0, c1, stage_[h]);   // (half h's last write was waited for a turn ago)
        if (io.valid() && !io.get()) ok = false;
        if (!ok) break;
        const uint64_t off = f.kv_end;
        io = std::async(std::launch::async,
                        [&file, &io_err, p = stage_[h], off, padded] { return file.write(off, p, padded, io_err); });
        f.blocks.push_back({c0, c1, off, b});
        f.kv_end += padded;
    }
    if (io.valid() && !io.get()) ok = false;
    f.kv_size = std::max(f.kv_size, f.kv_end);
    if (!ok) return io_err.empty() ? (filled ? false : failed("a copy from the GPU failed")) : failed(io_err);
    f.cells = hi;
    return true;
}

bool DiskTier::put_cells(DiskFile& f, int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes, const Copy& copy) {
    return append(f, lo, hi, unit, bytes,
                  [&](int64_t c0, int64_t c1, uint8_t* host) { return copy(c0, c1, c1, host, true); });
}

bool DiskTier::put_copy(DiskFile& f, int64_t lo, int64_t hi, int64_t unit, const Bytes& bytes, const Pack& pack) {
    return append(f, lo, hi, unit, bytes, [&](int64_t c0, int64_t c1, uint8_t* host) {
        pack(c0, c1, host);
        return true;
    });
}

bool DiskTier::get_cells(const DiskFile& f, int64_t cells, const Copy& copy) {
    if (cells < 0 || cells > f.cells)
        return failed(std::to_string(cells) + " cells asked of a file of " + std::to_string(f.cells));
    size_t n = 0;
    while (n < f.blocks.size() && f.blocks[n].lo < cells) ++n;
    if (n == 0) return true;
    lamina::platform::SpillFile file;
    std::string err, io_err;
    if (!file.open(f.kv_path, false, err)) return failed(err);
    auto read = [&](size_t i, int h) {
        return file.read(f.blocks[i].off, stage_[h], spill_align_up(f.blocks[i].bytes), io_err);
    };
    bool ok = read(0, 0), copied = true;
    std::future<bool> io;   // the next block's read, beside this one's copy
    for (size_t i = 0; ok && i < n; ++i) {
        const int h = (int) (i % 2);
        if (i + 1 < n) io = std::async(std::launch::async, [&read, i, h] { return read(i + 1, 1 - h); });
        const DiskFile::Block& b = f.blocks[i];
        // each block up to where the next one starts (the newer cells there are the next one's)
        const int64_t end = std::min({b.hi, cells, i + 1 < f.blocks.size() ? f.blocks[i + 1].lo : b.hi});
        if (end > b.lo) ok = copied = copy(b.lo, end, b.hi, stage_[h], false);
        if (io.valid() && !io.get()) ok = false;
    }
    if (io.valid()) (void) io.get();
    if (!ok)
        return copied ? failed(io_err.empty() ? "a block could not be read" : io_err)
                      : failed("a copy to the GPU failed");
    return true;
}

bool DiskTier::put_record(DiskFile& f, int64_t key, const void* p, uint64_t n, bool fits) {
    if (n > slot_) return failed("a record of " + std::to_string(n) + " bytes is past its slot");
    const bool reuse = !f.free_slots.empty();
    const uint32_t s = reuse ? f.free_slots.back() : f.n_slots;
    const uint64_t at = (uint64_t) s * slot_, len = spill_align_up(n);
    lamina::platform::SpillFile file;
    std::string err;
    if (!file.open(f.ck_path, true, err)) return failed(err);
    const uint8_t* const b = static_cast<const uint8_t*>(p);
    bool ok = true;
    if (fits && (uintptr_t) p % kSpillAlign == 0) {
        ok = file.write(at, p, len, err);   // (a buffer of whole pages: as it is)
    } else {                                // through the stage, a half at a time
        for (uint64_t w0 = 0; ok && w0 < len; w0 += half_) {
            const uint64_t w = std::min(half_, len - w0), k = std::min(w, n - w0);
            std::memcpy(stage_[0], b + w0, (size_t) k);
            std::memset(stage_[0] + k, 0, (size_t) (w - k));
            ok = file.write(at + w0, stage_[0], w, err);
        }
    }
    if (!ok) return failed(err);
    f.slots.push_back({key, s});
    if (reuse) f.free_slots.pop_back();
    else ++f.n_slots;
    return true;
}

bool DiskTier::get_record(const DiskFile& f, int64_t key, void* p, uint64_t n, bool fits) {
    const uint32_t* s = f.slot(key);
    if (s == nullptr) return failed("no record " + std::to_string(key) + " in its file");
    const uint64_t at = (uint64_t) *s * slot_, len = spill_align_up(n);
    lamina::platform::SpillFile file;
    std::string err;
    if (!file.open(f.ck_path, false, err)) return failed(err);
    uint8_t* const b = static_cast<uint8_t*>(p);
    bool ok = true;
    if (fits && (uintptr_t) p % kSpillAlign == 0) {
        ok = file.read(at, p, len, err);
    } else {
        for (uint64_t w0 = 0; ok && w0 < len; w0 += half_) {
            const uint64_t w = std::min(half_, len - w0);
            ok = file.read(at + w0, stage_[0], w, err);
            if (ok) std::memcpy(b + w0, stage_[0], (size_t) std::min(w, n - w0));
        }
    }
    return ok || failed(err);
}

}   // namespace lamina::core
