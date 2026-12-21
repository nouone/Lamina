// src/core/expert_cache.cpp - the VRAM tier's slot storage and residency table.  Read the header first.
#include "lamina/core/expert_cache.hpp"
#include "lamina/embedded.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/platform/whole_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

namespace lamina::core {

std::string_view builtin_expert_profile(int64_t n_layers, int64_t n_expert) {
    // data/expert-profiles' files: a model's profile is found by its shape (the header's layers and experts)
    for (const EmbeddedFile& f : profile_file_all()) {
        uint32_t hdr[5] = {0, 0, 0, 0, 0};
        if (f.data.size() < 4 + sizeof hdr || std::memcmp(f.data.data(), "STRP", 4) != 0) continue;
        std::memcpy(hdr, f.data.data() + 4, sizeof hdr);
        if ((int64_t) hdr[1] == n_layers && (int64_t) hdr[2] == n_expert) return f.data;
    }
    return {};
}

bool legacy_expert_profile_path(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path p(path);
    return p.filename() == "expert-profile.bin" && !std::filesystem::exists(p, ec);
}

bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    std::string bytes;
    const bool legacy = path != kBuiltinExpertProfile && legacy_expert_profile_path(path);
    if (path == kBuiltinExpertProfile || legacy) {
        bytes = builtin_expert_profile(n_layers, n_expert);
        if (bytes.empty()) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "read_expert_profile: no profile of a %lldx%lld model is built into the programs - name "
                          "one with --expert-profile",
                          (long long) n_layers, (long long) n_expert);
            err = buf;
            return false;
        }
        if (legacy)
            std::fprintf(stderr,
                         "lamina: %s is not there (the profiles moved to data/expert-profiles): the one built "
                         "into the programs is used, as --expert-profile builtin\n",
                         path.c_str());
    } else if (!lamina::platform::read_whole_file(path, bytes)) {
        err = "read_expert_profile: cannot read " + path;
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (bytes.size() < sizeof magic + sizeof hdr) {
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    std::memcpy(magic, bytes.data(), sizeof magic);
    std::memcpy(hdr, bytes.data() + sizeof magic, sizeof hdr);
    if (std::memcmp(magic, "STRP", 4) != 0) {
        err = "read_expert_profile: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    // the version comes first: the fields after it are only known to be these in a version 1 file, so a later
    // format is refused by its number rather than read as if it were this one
    if (version != 1) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is a version %u profile but this engine reads version 1 - it was "
                      "written by a different release's tools/make_profile.py or --expert-profile-save",
                      path.c_str(), version);
        err = buf;
        return false;
    }
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is %ux%u but this model is %lldx%lld - it is a profile for a "
                      "different artifact",
                      path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    // nothing is sized from the header before the model and the file bound it: a slot holds one of the model's
    // experts, and the pairs are in the file
    if ((int64_t) want > n_layers * n_expert) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "read_expert_profile: %s claims %u slots, more than the model's %lld experts",
                      path.c_str(), want, (long long) (n_layers * n_expert));
        err = buf;
        return false;
    }
    const size_t list = (size_t) n_ranked * 2 * sizeof(uint16_t);
    if (bytes.size() < sizeof magic + sizeof hdr + list) {
        err = "read_expert_profile: the ranked list is truncated";
        return false;
    }
    ranked.assign(n_ranked, {0, 0});
    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (list > 0) std::memcpy(raw.data(), bytes.data() + sizeof magic + sizeof hdr, list);
    // each pair ranked once: a start sizes a slot for each ranked pair and admits them in rank order, so a repeat
    // (whose slot is the first one's) would move every later expert into the slot sized for the pair before it
    std::vector<int32_t> rank_of((size_t) (n_layers * n_expert), -1);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = raw[(size_t) i * 2], e = raw[(size_t) i * 2 + 1];   // (16 bits each: never negative)
        char buf[256];
        if (l >= n_layers || e >= n_expert) {
            std::snprintf(buf, sizeof buf, "read_expert_profile: pair %u is (layer %d, expert %d), out of range", i, l,
                          e);
            err = buf;
            return false;
        }
        int32_t& first = rank_of[(size_t) l * (size_t) n_expert + (size_t) e];
        if (first >= 0) {
            std::snprintf(buf, sizeof buf,
                          "read_expert_profile: pair %u is (layer %d, expert %d), which pair %d ranked: a profile "
                          "ranks each expert once",
                          i, l, e, first);
            err = buf;
            return false;
        }
        first = (int32_t) i;
        ranked[(size_t) i] = {l, e};
    }
    slots = (int64_t) want;
    return true;
}

std::vector<std::pair<int32_t, int32_t>> blend_learned_profile(int64_t n_layers, int64_t n_expert,
                                                               const std::vector<double>& heat,
                                                               const std::vector<std::pair<int32_t, int32_t>>& prior,
                                                               double w, bool per_layer) {
    const size_t n = (size_t) (n_layers * n_expert), ne = (size_t) n_expert;
    std::vector<int64_t> prior_rank(n, (int64_t) n);   // a pair the prior lacks ranks after all it holds
    for (size_t r = prior.size(); r-- > 0;) {          // a pair's first place
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) prior_rank[(size_t) l * ne + (size_t) e] = (int64_t) r;
    }
    std::vector<double> score(n, 0.0);
    const size_t span = per_layer ? ne : n;   // the pairs a share is taken over
    for (size_t l0 = 0; l0 < n; l0 += span) {
        double h = 0, p = 0;
        for (size_t i = l0; i < l0 + span; ++i) h += i < heat.size() ? heat[i] : 0.0;
        if (per_layer) {
            for (size_t i = l0; i < l0 + span; ++i) p += 1.0 / (double) (prior_rank[i] + 1);
        } else {   // (place by place: the sum a caller that ranks every pair adds up)
            std::vector<int64_t> places(prior_rank);
            std::sort(places.begin(), places.end());
            for (const int64_t r : places) p += 1.0 / (double) (r + 1);
        }
        for (size_t i = l0; i < l0 + span; ++i)
            score[i] = (h > 0 && i < heat.size() ? heat[i] / h : 0.0) + w / (double) (prior_rank[i] + 1) / p;
    }
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int64_t) i;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (score[(size_t) a] != score[(size_t) b]) return score[(size_t) a] > score[(size_t) b];
        if (prior_rank[(size_t) a] != prior_rank[(size_t) b]) return prior_rank[(size_t) a] < prior_rank[(size_t) b];
        return a < b;
    });
    std::vector<std::pair<int32_t, int32_t>> ranked(n);
    for (size_t r = 0; r < n; ++r) ranked[r] = {(int32_t) (order[r] / n_expert), (int32_t) (order[r] % n_expert)};
    return ranked;
}

bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err,
                          std::string_view tail) {
    if (n_layers <= 0 || n_expert <= 0 || n_layers > 65535 || n_expert > 65535) {
        err = "write_expert_profile: the model's layout does not fit the format";
        return false;
    }
    std::vector<int32_t> table((size_t) (n_layers * n_expert), -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            err = "write_expert_profile: a ranked pair is out of range";
            return false;
        }
        if (table[(size_t) (l * n_expert + e)] >= 0) {   // (the reader refuses it)
            err = "write_expert_profile: a pair is ranked twice";
            return false;
        }
        table[(size_t) (l * n_expert + e)] = (int32_t) r;
        pairs.push_back((uint16_t) l);
        pairs.push_back((uint16_t) e);
    }
    const uint32_t hdr[5] = {1u, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) ranked.size(),
                             (uint32_t) ranked.size()};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        err = "write_expert_profile: cannot create " + tmp;
        return false;
    }
    // the format is little-endian (make_profile.py's "<"): so is every machine this engine runs on
    bool ok = std::fwrite("STRP", 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), f) == table.size() &&
              (tail.empty() || std::fwrite(tail.data(), 1, tail.size(), f) == tail.size());
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);   // replaces an existing file (MoveFileEx / rename(2))
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        err = "write_expert_profile: cannot write " + path;
        return false;
    }
    return true;
}

ExpertCache::~ExpertCache() { close(); }

bool ExpertCache::open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err,
                       bool vmm) {
    close();
    if (n_slots <= 0) {
        err = "ExpertCache: n_slots must be positive";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0) {
        err = "ExpertCache: n_layers, n_expert and blob_bytes must all be positive";
        return false;
    }
    const std::string what = std::to_string(n_slots) + " slots of " + std::to_string(blob_bytes) + " B";
    if (!make_arena((uint64_t) n_slots * (uint64_t) blob_bytes, what, vmm, err)) return false;
    set_slots(n_slots, n_layers, n_expert, blob_bytes);
    return true;
}

// The slot arena: `want` bytes (`what`: its slots, named in a refusal), in a VMM range with `vmm` where available,
// zeroed and resident when it returns.
bool ExpertCache::make_arena(uint64_t want, const std::string& what, bool vmm, std::string& err) {
    // ---- **THE ALLOCATION IS CHECKED AGAINST THE CARD, NOT AGAINST THE REQUEST.**
    //
    // `cudaMalloc` failing is the easy case. The one that matters is a machine where the weights already own
    // most of VRAM: the cache then takes what is left and `slots()` would report the number ASKED FOR while
    // `device_slot()` walks off the end. So the free-VRAM figure is read and compared BEFORE the allocation,
    // and the two numbers are named in the refusal.
    size_t free_b = 0, total_b = 0;
    if (device_mem_info(&free_b, &total_b) == cudaSuccess) {   // (unified memory: what the OS can give back counts)
        if ((uint64_t) free_b < want) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "ExpertCache: %s take %.2f GiB, but only %.2f GiB of VRAM is free (%.2f of %.2f GiB in "
                          "use): fewer slots fit",
                          what.c_str(), (double) want / kGiB, (double) free_b / kGiB,
                          (double) (total_b - free_b) / kGiB, (double) total_b / kGiB);
            err = buf;
            return false;
        }
    }

    if (vmm && vmm_available()) {
        // the elastic K/V: every chunk mapped now; the K/V may later take some of them (and give them back)
        auto r = std::make_unique<VmmRange>();
        if (!r->reserve(want) || !r->map_range(0, r->chunks(), [] { return (VmmChunk) 0; })) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "ExpertCache: mapping %.2f GiB of VRAM failed: out of memory",
                          (double) want / kGiB);
            err = buf;
            return false;
        }
        base_ = r->base();
        vmm_ = std::move(r);
    } else if (cudaMalloc((void**) &base_, (size_t) want) != cudaSuccess) {
        base_ = nullptr;
        char buf[256];
        std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc(%.2f GiB) failed: %s", (double) want / kGiB,
                      cudaGetErrorString(cudaGetLastError()));
        err = buf;
        return false;
    }
    // Zeroed so a slot read before it is filled is a DETERMINISTIC wrong answer rather than whatever the
    // allocator handed back.  A stale block of a previous process's memory would still sum to finite floats.  And
    // waited for: the legacy stream's memset is not ordered with the fills that follow on streams of their own (a
    // GPU tier of a fixed size had its first slot zeroed after the start's copy into it had landed).
    if (cudaMemset(base_, 0, (size_t) want) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        err = "ExpertCache: zeroing the slot arena failed";
        close();
        return false;
    }
    return true;
}

void ExpertCache::set_slots(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes) {
    residency_.assign((size_t) (n_layers * n_expert), kNotResident);
    slots_ = n_slots;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    blob_ = blob_bytes;
    next_free_ = 0;
}

bool ExpertCache::open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert,
                             std::string& err, bool vmm) {
    close();
    if (slot_bytes.empty() || n_layers <= 0 || n_expert <= 0) {
        err = slot_bytes.empty() ? "ExpertCache: no slots" : "ExpertCache: n_layers and n_expert must be positive";
        return false;
    }
    int64_t mx = 0;
    std::vector<uint64_t> off(slot_bytes.size() + 1, 0);
    for (size_t i = 0; i < slot_bytes.size(); ++i) {
        // 256-byte aligned slots, so every blob starts where the kernels' vector loads expect it
        off[i + 1] = off[i] + (uint64_t) slot_stride(slot_bytes[i]);
        mx = slot_bytes[i] > mx ? slot_bytes[i] : mx;
    }
    const std::string what = std::to_string(slot_bytes.size()) + " slots of their layers' sizes";
    if (!make_arena(off.back(), what, vmm, err)) return false;
    set_slots((int64_t) slot_bytes.size(), n_layers, n_expert, mx);
    off_ = std::move(off);
    return true;
}

void ExpertCache::close() {
    off_.clear();
    if (vmm_) {
        vmm_.reset();   // unmaps and frees every chunk it still holds
        base_ = nullptr;
    } else if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
    }
    residency_.clear();
    slots_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    blob_ = 0;
    next_free_ = 0;
}

int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    return residency_[(size_t) (layer * n_expert_ + expert)];
}

int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    const size_t at = (size_t) (layer * n_expert_ + expert);
    if (residency_[at] != kNotResident) return residency_[at];
    if (next_free_ >= slots_) return kNotResident;   // full: no eviction, deliberately - see the header
    residency_[at] = (int32_t) next_free_;
    return (int32_t) next_free_++;
}

uint8_t* ExpertCache::device_slot(int32_t slot) {
    if (slot < 0 || slot >= slots_) return nullptr;
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

const uint8_t* ExpertCache::device_slot(int32_t slot) const {
    if (slot < 0 || slot >= slots_) return nullptr;
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

bool copy_blobs(void* const* dst, const void* const* src, const size_t* bytes, size_t n, void* stream) {
    if (n == 0) return true;
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;   // the copy engines, beside the kernels
    size_t first = 0;
    return cudaMemcpyBatchAsync(dst, src, bytes, n, &attr, &first, 1, (cudaStream_t) stream) == cudaSuccess;
}

bool copy_runs(void* const* dst, const void* const* src, const size_t* bytes, size_t n, bool pinned, void* stream) {
    if (pinned && copy_blobs(dst, src, bytes, n, stream)) return true;
    (void) cudaGetLastError();   // a batch the runtime refused, or pageable sources
    for (size_t i = 0; i < n; ++i)
        if (cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess)
            return false;
    return true;
}

bool ExpertCache::fill_slots(const std::vector<SlotFill>& fills, void* stream, std::string& err) {
    // [1] the pinned blobs' copies, [0] the others'
    std::vector<void*> dst[2];
    std::vector<const void*> src[2];
    std::vector<size_t> n[2];
    for (const SlotFill& f : fills) {
        uint8_t* const d = device_slot(f.slot);
        if (d == nullptr || f.blob == nullptr) {
            err = d == nullptr ? "ExpertCache::fill_slots: slot " + std::to_string(f.slot) + " is outside 0.." +
                                     std::to_string(slots_ - 1)
                               : std::string("ExpertCache::fill_slots: a host blob is null");
            return false;
        }
        const int64_t room = slot_room(f.slot);
        if (f.bytes > room) {
            err = "ExpertCache::fill_slots: a blob of " + std::to_string(f.bytes) + " bytes for slot " +
                  std::to_string(f.slot) + ", which holds " + std::to_string(room);
            return false;
        }
        const int k = f.pinned ? 1 : 0;
        dst[k].push_back(d);
        src[k].push_back(f.blob);
        n[k].push_back((size_t) (f.bytes > 0 ? f.bytes : room));
    }
    for (int k = 1; k >= 0; --k)
        if (!dst[k].empty() && !copy_runs(dst[k].data(), src[k].data(), n[k].data(), dst[k].size(), k == 1, stream)) {
            err = std::string("ExpertCache::fill_slots: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    return true;
}

bool ExpertCache::verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    const uint8_t* src = device_slot(slot);
    if (src == nullptr) {
        err = "ExpertCache::verify_slot: slot outside the arena";
        return false;
    }
    const int64_t room = slot_room(slot), nb = bytes > 0 ? bytes : room;
    if (nb > room) {
        err = "ExpertCache::verify_slot: " + std::to_string(nb) + " bytes asked of slot " + std::to_string(slot) +
              ", which holds " + std::to_string(room);
        return false;
    }
    // `cudaMemcpy` and not `cudaMemcpyAsync`: this is a startup check, and a check that can be read before it
    // has happened is not a check.
    std::vector<uint8_t> got((size_t) nb);
    const cudaError_t e = cudaMemcpy(got.data(), src, (size_t) nb, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::verify_slot: ") + cudaGetErrorString(e);
        return false;
    }
    if (std::memcmp(got.data(), host_blob, (size_t) nb) != 0) {
        size_t first = 0;
        while (first < (size_t) nb && got[first] == host_blob[first]) ++first;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "ExpertCache::verify_slot: slot %d differs from the arena at byte %llu (of %lld)", (int) slot,
                      (unsigned long long) first, (long long) nb);
        err = buf;
        return false;
    }
    return true;
}

}   // namespace lamina::core
