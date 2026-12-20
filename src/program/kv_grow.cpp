// src/program/kv_grow.cpp - the elastic K/V's sizing at the start, its growth into the expert cache's slots and its
// trim back (kv_grow.hpp).
#include "kv_grow.hpp"

#include "lamina/core/device_memory.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace lamina::program {

bool KvGrow::init(const Home& home, int64_t bound, int64_t pins, int64_t max_context, int vram_reserve_mib,
                  bool fit_auto) {
    home_ = home;
    max_context_ = max_context;
    lamina::core::ExpertCache& xcache = *home.cache;
    if (const char* v = std::getenv("LAMINA_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) step = std::atoll(v);
    // tests: the cache keeps this many slots (at or above the bound: the K/V grows into new VRAM only)
    if (const char* v = std::getenv("LAMINA_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0)
        floor = std::min<int64_t>(std::atoll(v), bound);
    floor = std::max<int64_t>(floor, pins);   // the pinned slots stay with their experts
    on = lamina::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr && home.d_res != nullptr &&
         !home.res->empty() && home.src != nullptr && bound >= floor;
    if (on) {
        // The whole context's K/V must fit: in the cache's slots between its floor (the pinned ones, if any) and the
        // loan's, then in new VRAM once the cache is at its floor, as far as the VRAM free past --vram-reserve-mib
        // goes (`--expert-cache auto` leaves the reserve alone; a smaller cache leaves more).  A context past that
        // would stop the engine at its first request that long: "ERR the K/V cannot grow to this prompt" (917,504
        // cells on a 3090: 13.40 GiB needed, ~12.2 GiB of slots).  Without a --max-context the context is the longest
        // that fits, in whole K/V steps (a smaller card's).
        const uint64_t G = lamina::core::vmm_granularity();
        const int64_t c0 = (int64_t) ((xcache.slot_offset(floor) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(bound) / G);
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        const int64_t spare = std::max<int64_t>((int64_t) free_b - ((int64_t) vram_reserve_mib << 20), 0);
        const int64_t room = std::max<int64_t>(c1 - c0, 0) + spare / (int64_t) G;
        auto need = [](int64_t cells) { return lamina::core::qsa_kv_elastic_need(cells + 64); };
        if (need(max_context) > room) {
            int64_t fit = 0;   // the longest context, in whole K/V steps, whose K/V fits
            for (int64_t l = 1, h = max_context / step; l <= h;) {
                const int64_t mid = l + (h - l) / 2;
                if (need(mid * step) <= room) {
                    fit = mid * step;
                    l = mid + 1;
                } else h = mid - 1;
            }
            const double gib = (double) G / kGiB;
            if (fit_auto && fit >= step) {
                std::fprintf(stderr,
                             "lamina serve: the context is %lld cells, what the main GPU holds: the trained %lld need "
                             "%.2f GiB of K/V and it has %.2f (its cache's slots, the VRAM free past "
                             "--vram-reserve-mib); --max-context sets one\n",
                             (long long) fit, (long long) max_context, (double) need(max_context) * gib,
                             (double) room * gib);
                max_context_ = max_context = fit;
            } else {
                char pins_text[64] = "";
                if (pins > 0)
                    std::snprintf(pins_text, sizeof pins_text, ", or the main GPU's vram-only %.2f GiB lower",
                                  (double) (need(max_context) - room) * gib + 0.05);
                std::fprintf(stderr,
                             "lamina serve: the elastic K/V needs %.2f GiB for the whole context and the main GPU has "
                             "%.2f for it (its cache's slots%s, the VRAM free past --vram-reserve-mib): --max-context "
                             "%lld at most here%s\n",
                             (double) need(max_context) * gib, (double) room * gib,
                             pins > 0 ? " past the pinned ones" : "", (long long) fit, pins_text);
                return false;
            }
        }
    }
    if (on) {
        top = lo = bound;
        cells = lamina::core::qsa_kv_elastic_cells();
        std::fprintf(
            stderr,
            "lamina serve: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert cache "
            "(%lld slots) gives the K/V room below slot %lld as the context grows\n",
            (long long) cells, (long long) max_context, (double) lamina::core::qsa_kv_elastic_mapped_bytes() / kGiB,
            (double) lamina::core::qsa_kv_elastic_full_bytes() / kGiB, (long long) xcache.slots(), (long long) bound);
    } else if (lamina::core::qsa_kv_elastic()) {
        // nothing can grow it later: the whole context now, in new VRAM; without a --max-context the longest the VRAM
        // free past the reserve holds, in whole steps
        if (fit_auto) {
            const uint64_t G = lamina::core::vmm_granularity();
            size_t free_b = 0, total_b = 0;
            lamina::core::device_mem_info(&free_b, &total_b);
            const int64_t room =
                std::max<int64_t>((int64_t) free_b - ((int64_t) vram_reserve_mib << 20), 0) / (int64_t) G;
            auto need = [](int64_t c) { return lamina::core::qsa_kv_elastic_need(c + 64); };
            if (need(max_context) > room) {
                int64_t fit = 0;
                for (int64_t c = step; c < max_context && need(c) <= room; c += step) fit = c;
                if (fit == 0) {
                    std::fprintf(stderr,
                                 "lamina serve: elastic K/V: the cache cannot give slots up beside the prompt path's "
                                 "loan and %.2f GiB is free past --vram-reserve-mib, short of %lld cells' K/V; a "
                                 "smaller expert cache leaves the context VRAM\n",
                                 (double) room * (double) G / kGiB, (long long) step);
                    return false;
                }
                std::fprintf(stderr,
                             "lamina serve: the context is %lld cells, what the VRAM free past --vram-reserve-mib "
                             "holds (the cache cannot give slots up here); --max-context sets one\n",
                             (long long) fit);
                max_context_ = max_context = fit;
            }
        }
        if (!lamina::core::qsa_kv_elastic_grow(max_context + 64, [] { return (lamina::core::VmmChunk) 0; })) {
            std::fprintf(stderr, "lamina serve: elastic K/V: the cache cannot give slots up here and the whole K/V "
                                 "does not fit; start without --kv-grow\n");
            return false;
        }
        std::fprintf(stderr,
                     "lamina serve: elastic K/V: the cache cannot give slots up here; the whole K/V is mapped (%lld "
                     "cells)\n",
                     (long long) lamina::core::qsa_kv_elastic_cells());
    }
    return true;
}

int64_t KvGrow::freeable() const {
    lamina::core::ExpertCache& xcache = *home_.cache;   // (vmm_range has no const form)
    const lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c0 = (int64_t) ((xcache.slot_offset(lo) + G - 1) / G);
    const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
    int64_t k = 0;
    for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
    return k;
}

int64_t KvGrow::unmapped() const {
    lamina::core::ExpertCache& xcache = *home_.cache;   // (vmm_range has no const form)
    const lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
    int64_t k = 0;
    for (int64_t c = (int64_t) (xcache.slot_offset(lo) / G); c < c1; ++c) k += r.mapped(c) ? 0 : 1;
    return k;
}

std::vector<float> KvGrow::heats() const {
    const std::vector<std::pair<int32_t, int32_t>>& profile = *home_.profile;
    const std::vector<float>& usage = *home_.usage;
    const size_t n = home_.res->size();
    std::vector<float> h(n, -(float) profile.size());   // not in the profile: after every one that is
    for (size_t k = 0; k < profile.size(); ++k)
        h[(size_t) profile[k].first * (size_t) home_.n_expert + (size_t) profile[k].second] = -(float) k;
    for (size_t i = 0; i < n && !usage.empty(); ++i) h[i] += usage[i] * 1048576.0f;
    return h;
}

bool KvGrow::give_slots(int64_t want, int64_t& gave, int64_t& moved) {
    // the start's parts, as its code names them
    lamina::core::ExpertCache& xcache = *home_.cache;
    std::vector<int32_t>& host_res = *home_.res;
    const int64_t n_expert = home_.n_expert;
    lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    std::vector<int32_t> owner;   // slot -> residency index
    // The slots given up are the ones just below the prompt path's loan, and the loan is most of the cache: they hold
    // experts of middling heat.  So an expert there that is hotter than the coldest one in the loan region moves into
    // that one's slot (a device copy), and the coldest is given up instead - the cache then holds what a smaller cache
    // would.
    std::vector<float> heat;                       // heats(), once a slot is given up
    std::vector<std::pair<float, int32_t>> cold;   // the loan region's residents, hottest first
    const auto& lay = *home_.lay;
    gave = moved = 0;
    while ((int64_t) spare_.size() + freeable() < want && lo > floor) {
        if (owner.empty()) {
            owner.assign((size_t) xcache.slots(), -1);
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= 0 && host_res[i] < xcache.slots()) owner[(size_t) host_res[i]] = (int32_t) i;
            heat = heats();
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= top) cold.emplace_back(heat[i], (int32_t) i);
            std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        --lo;
        ++gave;
        if (const int32_t oi = owner[(size_t) lo]; oi >= 0) {
            const int64_t layer = oi / n_expert;
            int32_t vi = -1;
            if (!cold.empty() && cold.back().first < heat[(size_t) oi]) {
                vi = cold.back().second;
                const int32_t vs = host_res[(size_t) vi];
                if (xcache.slot_offset(vs + 1) - xcache.slot_offset(vs) <
                        (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(layer)) ||
                    cudaMemcpy(xcache.device_slot(vs), xcache.device_slot((int32_t) lo), (size_t) lay.blob_bytes(layer),
                               cudaMemcpyDeviceToDevice) != cudaSuccess)
                    vi = -1;
                else {
                    cold.pop_back();
                    host_res[(size_t) oi] = vs;
                    host_res[(size_t) vi] = lamina::core::kNotResident;
                    ++moved;
                }
            }
            if (vi < 0) host_res[(size_t) oi] = lamina::core::kNotResident;
        }
    }
    // a device-to-device cudaMemcpy does not wait for the copy: the moves still read the slots given up, and a chunk
    // unmapped under a copy faults it
    if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "lamina serve: moving experts out of the cache's slots given up failed: %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    home_.tier->drop_free_slots(lo, top);   // no adaptive move may target a slot given up
    {
        const int64_t c0 = (int64_t) ((xcache.slot_offset(lo) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
        spare_.unmap_from(r, c0, c1);
    }
    return gave == 0 || res_put(home_.d_res, host_res) == cudaSuccess;
}

bool KvGrow::take_slots(int64_t n, const std::function<lamina::core::VmmChunk()>& take, int64_t& back,
                        int64_t& mapped) {
    // the start's parts, as its code names them
    lamina::core::ExpertCache& xcache = *home_.cache;
    std::vector<int32_t>& host_res = *home_.res;
    lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
    const int64_t had = r.mapped_count();
    {   // one run from the lowest unmapped chunk, as long as `n` chunks (one access call)
        const int64_t c0 = (int64_t) (xcache.slot_offset(lo) / G);
        int64_t cend = c0, need = n;
        while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
        if (!r.map_range(c0, cend, take))
            std::fprintf(stderr, "lamina serve: the expert cache could not take its VRAM back\n");
    }
    mapped = r.mapped_count() - had;
    const int64_t lo0 = lo;
    while (lo < top) {   // a slot whose chunks are all mapped again holds an expert again
        const int64_t a = (int64_t) (xcache.slot_offset(lo) / G);
        const int64_t b = (int64_t) ((xcache.slot_offset(lo + 1) + G - 1) / G);
        bool all = true;
        for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
        if (!all) break;
        ++lo;
    }
    back = lo - lo0;
    // the refills on one stream (fill_slots: the pinned blobs' as one submission) and one sync: the hottest experts
    // the GPU does not hold (heats(): those given up with the slots first, as the routing counted them)
    const auto& lay = *home_.lay;
    std::vector<std::pair<size_t, int32_t>> filled;   // (residency index, slot), resident once landed
    std::vector<lamina::core::ExpertCache::SlotFill> fills;
    std::vector<int32_t> out;   // the experts the GPU does not hold, hottest first
    if (back > 0) {
        const std::vector<float> heat = heats();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] < 0) out.push_back((int32_t) i);
        std::stable_sort(out.begin(), out.end(),
                         [&](int32_t a, int32_t b) { return heat[(size_t) a] > heat[(size_t) b]; });
    }
    // each slot the hottest expert left that fits it: one too large for a slot waits for the next ones
    std::vector<char> done(out.size(), 0);   // placed, or no blob to copy
    size_t first = 0;                        // out's first expert not done
    for (int64_t s = lo0; s < lo; ++s) {
        const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
        while (first < out.size() && done[first]) ++first;
        for (size_t k = first; k < out.size(); ++k) {
            if (done[k]) continue;
            const size_t i = (size_t) out[k];
            const int32_t l = (int32_t) (i / (size_t) home_.n_expert), e = (int32_t) (i % (size_t) home_.n_expert);
            if ((uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l)) > room) continue;
            done[k] = 1;
            const uint8_t* b = home_.src->blob(l, e);
            if (b == nullptr) continue;
            fills.push_back({(int32_t) s, b, (int64_t) lay.blob_bytes(l), home_.src->pinned(l, e)});
            filled.emplace_back(i, (int32_t) s);
            break;
        }
    }
    std::string err;
    if (!xcache.fill_slots(fills, nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = cudaGetErrorString(cudaGetLastError());
        std::fprintf(stderr, "lamina serve: refilling the expert cache failed: %s\n", err.c_str());
        return false;
    }
    for (const auto& [i, s] : filled) host_res[i] = s;
    return res_put(home_.d_res, host_res) == cudaSuccess;
}

bool KvGrow::ensure(int64_t want) {
    if (!on || want <= cells) return true;
    const int64_t target = std::min<int64_t>(max_context_ + 64, (want + step - 1) / step * step);
    const int64_t need = lamina::core::qsa_kv_elastic_need(target);
    if (need == 0) {
        cells = lamina::core::qsa_kv_elastic_cells();
        return true;
    }
    home_.quiesce();
    int64_t gave = 0, moved = 0;
    if (!give_slots(need, gave, moved)) return false;
    int64_t fresh = 0;
    const bool ok = lamina::core::qsa_kv_elastic_grow(target, [&]() -> lamina::core::VmmChunk {
        if (spare_.empty()) {
            ++fresh;
            return 0;
        }   // the cache is at its floor: new memory
        return spare_.take();
    });
    cells = lamina::core::qsa_kv_elastic_cells();
    const lamina::core::ExpertCache& xcache = *home_.cache;
    std::fprintf(stderr,
                 "lamina serve: K/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, %lld "
                 "hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                 (long long) cells, (double) lamina::core::qsa_kv_elastic_mapped_bytes() / kGiB, (long long) gave,
                 (long long) moved, (long long) (lo + (xcache.slots() - top)), (long long) xcache.slots(),
                 fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
    if (!ok)
        std::fprintf(stderr, "lamina serve: the K/V could not grow to %lld cells (%s)\n", (long long) target,
                     cudaGetErrorString(cudaGetLastError()));
    return ok;
}

bool KvGrow::trim(int64_t want) {
    if (!on) return true;
    const int64_t target = std::max<int64_t>(step, (want + step - 1) / step * step);
    if (cells < target + 2 * step || lo >= top) return true;
    home_.quiesce();
    lamina::core::qsa_kv_elastic_shrink(target, [&](lamina::core::VmmChunk h) { spare_.give(h); });
    cells = lamina::core::qsa_kv_elastic_cells();
    int64_t back = 0, mapped = 0;
    if (!take_slots(spare_.size(), [&] { return spare_.take(); }, back, mapped)) return false;
    spare_.release_all();   // new ones, if any
    std::fprintf(stderr,
                 "lamina serve: K/V trimmed to %lld cells; %lld slots back to the expert cache, refilled with the "
                 "hottest experts\n",
                 (long long) cells, (long long) back);
    return true;
}

bool KvGrow::give_vram(uint64_t bytes, uint64_t& freed, int64_t& slots, int64_t& moved) {
    freed = 0;
    slots = moved = 0;
    if (!on || (spare_.empty() && lo <= floor && freeable() == 0)) return true;   // nothing left to give
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t want = (int64_t) ((bytes + G - 1) / G);
    home_.quiesce();
    if (!give_slots(want, slots, moved)) return false;
    int64_t n = 0;
    for (; n < want && !spare_.empty(); ++n) lamina::core::vmm_chunk_free(spare_.take());
    lent_ += n;
    freed = (uint64_t) n * G;
    return true;
}

bool KvGrow::take_vram(uint64_t bytes, uint64_t& got, int64_t& slots) {
    got = 0;
    slots = 0;
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t n = std::min<int64_t>(lent_, (int64_t) (bytes / G));
    if (!on || n == 0) return true;
    home_.quiesce();
    int64_t mapped = 0;
    if (!take_slots(n, [] { return (lamina::core::VmmChunk) 0; }, slots, mapped)) return false;
    // (none mapped and no chunk left unmapped below the loan: the K/V trimmed into them meanwhile, nothing is owed)
    lent_ = mapped == 0 && unmapped() == 0 ? 0 : std::max<int64_t>(lent_ - mapped, 0);
    got = (uint64_t) mapped * G;
    return true;
}

const char* KvGrow::fit(int64_t n, int64_t live) {
    if (!on) return nullptr;
    if (n + 256 > cells) {
        short_ = 0;
        if (!ensure(n + 256)) return "the K/V cannot grow to this prompt: no VRAM is left";
    } else if (cells >= std::max<int64_t>(step, (n + 256 + step - 1) / step * step) + 2 * step) {
        // never below the live sequence: the prompt cache may stash all of its cells next
        if (++short_ >= 2 && !trim(std::max<int64_t>(n, live) + 256))
            return "the K/V could not give its VRAM back to the expert cache";
    } else {
        short_ = 0;
    }
    return nullptr;
}

}   // namespace lamina::program
