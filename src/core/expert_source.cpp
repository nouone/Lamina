// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "lamina/core/expert_source.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/tier_gpu.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/platform/workers.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace lamina::core {

// ================================ THE ADAPTER ================================

namespace {
// who computes a routed entry of a window's layer: the CPU, the main GPU (its VRAM tier's, or read over PCIe), or GPU
// tier t (kByTier + t)
constexpr int32_t kByCpu = -1, kByVram = 0, kByPcie = 1, kByTier = 2;
// the routed entries (tokens x k) of a window's layer the dispatch's tables hold, and the PCIe groups it publishes
// (the staging slots bind first: Verifier's 16)
constexpr int kMaxWindowEntries = 128, kMaxPcieGroups = 64;
constexpr bool window_entries_fit() {
    for (const ModelGeometry& c : kCompiledShapes)
        if (lamina::kernels::cpu::MAXT * c.n_expert_used > kMaxWindowEntries) return false;
    return true;
}
static_assert(window_entries_fit(), "a compiled shape's window routes more entries than the dispatch holds");
static_assert(kMaxWindowEntries == 128, "the dispatch's refusal names it");
}   // namespace

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out) {
    using namespace lamina::kernels::cpu;
    if (d.failed) return;
    const int64_t n = n_tok * k;   // the routed entries
    const char* refusal = n_tok < 1 || n_tok > MAXT ? "a verify window has more tokens than the multi-token expert "
                                                      "kernel takes"
                          : n > kMaxWindowEntries   ? "a verify window routes more than 128 entries"
                          : d.plan == nullptr       ? "the expert dispatch has no plan"
                                                    : nullptr;
    for (int64_t i = 0; refusal == nullptr && i < n; ++i)   // (every step below takes the ids in range)
        if (ids[i] < 0 || ids[i] >= d.n_expert) {
            refusal = "a routed expert id is out of range";
            d.fail_expert = ids[i];
        }
    if (refusal != nullptr) {
        d.failed = true;
        d.fail = refusal;
        d.fail_layer = d.layer;
        return;
    }
    GpuPlanSink& plan = *d.plan;
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) MAXT);
    const ExpertLayout& lay = d.src->layout();
    if (d.nact_multi.size() < (size_t) MAXT * kNativeActBytes) d.nact_multi.resize((size_t) MAXT * kNativeActBytes);
    if (d.last_of.size() != (size_t) d.n_expert) d.last_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (MAXT * k));
    static const bool ptrace = std::getenv("LAMINA_POOL_TRACE") != nullptr;
    auto pt = [&](const char* what, long long a = -1) {
        if (ptrace) {
            std::fprintf(stderr, "pool trace: layer %lld %s %lld\n", (long long) d.layer, what, a);
            std::fflush(stderr);
        }
    };
    const auto c0 = std::chrono::steady_clock::now();
    pt("begin");
    if (!d.usage.empty())
        for (int64_t i = 0; i < n; ++i) d.usage[(size_t) d.layer * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    if (!d.routed.empty())
        for (int64_t i = 0; i < n; ++i) ++d.routed[(size_t) d.layer * (size_t) d.n_expert + (size_t) ids[i]];
    // ---- who computes each routed entry.  Distinct experts in routing order: the ones the main GPU's
    // VRAM tier holds are its own (the window decides them itself, from the same residency), a GPU tier's when the
    // tiers take this layer, the last pcie_num / kPcieShareOne of the rest the PCIe share (published FIRST, so the GPU
    // reads them while the CPU works), the others the CPU's.
    const int32_t* res = d.host_res != nullptr ? d.host_res + (size_t) d.layer * (size_t) d.n_expert : nullptr;
    auto in_vram = [&](int32_t e) { return res != nullptr && res[e] >= 0; };
    int32_t kind[kMaxWindowEntries];   // per distinct expert: kByCpu, kByVram, kByPcie, kByTier + t
    // tier t's share: group g = the expert in its slot g2_slot[t][g], entries g2_ent[t][g2_start[t][g] ..)
    const int NT = d.n_tiers;
    int n2g[kMaxGpuTiers] = {}, n2e[kMaxGpuTiers] = {};
    int32_t g2_slot[kMaxGpuTiers][kMaxWindowEntries], g2_start[kMaxGpuTiers][kMaxWindowEntries + 1],
        g2_ent[kMaxGpuTiers][kMaxWindowEntries];
    // the first tier that holds `e` or has prefetched it, and its slot there (a prefetch slot's code:
    // TierGpu::prefetch_code); -1: none
    auto tier_of = [&](int32_t e, int32_t& slot) -> int {
        const size_t at = (size_t) d.layer * (size_t) d.n_expert + (size_t) e;
        for (int t = 0; t < NT; ++t) {
            if (d.tiers[t].asleep && d.src->in_ram(d.layer, e)) {   // a sleeping tier's experts are the others'
                if (d.tiers[t].res[at] >= 0) ++d.tiers[t].slept;
                continue;
            }
            if (d.tiers[t].res[at] >= 0) {
                slot = d.tiers[t].res[at];
                return t;
            }
            if (const int32_t code = d.tiers[t].gpu->prefetched_slot(d.layer, e); code != -1) {
                slot = code;
                return t;
            }
        }
        return -1;
    };
    // the distinct experts in routing order, each one's entries chained: distinct[q] its first entry, next_of[i] the
    // entry after i of the same expert (-1 after its last)
    int64_t distinct[kMaxWindowEntries];
    int16_t next_of[kMaxWindowEntries];
    int nd = 0;
    for (int64_t i = 0; i < n; ++i) {
        next_of[i] = -1;
        int16_t& last = d.last_of[(size_t) ids[i]];   // its entry so far
        if (last < 0) distinct[nd++] = i;
        else next_of[last] = (int16_t) i;
        last = (int16_t) i;
    }
    for (int q = 0; q < nd; ++q) d.last_of[(size_t) ids[distinct[q]]] = -1;   // (all -1 again for the next layer)
    // The tiers take this layer's shares only when the layer's misses are big enough that the CPU would need longer
    // for all of them than their round trip (~100 us: ~4 MB of experts at the pool's ~45 GB/s); otherwise they would
    // only add their latency.  Their rows reach the main GPU through the sink.
    GpuPlanSink* const S2 = NT > 0 && plan.tier_flag[0] != nullptr ? &plan : nullptr;
    bool tier_used = false;
    int8_t tier_q[kMaxWindowEntries];    // per distinct expert: its tier, or -1
    int32_t slot_q[kMaxWindowEntries];   // and its slot there
    for (int q = 0; q < nd; ++q) tier_q[q] = -1;
    if (S2 != nullptr) {
        uint64_t miss_bytes = 0, tier_bytes = 0;
        bool only_there = false;   // an expert only in a tier's VRAM (--second-gpu-pin-gib): no other device has it
        for (int q = 0; q < nd; ++q) {
            const int32_t e = ids[distinct[q]];
            if (in_vram(e)) continue;
            miss_bytes += lay.blob_bytes(d.layer);
            tier_q[q] = (int8_t) tier_of(e, slot_q[q]);
            if (tier_q[q] >= 0) {
                tier_bytes += lay.blob_bytes(d.layer);
                only_there = only_there || !d.src->in_ram(d.layer, e);
            }
        }
        tier_used = tier_bytes > 0 && (only_there || miss_bytes >= d.tier_min_bytes);
        if (tier_bytes > 0 && !tier_used) ++d.tier_skipped;
    }
    auto on_tier_now = [&](int q) { return tier_used && tier_q[q] >= 0; };
    GpuPlanSink* P = plan.pcie && n <= plan.cap ? &plan : nullptr;
    int nmiss = 0;
    for (int q = 0; q < nd; ++q)
        if (!in_vram(ids[distinct[q]]) && !on_tier_now(q)) ++nmiss;
    const bool pcie_ok = P != nullptr && d.pcie_num > 0 && d.src->layer_mapped(d.layer);
    const int m = pcie_ok ? (nmiss * d.pcie_num) >> kPcieShareBits : 0;
    int miss_rank = 0, fetches = 0;
    const uint8_t* dma_src[kMaxPcieGroups];
    int64_t pcie_i0[kMaxPcieGroups];
    for (int q = 0; q < nd; ++q) {
        const int64_t i0 = distinct[q];
        const int32_t e = ids[i0];
        int32_t kd = kByCpu;
        if (in_vram(e)) {
            kd = kByVram;
        } else if (on_tier_now(q)) {
            const int t = tier_q[q];
            kd = kByTier + t;
            g2_slot[t][n2g[t]] = slot_q[q];
            g2_start[t][n2g[t]++] = n2e[t];
            for (int64_t i = i0; i >= 0; i = next_of[i]) g2_ent[t][n2e[t]++] = (int32_t) i;
        } else {
            if (pcie_ok && miss_rank >= nmiss - m && fetches < P->staging_cap && fetches < kMaxPcieGroups) {
                const uint8_t* src = d.src->blob(d.layer, e);
                if (src != nullptr && d.src->pinned(d.layer, e)) {
                    kd = kByPcie;
                    dma_src[fetches] = src;
                    pcie_i0[fetches] = i0;
                    ++fetches;
                }
            }
            ++miss_rank;
        }
        kind[q] = kd;
    }
    for (int t = 0; t < NT; ++t) g2_start[t][n2g[t]] = n2e[t];
    if (S2 != nullptr) {   // the main GPU takes each tier's rows once its flag rises: at once without a share
        int32_t* L = S2->gpu2_list;
        int at = 0;
        for (int t = 0; t < NT; ++t) {
            for (int i = 0; i < n2e[t]; ++i) L[kTierListHeader + at + i] = g2_ent[t][i];
            at += n2e[t];
            L[1 + t] = at;
        }
        L[0] = at;
        std::atomic_thread_fence(std::memory_order_seq_cst);   // every tier's list before any flag
        platform::device_store_fence();
        for (int t = 0; t < NT; ++t)
            if (n2g[t] == 0) {
                *(volatile uint32_t*) S2->tier_flag[t] = S2->ring;
                S2->tier_ring[t] = S2->ring;
            }
    }
    if (P != nullptr) {   // the PCIe groups: staging slot q, their entries in routing order
        const uint64_t bb = lay.blob_bytes(d.layer);
        int entries = 0;
        for (int q = 0; q < fetches; ++q) {
            const int64_t i0 = pcie_i0[q];
            P->ptr2[q] = P->pcie_mode != PcieMode::Dma ? (unsigned long long) d.src->device_alias(d.layer, ids[i0])
                                                       : P->staging + (unsigned long long) q * (unsigned long long) bb;
            P->start2[q] = entries;
            for (int64_t i = i0; i >= 0; i = next_of[i]) {
                P->dst[entries] = (int32_t) i;
                P->tok[entries] = (int32_t) (i / k);
                ++entries;
            }
            ++d.pcie_experts;
        }
        P->start2[fetches] = entries;
        P->counts[0] = 0;
        P->counts[1] = entries;
        P->counts[2] = fetches;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        pt("publish", fetches);
        if (P->publish) P->publish(P->ctx);
        pt("fetch", fetches);
        if (P->fetch)
            P->fetch(P->ctx, dma_src, P->pcie_mode != PcieMode::Dma ? 0 : fetches, (size_t) bb);   // the copy engine,
                                                                                                   // beside the CPU's
                                                                                                   // work
    }
    const auto c1 = std::chrono::steady_clock::now();
    // the gate/up activations: the window's router wrote them as Q8_K rows when the layer takes those
    const uint8_t* xk = plan.xk;
    auto nact = [&](int64_t t) -> const void* {
        return xk != nullptr ? xk + (size_t) t * (size_t) plan.xk_stride
                             : d.nact_multi.data() + (size_t) t * kNativeActBytes;
    };
    const int64_t W = lay.fmt[(size_t) d.layer].n_embd;            // a row's width: the experts' input and output
    if (q2_native_kernels(lay.fmt[(size_t) d.layer].gu_type, W))   // a Q2_0 pack: the Q2_0 kernels' activations
        for (int64_t t = 0; t < n_tok; ++t) act_quant_any(x_f + (size_t) t * W, (int) W, d.act_multi[(size_t) t]);
    else if (xk == nullptr)
        for (int64_t t = 0; t < n_tok; ++t)
            native_quant_act(lay.fmt[(size_t) d.layer], x_f + (size_t) t * W,
                             d.nact_multi.data() + (size_t) t * kNativeActBytes);
    const auto c2 = std::chrono::steady_clock::now();
    // a job an expert the CPU computes, in routing order, its entries the tokens routed to it
    int njobs = 0;
    for (int q = 0; q < nd; ++q) {
        const int64_t i0 = distinct[q];
        const int32_t kd = kind[q];
        if (kd != kByCpu) {   // a GPU computes these entries (a VRAM hit, a PCIe read, a GPU tier): it writes their
                              // rows
            for (int64_t i = i0; i >= 0; i = next_of[i]) {
                if (kd == kByVram) ++d.cache_hits;
                if (kd == kByPcie) ++d.pcie_entries;
                if (kd >= kByTier) {
                    ++d.tier_entries;
                    ++d.tiers[kd - kByTier].entries;
                }
            }
            continue;
        }
        const uint8_t* b = d.src->blob(d.layer, ids[i0]);
        if (b == nullptr) {
            d.failed = true;
            d.fail = "the expert source could not produce a blob";
            d.fail_layer = d.layer;
            d.fail_expert = ids[i0];
            return;
        }
        ExpertJobMulti& jb = d.jobs_multi[(size_t) njobs++];
        jb.blob = b;
        jb.nt = 0;
        for (int64_t i = i0; i >= 0; i = next_of[i]) {
            const int64_t t = i / k;
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = nact(t);
            jb.out[jb.nt] = out + (size_t) i * W;
            ++jb.nt;
            ++d.multi_entries;
        }
    }
    const auto c3 = std::chrono::steady_clock::now();
    // the tiers' shares go out once the CPU's workers have started on theirs: a launch takes the host tens of
    // microseconds.  They take the q8_1 rows the window's router wrote, and write their rows into `out` themselves.
    struct Submit2 {
        ExpertDispatch* d;
        int n_tok;
        const int* n_groups;
        const int32_t (*slots)[kMaxWindowEntries];
        const int32_t (*starts)[kMaxWindowEntries + 1];
        const int32_t (*entries)[kMaxWindowEntries];
        float* out;
        bool ok;
    } s2{&d, (int) n_tok, n2g, g2_slot, g2_start, g2_ent, out, true};
    void (*submit2)(void*) = [](void* p) {
        Submit2& s = *(Submit2*) p;
        GpuPlanSink& S = *s.d->plan;
        // the layer's gate/up activations as the tiers' kernels take them: Q8_K rows under --expert-math exact on a
        // K-quant layer, else q8_1
        const auto& nf = s.d->src->layout().fmt[(size_t) s.d->layer];
        const bool xk = nf.gpu_gu_act() == GgmlType::Q8_K;
        const uint8_t* xa = xk ? S.xk : S.x1;
        const int64_t xs = xk ? S.xk_stride : (int64_t) (nf.n_embd / 32) * kQ8_1Bytes;
        for (int t = 0; t < s.d->n_tiers && s.ok; ++t) {   // (the last tier first measured within 1.4% either way)
            if (s.n_groups[t] <= 0) continue;
            const TierShare share{s.slots[t], s.starts[t], s.entries[t], s.n_groups[t]};
            s.ok = xa != nullptr && s.d->tiers[t].gpu->submit(s.d->layer, xa, xs, s.n_tok, share,
                                                              S.tier_out[t] != nullptr ? S.tier_out[t] : s.out,
                                                              S.tier_flag[t], S.ring, s.d->tier_err);
            if (s.ok) S.tier_ring[t] = S.ring;
        }
    };
    bool shares = false;
    for (int t = 0; t < NT; ++t) {
        shares = shares || n2g[t] > 0;
        d.tiers[t].groups += n2g[t];
    }
    if (!shares) submit2 = nullptr;
    pt("run", njobs);
    d.pool->run_native(lay.fmt[(size_t) d.layer], d.jobs_multi.data(), njobs, submit2, &s2);
    if (!s2.ok) {
        d.failed = true;
        d.fail = d.tier_err.c_str();
        d.fail_layer = d.layer;
        return;
    }
    const auto c4 = std::chrono::steady_clock::now();
    pt("ran");
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    d.multi_misses += njobs;
}

void expert_prefetch_multi(ExpertDispatch& d, int64_t layer, const int32_t* ids, const float* w, int64_t n_tok,
                           int64_t k) {
    if (d.failed) return;
    const uint64_t bb = d.src->layout().blob_bytes(layer);
    int room = 0;   // the prefetch slots the tiers' budgets take
    for (int t = 0; t < d.n_tiers; ++t)
        if (!d.tiers[t].asleep)
            room += (int) std::min((uint64_t) d.tiers[t].gpu->prefetch_slots(), d.tiers[t].prefetch_bytes / bb);
    if (room <= 0) return;
    // the predicted experts no GPU holds, ranked by their summed routing weight over the window's tokens
    int32_t cand[kMaxWindowEntries];
    float score[kMaxWindowEntries];
    int nc = 0;
    for (int64_t i = 0; i < n_tok * k && i < kMaxWindowEntries; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= d.n_expert) continue;
        const size_t at = (size_t) layer * (size_t) d.n_expert + (size_t) e;
        bool held = d.host_res[at] >= 0 || !d.src->pinned(layer, e);
        for (int t = 0; t < d.n_tiers && !held; ++t) held = !d.tiers[t].asleep && d.tiers[t].res[at] >= 0;
        if (held) continue;
        int c = 0;
        while (c < nc && cand[c] != e) ++c;
        if (c == nc) {
            cand[nc] = e;
            score[nc++] = 0.0f;
        }
        score[c] += w[i];
    }
    // the likeliest first, the first tier's slots filled first
    int m[kMaxGpuTiers] = {}, total = 0;
    for (int t = 0; t < d.n_tiers; ++t) {
        if (d.tiers[t].asleep) continue;   // (and its experts are candidates for the tiers awake)
        m[t] = (int) std::min((uint64_t) std::min(nc - total, d.tiers[t].gpu->prefetch_slots()),
                              d.tiers[t].prefetch_bytes / bb);
        total += m[t];
    }
    const uint8_t* src[kMaxWindowEntries];
    for (int q = 0; q < total; ++q) {
        int best = q;
        for (int c = q + 1; c < nc; ++c)
            if (score[c] > score[best]) best = c;
        std::swap(cand[q], cand[best]);
        std::swap(score[q], score[best]);
        src[q] = d.src->blob(layer, cand[q]);
    }
    for (int t = 0, at = 0; t < d.n_tiers; at += m[t++]) {
        if (m[t] > 0 && !d.tiers[t].gpu->prefetch(layer, cand + at, src + at, m[t], bb, d.tier_err)) {
            d.failed = true;
            d.fail = d.tier_err.c_str();
            d.fail_layer = layer;
            return;
        }
    }
}

// =================================== THE RESIDENT ARENA ====================================

namespace {
using lamina::kernels::cpu::expert_slice;
using lamina::kernels::cpu::ExpertSlice;

/// The arena's pieces past the OS file cache: its slices from files in large extents read 1-2% faster in 8 MiB pieces
/// than in kUncachedPiece's 32 (UD-Q4_K_XL's experts at 4.4-4.5 GiB/s)
constexpr uint64_t kArenaUncachedPiece = (uint64_t) 8 << 20;

// The arena straight from the model's GGUF shards.  Each layer's gate, up and down tensors hold the
// 512 experts one after another; they are read in chunks and each expert's slice lands at its place in the blob
// [gate rows | up rows | down rows] (expert_layout.hpp).
struct GgufSpan {
    size_t shard = 0;
    uint64_t offset = 0;   ///< in the shard's file
};

/// Where each layer's gate, up and down tensors are (3 per layer), found by name in whichever shard holds them
/// and checked against the pack's formats, so a pack and a model that do not belong together are refused.
bool locate_experts_gguf(const std::vector<std::string>& shards, const lamina::kernels::cpu::ExpertLayout& lay,
                         std::vector<GgufSpan>& out, std::string& err) {
    static const char* roles[3] = {"gate", "up", "down"};
    out.assign((size_t) (3 * lay.n_layers), GgufSpan{});
    try {
        const lamina::GgufModel model(shards);
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            for (int r = 0; r < 3; ++r) {
                const std::string name = "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight";
                size_t s = 0;
                const lamina::TensorInfo* t = model.find(name, &s);
                if (t == nullptr || (int) t->type != (r < 2 ? fm.gu_type : fm.d_type) ||
                    lamina::tensor_payload_bytes(*t) != expert_slice(fm, r).bytes * (uint64_t) lay.n_expert) {
                    err =
                        "ArenaExpertSource: " + name + " is missing from the model or differs from the pack's experts";
                    return false;
                }
                out[(size_t) (3 * l + r)] = GgufSpan{s, model.shard(s).data_start() + t->offset};
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("ArenaExpertSource: ") + e.what();
        return false;
    }
}

/// What the expert arena's load read, and how fast; `error` where it failed (read_slices' words).
struct LoadStats {
    double seconds = 0.0;
    uint64_t bytes = 0;
    std::string error;
    double gib_per_second() const { return seconds > 0 ? (double) bytes / (1024.0 * 1024 * 1024) / seconds : 0.0; }
};

/// What the arena's load reads: each layer's gate, up and down matrices (`spans` in `shards`) into the layer's place
/// (`layer_base`), `idx` (empty, or per (layer, expert)) an expert's place among its layer's blobs, -1 for one left out
/// (only in VRAM, `skipped` bytes in all), on `threads` threads, past the OS file cache with `uncached`
struct ExpertReads {
    const std::vector<std::string>& shards;
    const std::vector<GgufSpan>& spans;
    const std::vector<uint8_t*>& layer_base;
    const lamina::kernels::cpu::ExpertLayout& lay;
    const std::vector<int32_t>& idx;
    uint64_t skipped;
    int threads;
    bool uncached;
};

// `in`'s reads.  `ready` (or null): asked before each piece of a layer, until its place exists (false: stop, the load
// fails).  `done` (or null): a layer whose every piece is in place.  Each layer's three matrices are runs of the
// experts the arena holds at consecutive places (an expert's slice of a matrix is contiguous in the file and their
// order the file's), read in pieces of a few MiB (platform/slice_read.hpp: on Windows fread through the file cache -
// upstream #230: MSVC's std::ifstream::read splits a request into 4095-byte freads - or unbuffered reads past it; on
// Linux preadv straight into the places).
LoadStats load_experts_gguf(const ExpertReads& in, const std::function<void(int64_t)>& done,
                            const std::function<bool(int64_t)>& ready) {
    const lamina::kernels::cpu::ExpertLayout& lay = in.lay;
    LoadStats st;
    std::vector<lamina::platform::SliceRun> runs;
    std::vector<char> any((size_t) lay.n_layers, 0);   // a layer with a run: one with an expert in RAM
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        const uint64_t blob = lay.bytes[(size_t) l];
        const int32_t* ix = in.idx.empty() ? nullptr : in.idx.data() + (size_t) l * (size_t) lay.n_expert;
        for (int r = 0; r < 3; ++r) {
            const GgufSpan& sp = in.spans[(size_t) (3 * l + r)];
            const ExpertSlice sl = expert_slice(fm, r);
            for (int64_t e0 = 0; e0 < lay.n_expert;) {
                if (ix != nullptr && ix[e0] < 0) {   // only in VRAM
                    ++e0;
                    continue;
                }
                int64_t e1 = e0 + 1;   // the run: the next experts at the next places
                while (e1 < lay.n_expert && (ix == nullptr || ix[e1] == ix[e1 - 1] + 1)) ++e1;
                lamina::platform::SliceRun s;
                s.path = in.shards[sp.shard];
                s.offset = sp.offset + (uint64_t) e0 * sl.bytes;
                s.bytes = sl.bytes;
                s.dst_off = (uint64_t) (ix != nullptr ? ix[e0] : e0) * blob + sl.at;
                s.stride = blob;
                s.count = e1 - e0;
                s.group = (int) l;
                runs.push_back(s);
                any[(size_t) l] = 1;
                e0 = e1;
            }
        }
    }
    std::string err;
    double seconds = 0.0;
    // the reader's pieces through the OS file cache: IQ3_S's experts at 9.4-9.6 GiB/s on this PC, 9.3-9.5 at 4 MiB, 8.5
    // at 8, 7.5 at 32; at 1 MiB 9.5-9.6, but UD-Q4_K_XL's slices of up to 1.3 MB would be read in two parts
    const uint64_t piece = in.uncached ? kArenaUncachedPiece : lamina::platform::kCachedPiece;
    const bool ok = lamina::platform::read_slices(
        runs, std::max(1, in.threads), in.uncached, piece,
        [&](int g) -> uint8_t* { return ready && !ready(g) ? nullptr : in.layer_base[(size_t) g]; }, err, &seconds,
        done ? std::function<void(int)>([&](int g) { done(g); }) : std::function<void(int)>());
    if (!ok) {
        st.error = err;
        return st;
    }
    // a layer whose experts are all only in VRAM has no piece to read: done too (its place still holds a page)
    if (done)
        for (int64_t l = 0; l < lay.n_layers; ++l)
            if (!any[(size_t) l]) done(l);
    st.bytes = lay.total - in.skipped;
    st.seconds = seconds;
    return st;
}

// each layer's place: its experts in RAM, then room for a whole slot-sized copy (the largest blob) from its last
// expert; a page at least (a layer whose experts are all in VRAM still registers one)
std::vector<uint64_t> layer_rooms(const lamina::kernels::cpu::ExpertLayout& lay, const std::vector<int64_t>& kept) {
    constexpr uint64_t kMinRoom = 4096;
    std::vector<uint64_t> room;
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        const uint64_t bytes = lay.blob_bytes(l) * (uint64_t) kept[(size_t) l];
        room.push_back(std::max<uint64_t>(bytes + (lay.max_blob - lay.blob_bytes(l)), kMinRoom));
    }
    return room;
}
}   // namespace

ArenaExpertSource::~ArenaExpertSource() { close(); }

// open()'s state between its steps
struct ArenaExpertSource::OpenState {
    int64_t n_layers = 0, n_expert = 0;
    std::vector<int64_t> kept;     // each layer's experts in RAM
    std::vector<GgufSpan> spans;   // each layer's gate, up and down tensors in the model's files
    std::vector<uint64_t> room;    // each layer's place: its blobs, then room for a slot-sized copy from its last
    bool anon = false;             // one anonymous range, each layer page-locked once read (Linux)
    uint64_t pinned_total = 0;
    std::string tail_note;                     // the pageable layers' lock, for the note
    std::atomic<bool> reserve_failed{false};   // (the placer's, read by the reads)
    std::vector<char> reg_ok;                  // the anonymous range's layers page-locked
    LoadStats stats;
};

bool ArenaExpertSource::open(int64_t n_layers, int64_t n_expert, int threads, std::string& err) {
    close();
    if (gguf_.empty()) {
        err = "ArenaExpertSource: no model GGUF to read the experts from";
        return false;
    }
    // the layout (the pack's per-layer blobs), the run's
    if (lay_ == nullptr) {
        err = "ArenaExpertSource: no expert layout (set_layout)";
        return false;
    }
    if (lay_->n_layers != n_layers || lay_->n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    OpenState st;
    st.n_layers = n_layers;
    st.n_expert = n_expert;
    // the expert tensors found before the allocation, not after: a model that does not match the layout is refused
    // before 34 GB and a minute of loading are spent
    if (!index_kept(st, err) || !locate_experts_gguf(gguf_, *lay_, st.spans, err)) return false;
    st.room = layer_rooms(*lay_, st.kept);
    map_anonymous(st);
    load_layers(st, threads);
    if (!settle(st, err) || !verify_loaded(st, err)) return false;
    compose_note(st);
    if (!open_files(st, err)) return false;
    n_expert_ = n_expert;
    reads_ = 0;
    gib_per_s_ = st.stats.gib_per_second();
    return true;
}

// --vram-pin-gib: the experts only in VRAM are left out, each layer's others packed in expert order
bool ArenaExpertSource::index_kept(OpenState& st, std::string& err) {
    st.kept.assign((size_t) st.n_layers, st.n_expert);
    if (vram_only_.empty()) return true;
    if (vram_only_.size() != (size_t) (st.n_layers * st.n_expert)) {
        err = "ArenaExpertSource: the VRAM-only mask was built for a different geometry";
        return false;
    }
    idx_.assign(vram_only_.size(), -1);
    for (int64_t l = 0; l < st.n_layers; ++l) {
        int32_t at = 0;
        for (int64_t e = 0; e < st.n_expert; ++e) {
            const size_t i = (size_t) (l * st.n_expert + e);
            if (vram_only_[i] == 0) idx_[i] = at++;
            else vram_only_bytes_ += lay_->blob_bytes(l);
        }
        st.kept[(size_t) l] = at;
    }
    return true;
}

// Linux: the layers in one anonymous range, each on pages of its own (registered alone), page-locked once read;
// LAMINA_PIN_AFTER_COPY=0 keeps the cudaHostAlloc blocks (the A/B arm)
void ArenaExpertSource::map_anonymous(OpenState& st) {
#if !defined(_WIN32)
    static const bool pin_after = [] {
        const char* v = std::getenv("LAMINA_PIN_AFTER_COPY");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!pin_after) return;
    constexpr uint64_t kAlign = 2ull << 20;
    std::vector<uint64_t> at;
    uint64_t total = 0;
    for (int64_t l = 0; l < st.n_layers; ++l) {
        at.push_back(total);
        total += (st.room[(size_t) l] + kAlign - 1) / kAlign * kAlign;
    }
    void* m = mmap(nullptr, (size_t) total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return;
    // its layers are pinned as they load: kept out of the children the server starts later (fork() would copy every
    // pinned page into each of them: nvidia-smi once loaded took another 56 GiB on Flash-Next)
    if (!lamina::platform::keep_from_children(m, total))
        lamina::platform::notice("madvise(MADV_DONTFORK) refused for the experts' RAM: a program started after the "
                                 "load (nvidia-smi, an MCP server) takes a copy of it");
    anon_ = m;
    anon_bytes_ = total;
    st.anon = true;
    for (int64_t l = 0; l < st.n_layers; ++l) layer_base_.push_back((uint8_t*) m + at[(size_t) l]);
#else
    (void) st;
#endif
}

// a pinned block per layer, in order, each published to `gate` once made; at the first refusal the rest in one
// pageable range (place_tail)
void ArenaExpertSource::place_blocks(OpenState& st, lamina::platform::MadeGate& gate) {
    for (int64_t l = 0; l < st.n_layers; ++l) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, (size_t) st.room[(size_t) l], cudaHostAllocPortable | cudaHostAllocMapped) !=
            cudaSuccess) {
            (void) cudaGetLastError();
            place_tail(st, l);
            gate.made((size_t) st.n_layers);
            return;
        }
        blocks_.push_back((uint8_t*) p);
        layer_base_[(size_t) l] = (uint8_t*) p;
        void* d = nullptr;
        layer_dev_[(size_t) l] = cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess ? (const uint8_t*) d : nullptr;
        (void) cudaGetLastError();
        st.pinned_total += st.room[(size_t) l];
        gate.made((size_t) (l + 1));
    }
}

// the layers from `first` on in one pageable range, locked resident; st.reserve_failed where it cannot be had
void ArenaExpertSource::place_tail(OpenState& st, int64_t first) {
    tail_bytes_ = 0;
    for (int64_t l = first; l < st.n_layers; ++l) tail_bytes_ += st.room[(size_t) l];
    tail_ = lamina::platform::reserve_pageable(tail_bytes_);
    if (tail_ == nullptr) {
        st.reserve_failed = true;
        return;
    }
    const lamina::platform::LockResult lr = lamina::platform::lock_resident(tail_, tail_bytes_);
    lamina::platform::say_not_locked(lr, tail_bytes_, "the experts past those the driver pinned");
    st.tail_note = lr.note;
    tail_locked_ = lr.locked_bytes;
    uint8_t* at = (uint8_t*) tail_;
    for (int64_t l = first; l < st.n_layers; ++l) {
        layer_base_[(size_t) l] = at;
        at += st.room[(size_t) l];
    }
}

// The layers read from the model's files into their places.  Blocks: a layer read as soon as its block exists, the
// blocks made on a thread of their own (all of them first, 48 cudaHostAlloc blocks of 1-1.5 GiB, delayed the reads by
// 3.5 s on IQ3_S, 6 on UD-Q4_K_XL).  The anonymous range: each layer page-locked by the thread that read it, once in
// place (the registrations overlap the other layers' reads, and the pages are not left to the swap meanwhile).  An
// exception of a read or of the placer is the load's error once every thread has ended (the placer's first: the reads
// stopped for it).
void ArenaExpertSource::load_layers(OpenState& st, int threads) {
    lamina::platform::MadeGate placed_gate;
    lamina::platform::JoiningThread placer;
    if (!st.anon) {
        layer_base_.assign((size_t) st.n_layers, nullptr);
        layer_dev_.assign((size_t) st.n_layers, nullptr);
        int dev0 = 0;
        (void) cudaGetDevice(&dev0);
        placer.start([this, &st, &placed_gate, dev0] {
            try {
                (void) cudaSetDevice(dev0);
                place_blocks(st, placed_gate);
            } catch (...) {
                placed_gate.stop();   // the reads waiting for a block end (the load fails); join() throws it
                throw;
            }
        });
    }
    auto layer_ready = [&](int64_t l) { return placed_gate.wait((size_t) l) && !st.reserve_failed; };
    if (const char* v = std::getenv("LAMINA_LOAD_THREADS"); v != nullptr && std::atoi(v) > 0) threads = std::atoi(v);
    st.reg_ok.assign((size_t) st.n_layers, 0);
    int dev = 0;
    (void) cudaGetDevice(&dev);
    auto on_layer = [&](int64_t l) {
        if (!st.anon) return;
        (void) cudaSetDevice(dev);
        if (cudaHostRegister(layer_base_[(size_t) l], (size_t) st.room[(size_t) l],
                             cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess)
            st.reg_ok[(size_t) l] = 1;
        else (void) cudaGetLastError();
    };
    try {
        const ExpertReads reads{gguf_, st.spans, layer_base_, *lay_, idx_, vram_only_bytes_, threads, uncached_};
        st.stats = load_experts_gguf(reads, on_layer, st.anon ? nullptr : std::function<bool(int64_t)>(layer_ready));
    } catch (const std::exception& e) {
        st.stats.error = e.what();
    }
    try {
        placer.join();
    } catch (const std::exception& e) {
        st.stats.error = e.what();
    }
    if (!st.anon) pinned_layers_ = (int64_t) blocks_.size();
}

// the load's end: a reserve refused or a read failed closes the arena (the layers page-locked so far unregistered
// first: close() knows only the kept ones); the anonymous range keeps what it registered
bool ArenaExpertSource::settle(OpenState& st, std::string& err) {
    if (st.reserve_failed) {
        const uint64_t bytes = tail_bytes_;
        close();
        err = "ArenaExpertSource: the arena could not be reserved (" + std::to_string(bytes) + " B)";
        return false;
    }
    if (!st.stats.error.empty()) {
        for (int64_t l = 0; l < st.n_layers; ++l)
            if (st.reg_ok[(size_t) l]) (void) cudaHostUnregister(layer_base_[(size_t) l]);
        close();
        err = "ArenaExpertSource: " + st.stats.error;
        return false;
    }
    if (st.anon) settle_anonymous(st);
    return true;
}

// the anonymous range's registered layers up to the first refused one; from there on, locked resident instead
void ArenaExpertSource::settle_anonymous(OpenState& st) {
#if !defined(_WIN32)
    const int64_t n_layers = st.n_layers;
    int64_t l = 0;
    while (l < n_layers && st.reg_ok[(size_t) l]) ++l;
    for (int64_t m = l + 1; m < n_layers; ++m)
        if (st.reg_ok[(size_t) m]) (void) cudaHostUnregister(layer_base_[(size_t) m]);
    for (int64_t k = 0; k < l; ++k) {
        uint8_t* p = layer_base_[(size_t) k];
        registered_.push_back({p, st.room[(size_t) k]});
        void* d = nullptr;
        layer_dev_.push_back(cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess ? (const uint8_t*) d : nullptr);
        (void) cudaGetLastError();
        st.pinned_total += st.room[(size_t) k];
    }
    pinned_layers_ = l;
    for (int64_t m = l; m < n_layers; ++m) layer_dev_.push_back(nullptr);
    if (l < n_layers) {
        anon_lock_ = layer_base_[(size_t) l];
        anon_lock_bytes_ = (uint64_t) ((uint8_t*) anon_ + anon_bytes_ - anon_lock_);
        const lamina::platform::LockResult lr = lamina::platform::lock_resident(anon_lock_, anon_lock_bytes_);
        lamina::platform::say_not_locked(lr, anon_lock_bytes_, "the experts past those the driver pinned");
        st.tail_note = lr.note;
    }
#else
    (void) st;
#endif
}

bool ArenaExpertSource::load_verify() {
    static const bool on = [] {
        const char* v = std::getenv("LAMINA_LOAD_VERIFY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// LAMINA_LOAD_VERIFY=1: every blob read again through std::ifstream (not the load's own reads) and compared with the
// arena's bytes - a test, a minute or two
bool ArenaExpertSource::verify_loaded(const OpenState& st, std::string& err) {
    if (!load_verify()) return true;
    const lamina::kernels::cpu::ExpertLayout& lay = *lay_;
    std::vector<uint8_t> want_b;
    int64_t checked = 0;
    for (int64_t l = 0; l < st.n_layers; ++l) {
        const uint64_t b = lay.blob_bytes(l);
        for (int64_t e = 0; e < st.n_expert; ++e) {
            const int64_t at_e = idx_.empty() ? e : idx_[(size_t) (l * st.n_expert + e)];
            if (at_e < 0) continue;   // only in VRAM: the fill compares its slot with the file
            want_b.assign((size_t) b, 0);
            for (int r = 0; r < 3; ++r) {
                const GgufSpan& sp = st.spans[(size_t) (3 * l + r)];
                const ExpertSlice sl = expert_slice(lay.fmt[(size_t) l], r);
                std::ifstream f(gguf_[sp.shard], std::ios::binary);
                f.seekg((std::streamoff) (sp.offset + (uint64_t) e * sl.bytes));
                f.read((char*) want_b.data() + sl.at, (std::streamsize) sl.bytes);
            }
            if (std::memcmp(want_b.data(), layer_base_[(size_t) l] + (uint64_t) at_e * b, (size_t) b) != 0) {
                close();
                err = "ArenaExpertSource: LAMINA_LOAD_VERIFY: layer " + std::to_string(l) + " expert " +
                      std::to_string(e) + " differs from the file";
                return false;
            }
            ++checked;
        }
    }
    std::fprintf(stderr, "ArenaExpertSource: LAMINA_LOAD_VERIFY: %lld blobs equal to the file\n", (long long) checked);
    return true;
}

void ArenaExpertSource::compose_note(const OpenState& st) {
    note_ = std::to_string(pinned_layers_) + " of " + std::to_string(st.n_layers) + " layers pinned (" +
            std::to_string(st.pinned_total >> 30) +
            (st.anon ? " GiB, page-locked as each layer loaded)" : " GiB, a cudaHostAlloc block each)");
    if (tail_ != nullptr || anon_lock_ != nullptr) note_ += "; the others pageable: " + st.tail_note;
    if (uncached_) note_ += "; read past the file cache";
    if (vram_only_bytes_ > 0) {
        char buf[160];
        int64_t n = 0;
        for (const uint8_t v : vram_only_) n += v != 0;
        std::snprintf(buf, sizeof buf, "; %lld experts (%.2f GiB) only in VRAM, left out", (long long) n,
                      (double) vram_only_bytes_ / kGiB);
        note_ += buf;
    }
}

// the experts' places in the model's files: read_file_blob's (an expert only in VRAM, and any other one
// LAMINA_LOAD_VERIFY compares after a move), its files read past the cache as the load is
bool ArenaExpertSource::open_files(const OpenState& st, std::string& err) {
    for (const GgufSpan& sp : st.spans) spans_.emplace_back(sp.shard, sp.offset);
    for (const auto& path_s : gguf_)
        if (!files_.emplace_back().open(path_s, uncached_, err)) {
            close();
            err = "ArenaExpertSource: " + err;
            return false;
        }
    return true;
}

void ArenaExpertSource::close() {
    for (uint8_t* p : blocks_) cudaFreeHost(p);
    blocks_.clear();
#if !defined(_WIN32)
    for (const auto& r : registered_) (void) cudaHostUnregister(r.first);
    registered_.clear();
    if (anon_lock_ != nullptr) {
        lamina::platform::unlock_resident(anon_lock_, anon_lock_bytes_);
        anon_lock_ = nullptr;
        anon_lock_bytes_ = 0;
    }
    if (anon_ != nullptr) {
        munmap(anon_, (size_t) anon_bytes_);
        anon_ = nullptr;
        anon_bytes_ = 0;
    }
#endif
    pinned_layers_ = 0;
    if (tail_ != nullptr) {
        lamina::platform::unlock_resident(tail_, tail_locked_);
        lamina::platform::release_pageable(tail_, tail_bytes_);
        tail_ = nullptr;
    }
    tail_bytes_ = 0;
    tail_locked_ = 0;
    layer_base_.clear();
    layer_dev_.clear();
    n_expert_ = 0;
    idx_.clear();
    blk_.clear();
    place_off_.clear();
    place_slow_.clear();
    place_occ_.clear();
    pending_.clear();
    pending_at_ = 0;
    vram_only_bytes_ = 0;
    spans_.clear();
    files_.clear();
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    return layer >= 0 && layer < pinned_layers_ && expert >= 0 && expert < n_expert_ && in_ram(layer, expert);
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert) || layer_dev_[(size_t) layer] == nullptr) return nullptr;
    const size_t i = (size_t) (layer * n_expert_ + expert);
    const int64_t at = idx_.empty() ? expert : idx_[i];
    // (place() moves blobs between mapped blocks only)
    return layer_dev_[blk_.empty() ? (size_t) layer : (size_t) blk_[i]] + (uint64_t) at * lay_->blob_bytes(layer);
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= (int64_t) layer_base_.size() || expert < 0 || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) (layer * n_expert_ + expert);
    const int64_t at = idx_.empty() ? expert : idx_[i];
    if (at < 0) return nullptr;   // only in VRAM
    reads_.fetch_add(1, std::memory_order_relaxed);
    // Pointer arithmetic into resident memory: no fault, no copy, no mapping.
    return layer_base_[blk_.empty() ? (size_t) layer : (size_t) blk_[i]] + (uint64_t) at * lay_->blob_bytes(layer);
}

bool ArenaExpertSource::read_file_blob(int64_t layer, int64_t expert, uint8_t* dst, std::string& err) const {
    const auto& lay = *lay_;
    if (layer < 0 || layer >= lay.n_layers || expert < 0 || expert >= lay.n_expert ||
        spans_.size() != (size_t) (3 * lay.n_layers)) {
        err = "ArenaExpertSource: no model to read an expert from";
        return false;
    }
    const uint64_t b = lay.blob_bytes(layer);
    std::memset(dst, 0, (size_t) b);   // as the arena's blobs: any bytes between the roles are zero
    for (int r = 0; r < 3; ++r) {
        const auto& [shard, offset] = spans_[(size_t) (3 * layer + r)];
        const ExpertSlice sl = expert_slice(lay.fmt[(size_t) layer], r);
        const uint64_t from = offset + (uint64_t) expert * sl.bytes;
        if (shard >= files_.size()) {
            err = "ArenaExpertSource: the model's files are not open";
            return false;
        }
        if (!files_[shard].read(from, dst + sl.at, sl.bytes, err)) {
            err = "ArenaExpertSource: reading an expert: " + err;
            return false;
        }
    }
    return true;
}

}   // namespace lamina::core
