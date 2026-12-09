// src/hy4/hy4_slots.cpp - the Hy4-flash engine's expert slots (hy4_engine.hpp): the routed experts' placement over
// the GPUs' slots (and the arena's), the moves the routing asks for and their copies (CopyQueue), a tier's queue
// and launch, the usage profile they start from and save.
#include "hy4_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/peer_link.hpp"

#include <cstdlib>

namespace lamina::hy4 {

bool CopyQueue::copy(uint8_t* dst, const uint8_t* src, size_t n) {
    for (size_t o = 0; o < n; o += piece)
        if (!soft(cudaMemcpyAsync(dst + o, src + o, std::min(piece, n - o), cudaMemcpyHostToDevice, st))) return false;
    return true;
}

void CopyQueue::push(SlotMove* m) {
    {
        std::lock_guard<std::mutex> lk(mu);
        q.push_back(m);
    }
    cv.notify_one();
}

void CopyQueue::run() {
    (void) cudaSetDevice(dev);
    if (bounce)
        for (int i = 0; i < kStage; ++i)
            if (!soft(cudaHostAlloc((void**) &stage[i], stage_bytes, cudaHostAllocPortable)) ||
                !soft(cudaEventCreateWithFlags(&staged[i], cudaEventDisableTiming)))
                bounce = false;
    for (;;) {
        SlotMove* m = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || !q.empty(); });
            if (quit) return;
            m = q.front();
            q.pop_front();
        }
        const uint8_t* src = m->src;
        if (!m->pinned && bounce && m->bytes <= stage_bytes) {
            const int b = stage_at;
            stage_at = (stage_at + 1) % kStage;
            (void) cudaEventSynchronize(staged[b]);   // its last copy gone
            std::memcpy(stage[b], m->src, m->bytes);
            src = stage[b];
            if (!copy(m->dst, src, m->bytes) || !soft(cudaEventRecord(staged[b], st)) ||
                !soft(cudaEventRecord(m->ev, st)))
                m->ok.store(false);
            m->issued.store(true, std::memory_order_release);
            continue;
        }
        if (!copy(m->dst, src, m->bytes) || !soft(cudaEventRecord(m->ev, st))) m->ok.store(false);
        m->issued.store(true, std::memory_order_release);
    }
}

void Engine::place_slots(double main_gib, const std::vector<int>& tier_devs) {
    const auto& g = m->g;
    CK(cudaGetDevice(&main_dev));
    size_t row = 0;
    for (const Layer& l : m->layers)
        if (!l.dense) row += l.stride;
    auto slots_for = [&](double gib, size_t reserve) {
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        const size_t budget = gib >= 0 ? (size_t) (gib * (double) (1ull << 30)) : (fr > reserve ? fr - reserve : 0);
        return (int) std::min<size_t>((size_t) g.n_expert, row ? budget / row : 0);
    };
    gpus.clear();
    Gpu g0;
    g0.dev = main_dev;
    g0.st = st;
    g0.ev = ev;
    kReserve = (size_t) lamina::core::gpu_default_reserve(main_dev);
    // a main GPU that shares the system's memory keeps no copies of the experts: its slots are the arena (below)
    const bool uma = lamina::core::gpu_shares_memory(main_dev);
    g0.S = uma ? 0 : slots_for(main_gib, kReserve);
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, main_dev));
    g0.name = pr.name;
    gpus.push_back(std::move(g0));
    // the tiers' pairs with the main GPU (core::PeerLinks): a tier whose kernels reach its memory stores its rows into
    // the layer's `parts` there, and the merge takes none of them from host memory (LAMINA_P2P_TIER_ROWS=0, an A/B:
    // through h_out)
    if (!tier_devs.empty()) {
        std::vector<std::pair<int, int>> crossings;
        for (const int d : tier_devs) {
            crossings.emplace_back(d, main_dev);
            crossings.emplace_back(main_dev, d);
        }
        lamina::core::PeerLinks::get().setup(crossings, "the GPU tiers' rows");
    }
    static const bool tier_rows = [] {
        const char* v = std::getenv("LAMINA_P2P_TIER_ROWS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    for (const int d : tier_devs) {
        lamina::core::OnDevice ds(d);
        Gpu t;
        t.dev = d;
        CK(cudaGetDeviceProperties(&pr, d));
        t.name = pr.name;
        t.st = stream_new();
        t.ev = event_new();
        const size_t n_ent = (size_t) kMaxT * (size_t) g.top_k;
        t.ids_d = dalloc<int32_t>(n_ent);
        t.rin_d = dalloc<float>((size_t) kMaxT * (size_t) g.n_latent);
        t.rinq_d = dalloc<uint8_t>((size_t) kMaxT * (size_t) g.n_latent / 32 * kQ8_1Bytes);
        t.grp_ptr = dalloc<unsigned long long>(n_ent + 1);
        t.grp_start = dalloc<int32_t>(n_ent + 2);
        t.n_groups = dalloc<int32_t>(1);
        t.ent_dst = dalloc<int32_t>(n_ent);
        t.ent_tok = dalloc<int32_t>(n_ent);
        t.escr = dalloc<uint8_t>(K::native_expert_scratch_bytes((int64_t) n_ent, g.n_ff_exp));
        t.rows_d = dalloc<float>(n_ent * (size_t) g.n_latent);
        t.out_d = dalloc<float*>(1);
        t.flag_d = dalloc<uint32_t*>(1);
        t.counter_d = dalloc<unsigned>(1);
        t.peer_rows = tier_rows && lamina::core::PeerLinks::get().reaches(d, main_dev);
        float* out = t.peer_rows ? parts : h_out_d;
        uint32_t* none = nullptr;
        CK(cudaMemcpy(t.out_d, &out, sizeof out, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(t.flag_d, &none, sizeof none, cudaMemcpyHostToDevice));
        CK(cudaMemset(t.counter_d, 0, sizeof(unsigned)));
        t.S = slots_for(-1, (size_t) 1280 << 20);
        gpus.push_back(std::move(t));
    }
    for (Gpu& gp : gpus) {   // the slots' copies: a stream and an issuing thread a GPU
        lamina::core::OnDevice ds(gp.dev, gp.dev != main_dev);
        gp.cst = stream_new();
        size_t blob = 0;
        for (const Layer& l : m->layers)
            if (!l.dense) blob = std::max(blob, l.fmt.bytes);
        gp.mover = std::make_unique<CopyQueue>(gp.dev, gp.cst, blob);
    }
    if (lend_bytes > 0 && elastic && !gpus.empty()) {   // the slots the prompt path's buffers make when lent
        size_t row_bytes = 0;
        for (const Layer& l : m->layers)
            if (!l.dense) row_bytes += l.stride;
        lend_slots = row_bytes ? (int) (lend_bytes / row_bytes) : 0;
    }
    load_profile();
    const auto fill0 = Clock::now();
    for (Layer& l : m->layers) {
        if (l.dense) continue;
        l.moving.assign((size_t) g.n_expert, 0);
        l.gl = K::native_expert_layout(l.fmt.gu_type, l.fmt.d_type, g.n_latent, g.n_ff_exp);
        l.gl.swiglu_limit = l.fmt.swiglu_limit;
        if (l.use.empty()) l.use.assign((size_t) g.n_expert, 0.f);
        l.total.assign((size_t) g.n_expert, 0.f);
        const bool ok = K::native_expert_supported(l.fmt.gu_type, l.fmt.d_type, g.n_latent, g.n_ff_exp);
        l.held.assign(gpus.size(), SlotSet{});
        for (size_t gi = 0; gi < gpus.size(); ++gi) {
            lamina::core::OnDevice ds(gpus[gi].dev, gi > 0);
            SlotSet& s = l.held[gi];
            s.slot_of.assign((size_t) g.n_expert, -1);
            s.slot_of_d = dalloc<int32_t>((size_t) g.n_expert);
            if (!ok || gpus[gi].S <= 0) continue;
            s.n = gpus[gi].S;
            if (gi == 0 && elastic) {   // a range the K/V can take the last slots' chunks from
                l.slot_vm = std::make_shared<lamina::core::VmmRange>();
                const uint64_t G = lamina::core::vmm_granularity();
                const int64_t mapped = (int64_t) (((uint64_t) s.n * l.stride + kWeightPad + G - 1) / G);
                if (!l.slot_vm->reserve((uint64_t) (s.n + lend_slots) * l.stride + kWeightPad) ||
                    !l.slot_vm->map_range(0, mapped, [] { return (lamina::core::VmmChunk) 0; })) {
                    std::fprintf(stderr, "lamina: the main GPU's expert slots could not be mapped\n");
                    throw Fatal{1};
                }
                s.slots = l.slot_vm->base();
            } else {
                s.slots = dalloc<uint8_t>((size_t) s.n * l.stride);
            }
            s.slot_expert.assign((size_t) s.n, -1);
        }
        const std::vector<int32_t> order = ranking(l);
        size_t at = 0;
        for (size_t gi = 0; gi < gpus.size(); ++gi)
            for (int k = 0; k < l.held[gi].n && at < order.size(); ++k) put_slot(l, (int) gi, k, order[at++]);
        for (size_t gi = 0; gi < gpus.size(); ++gi) upload_table(l, (int) gi);
    }
    {   // each GPU's fill as one stretch: its copy rate from the arena
        size_t blob = 0;
        for (const Layer& l : m->layers)
            if (!l.dense) blob += l.fmt.bytes;
        for (Gpu& gp : gpus) {
            lamina::core::OnDevice ds(gp.dev, gp.dev != main_dev);
            CK(cudaStreamSynchronize(gp.st));
            const double sec = ms_since(fill0) / 1000.0;
            if (gp.S > 0 && sec > 0.05) gp.h2d_gbps = std::max(1.0, (double) gp.S * (double) blob / sec / 1e9);
            CK(cudaDeviceSynchronize());
        }
    }
    if (uma) {
        // Where a layer's experts lie in one mapped block in their order (the arena pinned whole, as nothing caps it
        // outside Windows), the main GPU's slot set is that block, expert e in slot e: every expert held where it
        // lies, none copied, none left to the CPU. A layer that does not (its hottest experts pageable past a pin
        // budget) computes them on the CPU. No moves: the set is the arena, not slots to fill.
        int whole = 0, layers = 0;
        for (Layer& l : m->layers) {
            if (l.dense || l.blob.empty() || l.held.empty()) continue;
            ++layers;
            bool one = true;
            for (size_t e = 0; e < l.blob.size() && one; ++e)
                one = l.blob_pinned[e] != 0 && l.blob[e] == l.blob[0] + e * l.stride;
            void* d = nullptr;
            if (!one || cudaHostGetDevicePointer(&d, l.blob[0], 0) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            SlotSet& s = l.held[0];
            s.slots = (uint8_t*) d;
            s.n = (int) g.n_expert;
            s.slot_expert.resize((size_t) s.n);
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) s.slot_of[(size_t) e] = s.slot_expert[(size_t) e] = e;
            upload_table(l, 0);
            ++whole;
        }
        adapt = false;
        std::fprintf(
            stderr,
            "lamina: GPU %d shares the system's memory: %d of %d layers' experts read where they lie in RAM%s, "
            "none copied\n",
            main_dev, whole, layers,
            whole < layers ? " (the others' on the CPU: their arena not one pinned block)" : "");
    }
    tier_used.assign(gpus.size(), 0);
    s_max = gpus.empty() ? 0 : std::max(gpus[0].S, 0);
    for (size_t gi = 0; gi < gpus.size(); ++gi)
        std::fprintf(
            stderr, "lamina: GPU %d, %s: %d of %lld routed experts a layer (%.2f GiB)%s\n", gpus[gi].dev,
            gpus[gi].name.c_str(), std::max(gpus[gi].S, 0), (long long) g.n_expert,
            (double) std::max(gpus[gi].S, 0) * (double) row / (double) (1ull << 30),
            gi == 0 ? (profile_loaded ? ", ranked by " + profile_from : std::string(", in order (no profile)")).c_str()
                    : "");
}

void Engine::place_arena(bool dry) {
    const auto t0 = Clock::now();
    std::vector<const uint8_t*> places;
    std::vector<std::pair<int, int32_t>> owner;   // (layer, expert)
    size_t bytes = SIZE_MAX, widest = 0;          // the places timed over the smallest
                                                  // blob; a swap's buffer the widest
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& l = m->layers[li];
        if (l.dense || l.blob.empty()) continue;
        bytes = std::min(bytes, l.fmt.bytes);
        widest = std::max(widest, l.fmt.bytes);
        for (size_t e = 0; e < l.blob.size(); ++e)
            if (l.blob_pinned[e]) {
                places.push_back(l.blob[e]);
                owner.emplace_back((int) li, (int32_t) e);
            }
    }
    if (places.empty()) {
        std::fprintf(stderr, "lamina: --arena-place: no pinned places\n");
        return;
    }
    const lamina::core::PlaceRates rates = lamina::core::time_places(
        places.size(), [&](size_t q) { return places[q]; }, [&](size_t) { return (uint64_t) bytes; });
    const std::vector<float>& gbs = rates.gbs;
    const float cut = rates.cut;
    auto on_gpu = [&](const Layer& l, int32_t e) {
        for (const SlotSet& s : l.held)
            if (s.n > 0 && s.slot_of[(size_t) e] >= 0) return true;
        return false;
    };
    size_t slow = 0, cpu = 0, cpu_slow = 0;
    double sum_gbs = 0;
    for (size_t pq = 0; pq < places.size(); ++pq) {
        const Layer& l = m->layers[(size_t) owner[pq].first];
        const bool s = gbs[pq] < cut, c = !on_gpu(l, owner[pq].second);
        slow += s;
        cpu += c;
        cpu_slow += s && c;
        sum_gbs += gbs[pq];
    }
    // the swaps: within a layer, its pinned places' experts by key (the CPU's, the most used first; then the
    // GPUs'), the first as many as there are fast places into them
    size_t swaps = 0;
    if (!dry) {
        std::vector<uint8_t> tmp(widest);
        std::map<int, std::vector<int32_t>> rank_of;   // each layer's experts' places in its ranking
        for (size_t pq = 0; pq < places.size(); ++pq) {
            std::vector<int32_t>& r = rank_of[owner[pq].first];
            if (!r.empty()) continue;
            const Layer& l = m->layers[(size_t) owner[pq].first];
            r.assign(l.use.size(), 0);
            const std::vector<int32_t> order = ranking(l);
            for (size_t k = 0; k < order.size(); ++k) r[(size_t) order[k]] = (int32_t) k;
        }
        // a place's key: its expert's, the CPU's the most used first, then the GPUs'
        auto key = [&](size_t pq) {
            const Layer& l = m->layers[(size_t) owner[pq].first];
            const int32_t e = owner[pq].second, r = rank_of[owner[pq].first][(size_t) e];
            return on_gpu(l, e) ? (int64_t) 1 << 40 | r : (int64_t) r;
        };
        const std::vector<std::pair<size_t, size_t>> plan = lamina::core::plan_place_swaps(
            places.size(), [&](size_t pq) { return owner[pq].first; }, key, [&](size_t pq) { return gbs[pq] < cut; });
        for (const auto& [a, b] : plan) {   // (within a layer)
            Layer& l = m->layers[(size_t) owner[a].first];
            const int32_t ea = owner[a].second, eb = owner[b].second;
            lamina::core::swap_blobs(l.blob[(size_t) ea], l.blob[(size_t) eb], l.fmt.bytes, tmp.data());
            std::swap(l.blob[(size_t) ea], l.blob[(size_t) eb]);
            std::swap(owner[a].second, owner[b].second);
            ++swaps;
        }
    }
    std::fprintf(stderr,
                 "lamina: --arena-place: %zu pinned places timed in %.1f s (mean %.1f GB/s, slow under %.1f): "
                 "%zu slow (%.1f GiB), %zu of the CPU's %zu experts in them; %zu swapped%s\n",
                 places.size(), ms_since(t0) / 1000.0, sum_gbs / (double) places.size(), cut, slow,
                 (double) slow * (double) bytes / (double) (1ull << 30), cpu_slow, cpu, swaps, dry ? " (dry)" : "");
}

void Engine::put_slot(Layer& l, int gi, int k, int32_t e) {
    SlotSet& s = l.held[(size_t) gi];
    for (size_t oi = 0; oi < l.held.size(); ++oi) {
        SlotSet& so = l.held[oi];
        if (so.slot_of.empty() || so.slot_of[(size_t) e] < 0) continue;
        so.slot_expert[(size_t) so.slot_of[(size_t) e]] = -1;
        so.slot_of[(size_t) e] = -1;
    }
    if (s.slot_expert[(size_t) k] >= 0) s.slot_of[(size_t) s.slot_expert[(size_t) k]] = -1;
    {
        lamina::core::OnDevice ds(gpus[(size_t) gi].dev, gi > 0);
        CK(cudaMemcpyAsync(s.slots + (size_t) k * l.stride, l.blob[(size_t) e], l.fmt.bytes, cudaMemcpyHostToDevice,
                           gpus[(size_t) gi].st));
    }
    s.slot_expert[(size_t) k] = e;
    s.slot_of[(size_t) e] = k;
}

int Engine::plan_moves(int max_copies, bool halve) {
    dump_route(4, halve ? max_copies : -max_copies, 0, nullptr);   // negative: the counts not halved
    std::vector<Planned> cand;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        Layer& l = m->layers[li];
        if (l.dense || l.held.empty()) continue;
        const std::vector<int32_t> order = ranking(l);
        int total = 0;
        for (const SlotSet& s : l.held) total += s.n;
        std::vector<char> top(order.size(), 0);
        for (int i = 0; i < total && i < (int) order.size(); ++i) top[(size_t) order[(size_t) i]] = 1;
        auto on_gpu = [&](int32_t e) {
            for (const SlotSet& s : l.held)
                if (s.n > 0 && s.slot_of[(size_t) e] >= 0) return true;
            return false;
        };
        std::vector<int32_t> in;   // the most used first
        for (int i = 0; i < total && i < (int) order.size(); ++i) {
            const int32_t e = order[(size_t) i];
            if (!on_gpu(e) && !l.moving[(size_t) e]) in.push_back(e);
        }
        if (in.empty()) continue;
        struct Slot {
            int gi, k;
            int32_t e;
        };
        std::vector<Slot> free, out;
        for (size_t gi = 0; gi < l.held.size(); ++gi) {
            const SlotSet& s = l.held[gi];
            for (int k = 0; k < s.n; ++k) {
                const int32_t e = s.slot_expert[(size_t) k];
                if (e == -1) free.push_back({(int) gi, k, -1});
                else if (e >= 0 && !top[(size_t) e] && !l.moving[(size_t) e]) out.push_back({(int) gi, k, e});
            }
        }
        std::stable_sort(out.begin(), out.end(),
                         [&](const Slot& a, const Slot& b) { return l.use[(size_t) a.e] < l.use[(size_t) b.e]; });
        size_t fi = 0, oi = 0;
        for (const int32_t e : in) {
            if (fi < free.size()) {
                const Slot& f = free[fi++];
                cand.push_back({l.use[(size_t) e], (int) li, f.gi, f.k, e, -1});
                continue;
            }
            if (oi >= out.size() || l.use[(size_t) e] <= 1.25f * l.use[(size_t) out[oi].e] + 0.5f) break;
            const Slot& r = out[oi++];
            cand.push_back({l.use[(size_t) e] - l.use[(size_t) r.e], (int) li, r.gi, r.k, e, r.e});
        }
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Planned& a, const Planned& b) { return a.gain > b.gain; });
    size_t waiting = 0;
    for (const Gpu& gp : gpus) waiting += gp.backlog.size() - gp.next;
    const size_t keep = std::max<size_t>((size_t) std::max(0, max_copies), waiting);
    if (cand.size() > keep) cand.resize(keep);
    for (Gpu& gp : gpus) {
        gp.backlog.clear();
        gp.next = 0;
    }
    for (const Planned& c : cand) gpus[(size_t) c.gi].backlog.push_back(c);
    if (halve)
        for (Layer& l : m->layers)
            for (float& u : l.use) u *= 0.5f;
    pump();
    return (int) cand.size();
}

int Engine::pump() {
    std::vector<std::vector<char>> dirty;
    int started = 0;
    for (size_t gi = 0; gi < gpus.size(); ++gi) {
        Gpu& gp = gpus[gi];
        if (gi == 0 && restore_next < restore.size()) {   // the residents a lend displaced, ahead of the plan
            size_t blob = 0;
            for (const Layer& l : m->layers)
                if (!l.dense) blob = std::max(blob, l.fmt.bytes);
            const size_t cap = std::max<size_t>(
                8, (size_t) (gp.h2d_gbps * 1e9 * kMoveWindowMs / 1000.0 / (double) std::max<size_t>(blob, 1)));
            while (gp.moves.size() < cap && restore_next < restore.size()) {
                const Planned c = restore[restore_next++];
                Layer& l = m->layers[(size_t) c.li];
                const SlotSet& s0 = l.held[0];
                if (c.k >= s0.n || s0.slot_expert[(size_t) c.k] != -1 || l.moving[(size_t) c.e]) continue;
                bool held = false;
                for (const SlotSet& so : l.held) held = held || (so.n > 0 && so.slot_of[(size_t) c.e] >= 0);
                if (held) continue;
                issue(c.li, 0, c.k, c.e);
                ++started;
            }
            if (restore_next >= restore.size()) {
                restore.clear();
                restore_next = 0;
            }
        }
        if (gp.next >= gp.backlog.size()) continue;
        size_t blob = 0;
        for (const Layer& l : m->layers)
            if (!l.dense) blob = std::max(blob, l.fmt.bytes);
        const size_t cap = std::max<size_t>(
            8, (size_t) (gp.h2d_gbps * 1e9 * kMoveWindowMs / 1000.0 / (double) std::max<size_t>(blob, 1)));
        while (gp.moves.size() < cap && gp.next < gp.backlog.size()) {
            const Planned c = gp.backlog[gp.next++];
            Layer& l = m->layers[(size_t) c.li];
            SlotSet& s = l.held[gi];
            if (c.k >= s.n || l.moving[(size_t) c.e]) continue;
            bool held = false;
            for (const SlotSet& so : l.held) held = held || (so.n > 0 && so.slot_of[(size_t) c.e] >= 0);
            if (held) continue;
            if (c.out >= 0) {
                if (s.slot_expert[(size_t) c.k] != c.out || l.moving[(size_t) c.out]) continue;
                s.slot_of[(size_t) c.out] = -1;
                s.slot_expert[(size_t) c.k] = -1;
                if (dirty.empty()) dirty.assign(m->layers.size(), std::vector<char>(gpus.size(), 0));
                dirty[(size_t) c.li][gi] = 1;
            } else if (s.slot_expert[(size_t) c.k] != -1) {
                continue;
            }
            issue(c.li, (int) gi, c.k, c.e);
            ++started;
        }
        if (gp.next >= gp.backlog.size()) {
            gp.backlog.clear();
            gp.next = 0;
        }
    }
    for (size_t li = 0; li < dirty.size(); ++li)
        for (size_t gi = 0; gi < gpus.size(); ++gi)
            if (dirty[li][gi]) upload_table(m->layers[li], (int) gi);
    return started;
}

void Engine::step_moves() {
    settle(false);
    pump();
}

bool Engine::moves_waiting() const {
    if (restore_next < restore.size()) return true;
    for (const Gpu& gp : gpus)
        if (gp.next < gp.backlog.size()) return true;
    return false;
}

void Engine::drain() {
    do {
        pump();
        settle(true);
    } while (moves_waiting());
}

void Engine::issue(int li, int gi, int k, int32_t e) {
    Layer& l = m->layers[(size_t) li];
    Gpu& gp = gpus[(size_t) gi];
    SlotSet& s = l.held[(size_t) gi];
    s.slot_expert[(size_t) k] = kPending;
    l.moving[(size_t) e] = 1;
    if (gp.free_ev.empty()) {
        lamina::core::OnDevice ds(gp.dev, gi > 0);
        cudaEvent_t made = nullptr;
        made = event_new();
        gp.free_ev.push_back(made);
    }
    gp.moves.emplace_back();
    SlotMove& mv = gp.moves.back();
    mv.li = li;
    mv.gi = gi;
    mv.k = k;
    mv.e = e;
    mv.dst = s.slots + (size_t) k * l.stride;
    mv.src = l.blob[(size_t) e];
    mv.bytes = l.fmt.bytes;
    mv.pinned = l.blob_pinned[(size_t) e] != 0;
    mv.ev = gp.free_ev.back();
    gp.free_ev.pop_back();
    gp.mover->push(&mv);
}

int Engine::settle(bool wait) {
    std::vector<std::vector<char>> dirty;
    int n = 0;
    for (size_t gi = 0; gi < gpus.size(); ++gi) {
        Gpu& gp = gpus[gi];
        while (!gp.moves.empty()) {   // in order: a copy that has not landed has none after it that has
            SlotMove& mv = gp.moves.front();
            if (!mv.issued.load(std::memory_order_acquire)) {
                if (!wait) break;
                while (!mv.issued.load(std::memory_order_acquire)) std::this_thread::yield();
            }
            if (mv.ok.load()) {
                lamina::core::OnDevice ds(gp.dev, gi > 0);
                if (wait) {
                    CK(cudaEventSynchronize(mv.ev));
                } else {
                    const cudaError_t qr = cudaEventQuery(mv.ev);
                    if (qr == cudaErrorNotReady) break;
                    CK(qr);
                }
            }
            Layer& l = m->layers[(size_t) mv.li];
            if (dirty.empty()) dirty.assign(m->layers.size(), std::vector<char>(gpus.size(), 0));
            SlotSet& s = l.held[gi];
            if (mv.ok.load() && mv.k < s.n && s.slot_expert[(size_t) mv.k] == kPending) {
                for (size_t oi = 0; oi < l.held.size(); ++oi) {   // out of another GPU's slot
                    SlotSet& so = l.held[oi];
                    if (oi == gi || so.slot_of.empty() || so.slot_of[(size_t) mv.e] < 0) continue;
                    so.slot_expert[(size_t) so.slot_of[(size_t) mv.e]] = -1;
                    so.slot_of[(size_t) mv.e] = -1;
                    dirty[(size_t) mv.li][oi] = 1;
                }
                s.slot_expert[(size_t) mv.k] = mv.e;
                s.slot_of[(size_t) mv.e] = mv.k;
                dirty[(size_t) mv.li][gi] = 1;
                ++n;
                ++moves_landed;
            } else if (mv.k < s.n && s.slot_expert[(size_t) mv.k] == kPending) {
                s.slot_expert[(size_t) mv.k] = -1;   // a copy that failed: the slot empty again
            }
            l.moving[(size_t) mv.e] = 0;
            gp.free_ev.push_back(mv.ev);
            gp.moves.pop_front();
        }
    }
    for (size_t li = 0; li < dirty.size(); ++li)
        for (size_t gi = 0; gi < gpus.size(); ++gi)
            if (dirty[li][gi]) upload_table(m->layers[li], (int) gi);
    return n;
}

std::string Engine::vram_free() {
    std::string out;
    for (const Gpu& gp : gpus) {
        lamina::core::OnDevice ds(gp.dev, gp.dev != main_dev);
        size_t fr = 0, tot = 0;
        if (lamina::core::device_mem_info(&fr, &tot) != cudaSuccess) continue;
        char b[48];
        std::snprintf(b, sizeof b, "%sGPU %d %zu", out.empty() ? "" : ", ", gp.dev, fr >> 20);
        out += b;
    }
    return out;
}

void Engine::tier_enqueue(Gpu& gp, int gi, Layer& l, int T, cudaEvent_t done) {
    const auto& g = m->g;
    const int E = (int) g.n_expert, Kk = (int) g.top_k, Ld = (int) g.n_latent;
    SlotSet& s = l.held[(size_t) gi];
    CK(cudaMemcpyAsync(gp.ids_d, h_ids, (size_t) T * Kk * 4, cudaMemcpyHostToDevice, gp.st));
    CK(cudaMemcpyAsync(gp.rin_d, h_rin, (size_t) T * Ld * 4, cudaMemcpyHostToDevice, gp.st));
    K::quantize_q8_1_rows(gp.rin_d, T, Ld, gp.rinq_d, gp.st);
    group_slots(gp.ids_d, T * Kk, Kk, E, s.slot_of_d, s.slots, l.stride, gp.grp_ptr, gp.grp_start, gp.n_groups,
                gp.ent_dst, gp.ent_tok, gp.st);
    K::native_expert_grouped(l.gl, gp.grp_ptr, gp.grp_start, gp.n_groups, gp.ent_dst, gp.ent_tok,
                             std::min<int64_t>((int64_t) T * Kk, E), (int64_t) T * Kk, gp.rinq_d,
                             (int64_t) (Ld / 32) * kQ8_1Bytes, gp.escr, gp.rows_d, gp.st);
    K::native_expert_rows_out(gp.rows_d, gp.n_groups, gp.grp_start, gp.ent_dst, Ld, (int64_t) T * Kk, gp.out_d,
                              gp.flag_d, nullptr, gp.counter_d, gp.st);
    if (use_graphs) CK(cudaEventRecordWithFlags(done ? done : gp.ev, gp.st, cudaEventRecordExternal));
    else CK(cudaEventRecord(done ? done : gp.ev, gp.st));
}

void Engine::tier_launch(int gi, Layer& l, int T) {
    Gpu& gp = gpus[(size_t) gi];
    lamina::core::OnDevice ds(gp.dev);
    if (!use_graphs) {
        tier_enqueue(gp, gi, l, T);
        return;
    }
    const int key = l.il * 16 + T;
    auto it = gp.graphs.find(key);
    if (it == gp.graphs.end())
        it = gp.graphs.emplace(key, graph_capture(gp.st, [&] { tier_enqueue(gp, gi, l, T); })).first;
    CK(cudaGraphLaunch(it->second, gp.st));
}

void Engine::load_profile() {
    const auto& g = m->g;
    auto read = [&](const std::string& path) {
        std::vector<std::vector<float>> shares;   // (the MoE layers': the trunk's dense ones come first)
        if (!read_hy4p(path, g.n_layers, g.n_dense, g.n_expert, shares)) {
            for (Layer& l : m->layers) l.start.clear();
            return false;
        }
        size_t i = 0;
        for (Layer& l : m->layers) {
            if (l.dense) continue;
            l.start = std::move(shares[i++]);
            double sum = 0;
            for (const float v : l.start) sum += v > 0 ? v : 0;
            for (float& v : l.start) v = sum > 0 && v > 0 ? (float) (v / sum) : 0.f;
        }
        return true;
    };
    if (read(save_path)) profile_from = save_path;
    else if (read(profile_path)) profile_from = profile_path;
    profile_loaded = !profile_from.empty();
    if (!profile_loaded) return;
    for (Layer& l : m->layers) {
        if (l.dense) continue;
        l.use.resize(l.start.size());
        for (size_t e = 0; e < l.start.size(); ++e) l.use[e] = 1000.f * l.start[e];
    }
}

void Engine::save_profile(bool force) {
    if (save_path.empty()) return;
    if (!force && (save_every_min <= 0 || ms_since(last_save) < save_every_min * 60000.0)) return;
    last_save = Clock::now();
    const std::string tmp = save_path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    const auto& g = m->g;
    const int32_t hdr[3] = {0x50345948, (int32_t) g.n_layers, (int32_t) g.n_expert};
    bool ok = std::fwrite(hdr, 4, 3, f) == 3;
    std::vector<float> share((size_t) g.n_expert);
    for (const Layer& l : m->layers) {
        if (l.dense) continue;
        double sum = 0;
        for (const float v : l.total) sum += v;
        const bool run = sum > 0, base = !l.start.empty();
        for (size_t e = 0; e < share.size(); ++e) {
            const double r = run ? l.total[e] / sum : 0.0, b = base ? l.start[e] : 0.0;
            share[e] = (float) (run && base ? 0.5 * (r + b) : run ? r : b);
        }
        ok = ok && std::fwrite(share.data(), 4, share.size(), f) == share.size();
    }
    ok = std::fclose(f) == 0 && ok;
    if (ok) {
        std::remove(save_path.c_str());
        std::rename(tmp.c_str(), save_path.c_str());
    }
}

}   // namespace lamina::hy4
