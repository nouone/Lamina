// src/inkling2/inkling2_experts.cpp - the Inkling 2 engine's experts in RAM (inkling2_engine.hpp): the slots on the
// card, the placement by heat and its moves, the CPU's entries, a chunk's uploads.
#include "inkling2_engine.hpp"
#include "lamina/core/device_memory.hpp"

namespace lamina::inkling2 {

uint64_t Engine::slot_bytes() const {
    uint64_t n = 0;
    for (size_t l = 0; l < on_card.size(); ++l) n += (uint64_t) slot_chunks(m->layers[l], on_card[l]);
    return n * lamina::core::vmm_granularity();
}

void Engine::slots_say(size_t l) {
    CK(cudaMemcpyAsync(m->layers[l].slot_of, slot_at[l].data(), slot_at[l].size() * 4, cudaMemcpyHostToDevice, st));
}

void Engine::layer_shrink(size_t l, int to) {
    const Layer& L = m->layers[l];
    std::vector<int32_t> out;
    for (const int32_t e : slot_exp[l])
        if (L.blob_h[(size_t) e] != nullptr) out.push_back(e);
    const size_t drop = (size_t) (on_card[l] - to);
    std::partial_sort(out.begin(), out.begin() + (std::ptrdiff_t) drop, out.end(),
                      [&](int32_t a, int32_t b) { return heat[l][(size_t) a] < heat[l][(size_t) b]; });
    std::vector<int32_t> holes;   // the slots that stay which they leave
    for (size_t i = 0; i < drop; ++i) {
        const int32_t k = slot_at[l][(size_t) out[i]];
        slot_at[l][(size_t) out[i]] = -1;
        if (k < to) holes.push_back(k);
    }
    for (int k = to; k < on_card[l]; ++k) {
        const int32_t e = slot_exp[l][(size_t) k];
        if (slot_at[l][(size_t) e] < 0) continue;
        const int32_t h = holes.back();
        holes.pop_back();
        CK(cudaMemcpyAsync(L.slots + (size_t) h * L.stride, L.slots + (size_t) k * L.stride, L.stride,
                           cudaMemcpyDeviceToDevice, st));
        slot_exp[l][(size_t) h] = e;
        slot_at[l][(size_t) e] = h;
    }
    slot_exp[l].resize((size_t) to);
}

void Engine::layer_chunks(size_t l, int to) {
    const Layer& L = m->layers[l];
    spare.unmap_from(*L.slot_vm, slot_chunks(L, to), L.slot_vm->chunks());
    n_held += to - on_card[l];
    on_card[l] = to;
    slots_say(l);
}

void Engine::layer_grow(size_t l, int to) {
    const Layer& L = m->layers[l];
    std::vector<int32_t> in;
    for (const int32_t e : L.order)
        if (slot_at[l][(size_t) e] < 0) in.push_back(e);
    const size_t n = (size_t) (to - on_card[l]);
    std::stable_sort(in.begin(), in.end(),
                     [&](int32_t a, int32_t b) { return heat[l][(size_t) a] > heat[l][(size_t) b]; });
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && L.blob_h[(size_t) in[j]] == L.blob_h[(size_t) in[j - 1]] + L.stride) ++j;
        CK(cudaMemcpyAsync(L.slots + ((size_t) on_card[l] + i) * L.stride, L.blob_h[(size_t) in[i]], (j - i) * L.stride,
                           cudaMemcpyHostToDevice, st));
        i = j;
    }
    for (size_t i = 0; i < n; ++i) {
        slot_at[l][(size_t) in[i]] = on_card[l] + (int32_t) i;
        slot_exp[l].push_back(in[i]);
    }
    // (what is mapped past the slots: zeros, a kernel may read past a short last row)
    CK(cudaMemsetAsync(L.slots + (size_t) to * L.stride, 0,
                       (size_t) slot_chunks(L, to) * lamina::core::vmm_granularity() - (size_t) to * L.stride, st));
}

std::vector<std::pair<float, int32_t>> Engine::by_heat(bool there) const {
    const int32_t E = (int32_t) m->g.n_expert;
    std::vector<std::pair<float, int32_t>> v;
    for (size_t l = 0; l < on_card.size(); ++l)
        for (int32_t e = 0; e < E; ++e)
            if (m->layers[l].blob_h[(size_t) e] != nullptr && (slot_at[l][(size_t) e] >= 0) == there)
                v.emplace_back(heat[l][(size_t) e], (int32_t) l * E + e);
    return v;
}

bool Engine::give_way(int64_t chunks) {
    const int32_t E = (int32_t) m->g.n_expert;
    std::vector<std::pair<float, int32_t>> c = by_heat(true);
    std::sort(c.begin(), c.end());
    std::vector<int> to = on_card;
    int64_t got = 0;
    for (size_t i = 0; i < c.size() && got < chunks; ++i) {
        const size_t l = (size_t) (c[i].second / E);
        got += slot_chunks(m->layers[l], to[l]) - slot_chunks(m->layers[l], to[l] - 1);
        --to[l];
    }
    if (got < chunks) return false;
    for (size_t l = 0; l < on_card.size(); ++l)
        if (to[l] < on_card[l]) layer_shrink(l, to[l]);
    CK(cudaStreamSynchronize(st));   // (the forwards before, and the moves: a
                                     // chunk is unmapped once nothing reads it)
    for (size_t l = 0; l < on_card.size(); ++l)
        if (to[l] < on_card[l]) layer_chunks(l, to[l]);
    return true;
}

void Engine::place() {
    if (!m->in_ram) return;
    CK(cudaStreamSynchronize(st));
    const uint64_t G = lamina::core::vmm_granularity();
    const int32_t E = (int32_t) m->g.n_expert;
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    int64_t budget = (int64_t) (slot_bytes() / G) + spare.room(fr, reserve);
    if (m->expert_cap > 0) budget = std::min(budget, (int64_t) (m->expert_cap / G));
    // each layer's count: the ones in VRAM alone, then the hottest of the others while their chunks fit
    std::vector<std::pair<float, int32_t>> c = by_heat(true);
    for (auto& x : c) x.first *= kSwapLead;
    {
        const std::vector<std::pair<float, int32_t>> off = by_heat(false);
        c.insert(c.end(), off.begin(), off.end());
    }
    std::stable_sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<int> to(on_card.size());
    for (size_t l = 0; l < on_card.size(); ++l) {
        to[l] = m->layers[l].n_slots;
        budget -= slot_chunks(m->layers[l], to[l]);
    }
    for (const auto& x : c) {
        const size_t l = (size_t) (x.second / E);
        const int64_t more = slot_chunks(m->layers[l], to[l] + 1) - slot_chunks(m->layers[l], to[l]);
        if (more > budget) break;
        budget -= more;
        ++to[l];
    }
    // the layers that give slots first; then the others' chunks (a layer that does not get its own - the VRAM
    // went elsewhere meanwhile - keeps what it has) and their experts
    bool any = false;
    for (size_t l = 0; l < on_card.size(); ++l)
        if (to[l] < on_card[l]) {
            layer_shrink(l, to[l]);
            any = true;
        }
    if (any) CK(cudaStreamSynchronize(st));
    for (size_t l = 0; l < on_card.size(); ++l)
        if (to[l] < on_card[l]) layer_chunks(l, to[l]);
    for (size_t l = 0; l < on_card.size(); ++l) {
        if (to[l] <= on_card[l]) continue;
        const Layer& L = m->layers[l];
        if (!L.slot_vm->map_range(0, slot_chunks(L, to[l]), [&] { return spare.take(); })) {
            layer_chunks(l, on_card[l]);
            continue;
        }
        layer_grow(l, to[l]);
        any = true;
    }
    if (!any) return;
    CK(cudaStreamSynchronize(st));
    for (size_t l = 0; l < on_card.size(); ++l)
        if (to[l] > on_card[l] && (int) slot_exp[l].size() == to[l]) layer_chunks(l, to[l]);
}

void Engine::adapt() {
    heat_w /= kHeatKeep;   // (a forward: the entries before it fade)
    if (heat_w > 1e18f) {
        for (std::vector<float>& h : heat)
            for (float& x : h) x /= heat_w;
        heat_w = 1.f;
    }
    struct Swap {
        float lead;
        int l, out, in;
    } best[kSwaps];
    int n = 0;
    const int E = (int) m->g.n_expert;
    for (size_t l = 0; l < on_card.size(); ++l) {
        if (on_card[l] == 0 || on_card[l] == E) continue;
        const Layer& L = m->layers[l];
        const float* const h = heat[l].data();
        int out = -1, in = -1;
        for (int e = 0; e < E; ++e) {
            if (slot_at[l][(size_t) e] < 0) {
                if (in < 0 || h[e] > h[in]) in = e;
            } else if (L.blob_h[(size_t) e] != nullptr && (out < 0 || h[e] < h[out])) {
                out = e;
            }
        }
        if (in < 0 || out < 0 || h[in] <= h[out] * kSwapLead + 0.5f * heat_w) continue;
        const Swap sw{h[in] - h[out], (int) l, out, in};
        int at = n;
        if (n == kSwaps) {
            if (best[n - 1].lead >= sw.lead) continue;
            at = n - 1;
        } else {
            ++n;
        }
        best[at] = sw;
        for (; at > 0 && best[at].lead > best[at - 1].lead; --at) std::swap(best[at], best[at - 1]);
    }
    for (int i = 0; i < n; ++i) {
        const size_t l = (size_t) best[i].l;
        const Layer& L = m->layers[l];
        const int32_t slot = slot_at[l][(size_t) best[i].out];
        swap_h[2 * i] = -1;
        swap_h[2 * i + 1] = slot;
        CK(cudaMemcpyAsync(L.slot_of + best[i].out, swap_h + 2 * i, 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(L.slots + (size_t) slot * L.stride, L.blob_h[(size_t) best[i].in], L.stride,
                           cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(L.slot_of + best[i].in, swap_h + 2 * i + 1, 4, cudaMemcpyHostToDevice, st));
        slot_at[l][(size_t) best[i].out] = -1;
        slot_at[l][(size_t) best[i].in] = slot;
        slot_exp[l][(size_t) slot] = best[i].in;
        ++swaps;
    }
}

void Engine::profile_write(bool now) {
    if (profile_save.empty() || !profile_new || !m->in_ram) return;
    if (!now && std::chrono::duration<double>(Clock::now() - profile_at).count() < profile_every) return;
    const size_t nl = m->layers.size(), E = (size_t) m->g.n_expert;
    std::vector<double> h(nl * E);
    for (size_t l = 0; l < nl; ++l)
        for (size_t e = 0; e < E; ++e) h[l * E + e] = heat[l][e];
    const std::vector<std::pair<int32_t, int32_t>> ranked =
        lamina::core::blend_learned_profile((int64_t) nl, (int64_t) E, h, m->ranked, 1.0, false);
    std::string err;
    if (!lamina::core::write_expert_profile(profile_save, (int64_t) nl, (int64_t) E, ranked, err))
        std::fprintf(stderr, "lamina: the experts' ranking was not saved: %s\n", err.c_str());
    profile_at = Clock::now();
    profile_new = false;
}

void Engine::rates() {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd;
    cpu_job_ms.assign(m->layers.size(), 0.12f);
    cpu_row_ms.assign(m->layers.size(), 0.035f);
    {   // the link's rate as the GPUs' probe saw it (kept for the boot), until the uploads measure their own
        int dev = 0;
        CK(cudaGetDevice(&dev));
        const std::vector<lamina::core::GpuProbe> pr = lamina::core::probe_gpus({dev}, dev);
        if (!pr.empty() && pr[0].h2d_gbps > 0) up_ms_mb = 1.0 / pr[0].h2d_gbps;   // (GB/s: MB a ms)
    }
    std::vector<float> x((size_t) kMaxT * N), out((size_t) 8 * kMaxT * N);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (float& v : x) v = nd(rng);
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& L = m->layers[li];
        std::vector<const uint8_t*> blobs;
        for (const uint8_t* b : L.blob_h)
            if (b != nullptr) blobs.push_back(b);
        if (blobs.size() < 32) continue;
        for (int t = 0; t < kMaxT; ++t)
            C::native_quant_act(L.fmt, x.data() + (size_t) t * N, acts.data() + (size_t) t * C::kNativeActBytes);
        double ms[2] = {1e9, 1e9};   // (the best of three sets of other experts each)
        for (int pass = 0; pass < 6; ++pass) {
            const int nt = pass & 1 ? kMaxT : 1;
            jobs.clear();
            for (int e = 0; e < 8; ++e) {
                C::ExpertJobMulti j;
                j.blob = blobs[(size_t) ((pass * 8 + e) * 7) % blobs.size()];
                for (int t = 0; t < nt; ++t) {
                    j.nact[t] = acts.data() + (size_t) t * C::kNativeActBytes;
                    j.out[t] = out.data() + ((size_t) e * kMaxT + (size_t) t) * N;
                }
                j.nt = nt;
                jobs.push_back(j);
            }
            const auto t0 = Clock::now();
            pool->run_native(L.fmt, jobs.data(), 8);
            ms[pass & 1] = std::min(ms[pass & 1], ms_since(t0) / 8.0);
        }
        cpu_job_ms[li] = (float) ms[0];
        cpu_row_ms[li] = (float) std::max(0.0, (ms[1] - ms[0]) / (kMaxT - 1));
    }
    std::fprintf(stderr,
                 "lamina: a RAM expert's upload %.2f ms (%.1f GB/s), the CPU's job of it %.3f ms and %.3f ms a row "
                 "more (layer 0)\n",
                 up_ms_mb * (double) m->layers[0].stride / 1e6, 1.0 / up_ms_mb, cpu_job_ms[0], cpu_row_ms[0]);
}

void Engine::pool_bench() {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd;
    std::vector<float> x((size_t) kMaxT * N), out((size_t) 64 * kMaxT * N);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (float& v : x) v = nd(rng);
    for (const size_t li : {(size_t) 0, m->layers.size() - 1}) {
        const Layer& L = m->layers[li];
        std::vector<const uint8_t*> blobs;
        for (const uint8_t* b : L.blob_h)
            if (b != nullptr) blobs.push_back(b);
        if (blobs.size() < 64) continue;
        for (int t = 0; t < kMaxT; ++t)
            C::native_quant_act(L.fmt, x.data() + (size_t) t * N, acts.data() + (size_t) t * C::kNativeActBytes);
        for (const int ne : {1, 2, 4, 8, 16, 64})
            for (const int nt : {1, 2, 4, 8}) {
                const int reps = std::max(2, 256 / (ne * nt));
                size_t at = 0;
                const auto t0 = Clock::now();
                for (int r = 0; r < reps; ++r) {
                    jobs.clear();
                    for (int e = 0; e < ne; ++e) {
                        C::ExpertJobMulti j;
                        j.blob = blobs[at++ % blobs.size()];   // (other experts each time: none in a cache)
                        for (int t = 0; t < nt; ++t) {
                            j.nact[t] = acts.data() + (size_t) t * C::kNativeActBytes;
                            j.out[t] = out.data() + ((size_t) e * kMaxT + (size_t) t) * N;
                        }
                        j.nt = nt;
                        jobs.push_back(j);
                    }
                    pool->run_native(L.fmt, jobs.data(), ne);
                }
                const double ms = ms_since(t0) / reps;
                std::fprintf(
                    stderr,
                    "lamina: pool, layer %zu (types %d/%d, %.2f MB an expert): %2d experts x %d rows %7.3f ms, "
                    "%6.1f us an entry, %5.1f GB/s\n",
                    li, L.gl.gu_type, L.gl.d_type, (double) L.stride / 1e6, ne, nt, ms, 1000.0 * ms / (ne * nt),
                    (double) ne * (double) L.stride / 1e6 / ms);
            }
    }
}

bool Engine::chunks_room(int64_t need) {
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const int64_t have = spare.room(fr, reserve);
    return have >= need || give_way(need - have);
}

bool Engine::scratch_fit() {
    const uint64_t G = lamina::core::vmm_granularity();
    for (;;) {
        const int64_t want = scratch_chunks();
        if (want <= x_chunks) return true;
        const int64_t before = n_held;
        if (!chunks_room(want - x_chunks)) return false;
        if (n_held != before) continue;   // (the experts gave way: a layer may have more in RAM now)
        ahead_drop();
        if (!x_vm->map_range(0, want, [&] { return spare.take(); })) {   // (what it mapped back
                                                                         // to the spare chunks)
            spare.unmap_from(*x_vm, x_chunks, want);
            return false;
        }
        CK(cudaMemsetAsync(x_vm->base() + (size_t) x_chunks * G, 0, (size_t) (want - x_chunks) * G, st));
        x_chunks = want;
        return true;
    }
}

int64_t Engine::scratch_chunks() const {
    const uint64_t G = lamina::core::vmm_granularity();
    uint64_t most = 0;
    for (size_t l = 0; l < on_card.size(); ++l)
        most = std::max<uint64_t>(most, (uint64_t) (m->g.n_expert - on_card[l]) * m->layers[l].stride);
    return most ? (int64_t) ((most + kWeightPad + G - 1) / G) : 0;
}

void Engine::settle() {
    for (int pass = 0; pass < 2; ++pass) {
        place();
        for (const int64_t want = scratch_chunks(); x_chunks > want; --x_chunks)
            if (x_vm->mapped(x_chunks - 1)) spare.give(x_vm->unmap(x_chunks - 1));
        if (spare.empty()) break;
    }
}

void Engine::relax() {
    route_dump(2, 0, 0, nullptr);
    if (route_f != nullptr) std::fflush(route_f);
    if (!m->in_ram) return;
    const uint64_t G = lamina::core::vmm_granularity();
    CK(cudaStreamSynchronize(st));
    ahead_drop();
    if (grow && lo == 0) {
        const int64_t target = std::min<int64_t>(ctx, (pos() + 3 * kGrow - 1) / kGrow * kGrow);
        auto chunks = [&](int64_t cells) { return (int64_t) (((uint64_t) cells * cell_bytes + G - 1) / G); };
        if (mapped > target) {
            for (Visit& V : visits) {
                if (!V.k_vm) continue;
                for (int64_t c = chunks(target); c < chunks(mapped); ++c) {
                    if (V.k_vm->mapped(c)) spare.give(V.k_vm->unmap(c));
                    if (V.v_vm->mapped(c)) spare.give(V.v_vm->unmap(c));
                }
            }
            mapped = target;
        }
    }
    settle();
    spare.release_all();
    profile_write(false);
}

std::string Engine::ram_summary() {
    if (!m->in_ram) return {};
    char b[360];
    std::snprintf(
        b, sizeof b,
        "; %lld of %zu experts on the GPU, %s %.1f%% of %lld entries (%.1f ms), %lld swaps; "
        "the chunks' %lld RAM entries: %.1f%% the CPU's, %lld experts sent and %lld ahead (%.0f%% of those routed)",
        (long long) n_held, m->ranked.size(), xc ? "the RAM experts' card's" : "the CPU's",
        ex_entries ? 100.0 * (double) ex_ram / (double) ex_entries : 0.0, ex_entries, ex_ms, swaps, ck_entries,
        ck_entries ? 100.0 * (double) ck_cpu / (double) ck_entries : 0.0, ck_sent, ck_ahead,
        ck_ahead ? 100.0 * (double) ck_hit / (double) ck_ahead : 0.0);
    ex_entries = ex_ram = swaps = ck_entries = ck_cpu = ck_sent = ck_ahead = ck_hit = 0;
    ex_ms = 0;
    return b;
}

void Engine::moe_cut(int v, int T) {
    if (capturing) {
        Seg sg;
        sg.moe = v;
        *bell_h = -1;
        seg_cut(sg);
    }
    moe_host(v, T);
    if (capturing) capture_begin(st);
}

int Engine::bell_wait() {
    (void) cudaStreamQuery(st);   // (submitted now, not at the next call into the driver)
    const volatile int32_t* const bell = bell_h;
    for (unsigned spins = 1; *bell < 0; ++spins) {
        lamina::platform::cpu_relax();
        if ((spins & 0xfffff) != 0) continue;
        const cudaError_t q = cudaStreamQuery(st);   // (a stream that stopped says why: no wait without an end)
        if (q == cudaErrorNotReady) {
            (void) cudaGetLastError();
            continue;
        }
        CK(q);
        if (*bell < 0) {
            std::fprintf(stderr, "lamina: a forward's routing did not reach the host\n");
            throw Fatal{1};
        }
    }
    lamina::platform::device_load_fence();   // (the routing, which the GPU wrote before the bell)
    return *bell;
}

void Engine::moe_host(int v, int T) {
    const Geometry& g = m->g;
    const size_t li = (size_t) visits[(size_t) v].layer;
    const Layer& L = m->layers[li];
    const int N = (int) g.n_embd, top_k = (int) g.top_k, n_ent = T * top_k;
    const int n_miss = bell_wait();
    ex_entries += n_ent;
    route_dump(1, (int) li, n_ent, moe_h);
    for (int e = 0; e < n_ent; ++e) heat[li][(size_t) moe_h[e]] += heat_w;
    profile_new = true;
    if (n_miss == 0) return;
    const auto t0 = Clock::now();
    const int32_t* const ids = moe_h;
    const float* const nrm = (const float*) (moe_h + (size_t) kMaxT * (size_t) top_k);
    jobs.clear();
    int job_of[ik::kExpertMax];
    std::fill(job_of, job_of + g.n_expert, -1);
    bool quantized[kMaxT] = {};
    int k = 0;
    for (int e = 0; e < n_ent; ++e) {
        const int ex = ids[e], t = e / top_k;
        if (slot_at[li][(size_t) ex] >= 0) continue;
        uint8_t* const act = acts.data() + (size_t) t * C::kNativeActBytes;
        if (!quantized[t]) {
            C::native_quant_act(L.fmt, nrm + (size_t) t * N, act);
            quantized[t] = true;
        }
        if (job_of[ex] < 0) {
            C::ExpertJobMulti j;
            j.blob = L.blob_h[(size_t) ex];
            job_of[ex] = (int) jobs.size();
            jobs.push_back(j);
        }
        C::ExpertJobMulti& j = jobs[(size_t) job_of[ex]];
        j.nact[j.nt] = act;
        j.out[j.nt] = rows_h + (size_t) k * N;
        ++j.nt;
        ++k;
    }
    if (k != n_miss) {
        std::fprintf(stderr, "lamina: the card counts %d routed entries without a slot, the host %d\n", n_miss, k);
        throw Fatal{1};
    }
    if (xc) {   // (on the card of the RAM experts: the groups as the jobs have them, an entry's row its k)
        XCard& x = *xc;
        const int ng = (int) jobs.size();
        int32_t* const start = x.tab_h;
        int32_t* const dst = start + ng + 2;
        int32_t* const tok = dst + k;
        int fill[ik::kExpertMax];   // (a group's entries, then where its next one goes)
        std::fill(fill, fill + ng, 0);
        for (int ex = 0; ex < (int) g.n_expert; ++ex)
            if (job_of[ex] >= 0) x.ptr_h[job_of[ex]] = x.blob[li][(size_t) ex];
        for (int ee = 0; ee < n_ent; ++ee)
            if (slot_at[li][(size_t) ids[ee]] < 0) ++fill[job_of[ids[ee]]];
        int at = 0;
        for (int gi = 0; gi < ng; ++gi) {
            start[gi] = at;
            at += fill[gi];
            fill[gi] = start[gi];
        }
        start[ng] = at;
        start[ng + 1] = ng;   // (the count, read on the card)
        for (int ee = 0, kk = 0; ee < n_ent; ++ee) {
            if (slot_at[li][(size_t) ids[ee]] >= 0) continue;
            const int p = fill[job_of[ids[ee]]]++;
            dst[p] = kk++;
            tok[p] = ee / top_k;
        }
        const OnDevice dv(x.dev);
        CK(cudaMemcpyAsync(x.ptr_d, x.ptr_h, (size_t) ng * 8, cudaMemcpyHostToDevice, x.st));
        CK(cudaMemcpyAsync(x.tab_d, x.tab_h, (size_t) (ng + 2 + 2 * k) * 4, cudaMemcpyHostToDevice, x.st));
        K::quantize_q8_1_rows(x.nrm_d, T, N, x.xq_d, x.st);
        K::NativeExpertLayout xl = L.gl;
        xl.x_il = false;
        K::native_expert_grouped(xl, x.ptr_d, x.tab_d, x.tab_d + ng + 1, x.tab_d + ng + 2, x.tab_d + ng + 2 + k, ng, k,
                                 x.xq_d, (int64_t) (N / 32) * kQ8_1Bytes, x.scratch, x.rows_d, x.st);
        CK(cudaEventRecord(x.ev, x.st));
    } else {
        pool->run_native(L.fmt, jobs.data(), (int) jobs.size());
    }
    if (xc) CK(cudaStreamWaitEvent(st, xc->ev, 0));
    CK(cudaMemcpyAsync(D.crows, rows_h, (size_t) k * N * 4, cudaMemcpyHostToDevice, st));
    ex_ram += k;
    ex_ms += ms_since(t0);
}

}   // namespace lamina::inkling2
