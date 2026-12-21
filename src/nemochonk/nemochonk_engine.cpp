// src/nemochonk/nemochonk_engine.cpp - the NemoChonk engine's host methods: the cards' buffers, the attention
// blocks' cells and the DeltaProduct layers' states, the context the VRAM holds, a prompt's forwards, the logits and
// picks to the host, the drafts' steps.  The kernels' launches: nemochonk_engine.cu.
#include "nemochonk_engine.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/row_buffers.hpp"
#include "lamina/core/state_copy.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/units.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace lamina::nemochonk {

using lamina::core::dzero;

namespace {

/// The text's last 32 tokens the draft head's subset may miss before it drafts over the whole vocabulary: Tekken's
/// ids are not ordered by frequency as closely as Qwen's (an English text holds about 6% of its tokens past 131,072,
/// a few in most 32), a text in another script about half
constexpr int kDraftVocabOutside = 4;
constexpr uint64_t kCardSlack = 256ull << 20;   // a card's VRAM past what card_bytes counts (MMQ's pool, the scratch
                                                // of a fixed size, the allocations' rounding)

/// The widest rows a forward's buffers take, by the geometry (before the layers load too)
struct Widths {
    size_t in = 0, ff = 0, ff_exp = 0;   // a product's input; the MLPs' hidden rows; an expert's
};
Widths widths(const Geometry& g) {
    Widths w;
    for (int64_t l = 0; l < g.n_blocks(); ++l) {
        w.ff_exp = std::max(w.ff_exp, (size_t) g.n_ff_exp[(size_t) l]);
        w.ff = std::max({w.ff, (size_t) g.n_ff[(size_t) l], w.ff_exp});
    }
    w.in = std::max({(size_t) g.n_embd, (size_t) g.q_width(), (size_t) g.ssm_inner, (size_t) g.n_latent, w.ff});
    return w;
}

size_t expert_image_bytes(const Geometry& g, int rows) {
    return MMQ::q8_bytes((int64_t) rows * g.top_k, (int64_t) widths(g).ff_exp);
}

/// The decode attention's partials: a window's rows' heads over the most blocks a row's cells take
size_t partials(const Geometry& g) {
    return (size_t) kMaxT * g.n_head * (size_t) ((g.idx_top_k + kAttnPer - 1) / kAttnPer);
}

/// A card's bytes a cell of context: its attention blocks' cells (the MTP block's with the last) and its row of the
/// indexer's scores a row
std::vector<uint64_t> cell_cost(const Engine& e) {
    const Model& m = *e.m;
    std::vector<uint64_t> c((size_t) e.n_cards(), 0);
    for (size_t li = 0; li < m.layers.size(); ++li)
        if (m.layers[li].attn) c[(size_t) m.stages.of((int64_t) li)] += cell_bytes(m.g);
    if (e.mtp()) c.back() += cell_bytes(m.g);
    for (uint64_t& b : c) b += card_cell_bytes(e.tmax);
    return c;
}

/// The context's cells every card's free VRAM above its reserve holds, up to the trained context; where a card holds
/// none the run ends, said
int64_t fitting_context(Engine& e, const std::vector<uint64_t>& reserve) {
    const std::vector<uint64_t> fr = e.free_vram();
    const std::vector<uint64_t> per = cell_cost(e);
    std::vector<uint64_t> chunk;
    for (const uint64_t b : per) chunk.push_back(b * (uint64_t) kCellGrain);
    int short_card = -1;
    const int64_t cells = lamina::core::context_cells(e.m->g.n_ctx, kCellGrain, fr, reserve, chunk, short_card);
    if (short_card < 0) return cells;
    const size_t s = (size_t) short_card;
    std::fprintf(stderr,
                 "lamina: the free VRAM of GPU %d (%.2f GiB above the %.2f GiB reserve) holds no context's cells "
                 "(--max-context N sets one)\n",
                 e.m->stages.dev[s], (double) (fr[s] > reserve[s] ? fr[s] - reserve[s] : 0) / lamina::kGiB,
                 (double) reserve[s] / lamina::kGiB);
    throw lamina::core::Fatal{1};
}

}   // namespace

template <class Take> void Engine::row_buffers(int T, int64_t ncells, Take& take) {
    const Geometry& g = m->g;
    const Widths w = widths(g);
    const size_t t = (size_t) T, N = (size_t) g.n_embd, Kp = (size_t) std::max<int64_t>(1, g.top_k), ne = t * Kp;
    const size_t LT = (size_t) g.n_latent, H3 = (size_t) kHouseholder;
    take(hs, t * g.hc * N);
    for (float** b : {&x, &xr, &o, &o2, &hfin}) take(*b, t * N);
    // One stream per card runs either mixer, then the routed experts, then the MLP. Only the routed sum
    // survives into the MLP. Verification keeps its DeltaProduct inputs separately until commit.
    const auto workspace = [&](uint8_t* base) {
        lamina::core::Bump attention{base}, delta{base}, experts{base}, mlp_rows{base};
        xln = attention.take<float>(t * N);
        for (float** b : {&aq, &att}) *b = attention.take<float>(t * g.q_width());
        for (float** b : {&ak, &av}) *b = attention.take<float>(t * g.head_dim);
        iq = attention.take<float>(t * g.idx_heads * g.idx_dim);
        ikr = attention.take<float>(t * g.idx_dim);
        iw = attention.take<float>(t * g.idx_heads);
        sel = attention.take<int32_t>(t * g.idx_top_k);

        gq = delta.take<float>(t * g.ssm_qk());
        gk = delta.take<float>(t * H3 * g.ssm_qk());
        gv = delta.take<float>(t * H3 * g.ssm_inner);
        for (float** b : {&gz, &gy}) *b = delta.take<float>(t * g.ssm_inner);
        ga = delta.take<float>(t * g.ssm_heads);
        gb = delta.take<float>(t * H3 * g.ssm_heads);
        gmix = delta.take<float>(t * g.ssm_channels());

        lat = experts.take<float>(t * LT);
        lg_r = experts.take<float>(t * g.n_expert);
        erows = experts.take<float>(ne * LT);
        if (use_mmq) mq_u = experts.take<float>(ne * w.ff_exp);
        fu = mlp_rows.take<float>(t * w.ff);
        return std::max({attention.used, delta.used, experts.used, mlp_rows.used});
    };
    uint8_t* scratch = nullptr;
    take(scratch, workspace(nullptr));
    if (scratch) workspace(scratch);
    take(lsum, t * LT);
    take(ewts, ne);
    for (int32_t** b : {&ids, &ent_dst, &ent_tok}) take(*b, ne);
    take(grp_ptr, ne + 1);
    take(grp_start, ne + 1);
    take(pr.xq, K::native_q8_1_bytes((int) w.in, 1) * t);   // (a chunk's rows on the MMVQ too)
    take(pos0, t + 1);
    take(scores, (size_t) held_score_rows(T) * (size_t) ncells);
    if (T <= kMaxT) return;
    // a prompt chunk's: the router's and the F16 / BF16 matrices' split sums on the tensor cores, those matrices'
    // input in 16 bits, MMQ's images and the experts' rows
    const int64_t widest = m->float_mats ? (int64_t) std::max({w.ff, (size_t) g.q_width(), H3 * g.ssm_qk()}) : 0;
    pr.gscr.bytes = K::gemm_scratch_bytes((int64_t) T, std::max<int64_t>(g.n_expert, widest));
    take(pr.gscr.p, pr.gscr.bytes);
    if (m->float_mats) take(pr.x16, t * w.in);
    if (!use_mmq) return;
    take(pr.mq_x, std::max(MMQ::q8_bytes(T, (int64_t) w.in), MMQ::q8_bytes((int64_t) ne, (int64_t) LT)));
    ident_rows = MMQ::ids_table_rows((int64_t) ne);
    take(ident, (size_t) ident_rows);
    take(rinv, ne);
    take(mq_hq, expert_image_bytes(g, T));
}

size_t Engine::window_slots(const Geometry& g, int rows) {
    // MMQ only runs for more than kMaxT rows. A verification window commits on this stream before the
    // next prompt. Index by trunk layer so the split planner and the allocation agree before placement.
    if (rows <= kMaxT || !MMQ::built()) return 0;
    return expert_image_bytes(g, rows) / gdp_window_bytes(g);
}

uint64_t Engine::card_bytes(const Model& m, int rows, int64_t ncells) {
    Engine probe;
    probe.m = &m;
    probe.use_mmq = rows > kMaxT && MMQ::built();
    lamina::core::CountBytes c;
    probe.row_buffers(rows, ncells, c);
    return c.bytes + partials(m.g) * (m.g.head_dim + 2) * sizeof(float) + kCardSlack;
}

void Engine::init(Model& model, int64_t max_ctx, int prefill, const std::vector<uint64_t>& reserve) {
    m = &model;
    const Geometry& g = m->g;
    const int S = m->stages.count();
    dev = m->stages.dev[0];
    CK(cudaSetDevice(dev));   // (use_card sets none for the card already current)
    if (S > 1) {              // (the current card's slot stays empty: use_card)
        cards.resize((size_t) S);
        for (int s = 1; s < S; ++s) cards[(size_t) s].dev = m->stages.dev[(size_t) s];
    }
    tmax = std::max(kMaxT, prefill);
    use_mmq = tmax > kMaxT && MMQ::built();
    const Widths w = widths(g);
    const size_t Kp = (size_t) std::max<int64_t>(1, g.top_k);
    each_card([&](int s) {   // each card's stream and its buffers of a fixed size; the head's on the last
        st = lamina::core::stream_new();
        if (S > 1) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        kernels_setup((int) g.n_head);
        pr.window = kMaxT;
        pr.use_mmq = use_mmq;
        CK(lamina::core::dmalloc(&pr.xil, K::native_q8_1_il_bytes((int) w.in, kMaxT)));
        n_groups = dzero<int32_t>(1);
        CK(lamina::core::dmalloc(&escr, K::native_expert_scratch_bytes((int64_t) (kMaxT * Kp), w.ff_exp)));
        tok_stage.alloc(tmax);
        const size_t parts = partials(g);
        pacc = dzero<float>(parts * g.head_dim);
        pm = dzero<float>(parts);
        pl = dzero<float>(parts);
        if (s + 1 == S) {
            logits = dzero<float>((size_t) kMaxT * g.n_vocab);
            pick = dzero<int32_t>(kMaxT);
            argmax_scratch = dzero<uint8_t>(K::argmax_rows_scratch_bytes(kMaxT));
        }
        if (!use_mmq) return;
        pr.mctx = std::make_unique<MMQ::Context>();
        const int E = (int) g.n_expert;
        rcnt = dzero<int32_t>((size_t) E);
        rcur = dzero<int32_t>((size_t) E);
        rbounds = dzero<int32_t>((size_t) E + 1);
        rmax = dzero<int32_t>(1);
    });
    // the context: --max-context's, else what each card's free VRAM above its reserve and its rows' buffers holds
    // (the drafts': the MTP block's buffers, the verify windows' inputs)
    std::vector<uint64_t> keep = reserve;
    each_card([&](int s) {
        lamina::core::CountBytes c;
        row_buffers(tmax, 0, c);
        keep[(size_t) s] += c.bytes + kCardSlack + ram_stage_bytes(g, ram_blob(s));
    });
    const size_t slots = mtp() ? window_slots(g, tmax) : 0;
    if (mtp()) {
        keep.back() += mtp_buffer_bytes(g.n_embd, tmax);
        for (size_t li = slots; li < m->layers.size(); ++li)
            if (!m->layers[li].attn) keep[(size_t) m->stages.of((int64_t) li)] += gdp_window_bytes(g);
    }
    if (max_ctx <= 0) max_ctx = fitting_context(*this, keep);
    ctx = std::max<int64_t>(kCellGrain, (std::min(max_ctx, g.n_ctx) + kCellGrain - 1) / kCellGrain * kCellGrain);
    score_rows = held_score_rows(tmax);
    attn_parts = (int) ((std::min(g.idx_top_k, ctx) + kAttnPer - 1) / kAttnPer);
    each_card([&](int) {
        score_blocks = score_grid(ctx);
        lamina::core::AllocZero alloc;
        row_buffers(tmax, ctx, alloc);
        if (use_mmq) MMQ::iota(ident, ident_rows, st);   // (after ident's zeros: dzero's landed)
    });
    // each attention block's cells (the MTP block's last) and each DeltaProduct layer's state on its card, its
    // verify windows' inputs where the MTP block drafts
    cells.resize(m->layers.size() + (mtp() ? 1 : 0));
    states.resize(m->layers.size());
    wins.resize(mtp() ? m->layers.size() : 0);
    for (size_t li = 0; li < cells.size(); ++li) {
        use_card(cells_card(li));
        if (li == m->layers.size() || m->layers[li].attn) {
            AttnCells& c = cells[li];
            c.k = dzero<__half>((size_t) ctx * g.head_dim);
            c.v = dzero<__half>((size_t) ctx * g.head_dim);
            c.ik = dzero<__half>((size_t) ctx * g.idx_dim);
            continue;
        }
        GdpState& s = states[li];
        s.s = dzero<float>((size_t) g.ssm_heads * g.ssm_state * g.ssm_v());
        s.conv = dzero<float>((size_t) (g.ssm_conv - 1) * g.ssm_channels());
        if (!mtp()) continue;
        const size_t count = gdp_window_bytes(g) / sizeof(float);
        wins[li] = gdp_window(g, li < slots ? static_cast<float*>(mq_hq) + li * count : dzero<float>(count));
    }
    each_card([&](int s) {   // pictures' row maps on the cards that embed tokens: the first, the last's MTP block
        if (!vision || (s != 0 && !(mtp() && s == n_cards() - 1))) return;
        d_map = lamina::core::dalloc<int32_t>((size_t) tmax);
        CK(lamina::core::hmalloc(&h_map, (size_t) tmax * sizeof(int32_t), cudaHostAllocDefault));
    });
    each_card([&](int s) {   // a window's stage for the experts of the card's layers in RAM
        const uint64_t bytes = ram_stage_bytes(g, ram_blob(s));
        if (bytes == 0) return;
        ram_stage = dzero<uint8_t>((size_t) bytes);
        const size_t groups = (size_t) std::min<int64_t>((int64_t) kMaxT * g.top_k, g.n_expert);
        for (unsigned long long** b : {&staged, &ram_ptr, &ram_at}) *b = dzero<unsigned long long>(groups);
        n_ram = dzero<int32_t>(1);
    });
    if (ram_on_cpu) init_cpu_experts();
    if (!profile_save.empty()) {
        hits.assign(m->layers.size(), nullptr);
        for (size_t li = 0; li < hits.size(); ++li) {
            if (!g.moe((int64_t) li)) continue;
            use_card(m->stages.of((int64_t) li));
            hits[li] = dzero<uint32_t>(2 * (size_t) g.n_expert);
        }
    }
    if (mtp()) {   // the MTP block's buffers (split.hpp's mtp_buffer_bytes) with the last card
        use_card(S - 1);
        const size_t N = (size_t) g.n_embd, R = (size_t) kMaxT;
        mcat = dzero<float>((size_t) tmax * 2 * N);
        mx = dzero<float>((size_t) tmax * N);
        hpend = dzero<float>((R + 1) * N);
        hseed = dzero<float>(N);
        mpos0 = dzero<int32_t>(R + 1);
        mtok_stage.alloc(kMaxT);
    }
    use_card(S - 1);
    const std::vector<uint64_t> fr = free_vram();   // (every card's work done)
    if (S > 1) {
        for (int s = 0; s < S; ++s)
            std::fprintf(stderr, "lamina: GPU %d: %.2f GiB free\n", m->stages.dev[(size_t) s],
                         (double) fr[(size_t) s] / lamina::kGiB);
        std::vector<std::pair<int, int>> crossings;   // (the hand-offs' peer copies: the pairs' access by --p2p)
        for (int s = 0; s + 1 < S; ++s)
            crossings.emplace_back(m->stages.dev[(size_t) s], m->stages.dev[(size_t) s + 1]);
        lamina::core::PeerLinks::get().setup(crossings, "the layer split's hand-offs between them");
    }
    if (tmax > kMaxT)
        std::fprintf(stderr, "lamina: prompt chunks of %d rows, their products on %s\n", tmax,
                     use_mmq ? "MMQ (int8)" : "the MMVQ");
    std::fprintf(stderr, "lamina: %lld cells of context\n", (long long) ctx);
    if (mtp()) std::fprintf(stderr, "lamina: up to %d drafts a step\n", drafts);
}

void Engine::init_cpu_experts() {
    const Geometry& g = m->g;
    cpu_fmt.resize(m->layers.size());
    bool any = false;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& L = m->layers[li];
        if (!L.in_ram) continue;
        K::cpu::NativeFmt& f = cpu_fmt[li];
        std::string why;
        if (K::cpu::native_fmt(L.gl.gu_type, L.gl.d_type, L.gl.n_embd, L.gl.n_ff, f, why)) {
            f = K::cpu::ungated_fmt(f);
            f.act = L.gl.act;
            f.act_beta = L.gl.act_beta;
            if (f.down_off != L.gl.down_off || f.bytes != L.gl.bytes) why = "its rows on the CPU are of another size";
        }
        if (!why.empty()) {
            std::fprintf(stderr, "lamina: --ram-experts cpu: layer %zu: %s\n", li, why.c_str());
            throw lamina::core::Fatal{2};
        }
        any = true;
    }
    if (!any) return;   // (the cards hold every layer's)
    pool = std::make_unique<K::cpu::ExpertPool>(cpu_threads);
    host_pin = std::make_unique<K::cpu::HostPin>(K::cpu::CorePlacement(false).host());
    cpu_acts.resize((size_t) kMaxT * K::cpu::kNativeActBytes);
    each_card([&](int s) {
        if (ram_blob(s) == 0) return;
        const size_t R = (size_t) kMaxT, LT = (size_t) g.n_latent, ne = R * (size_t) g.top_k;
        CK(lamina::core::hmalloc(&h_ids, ne * sizeof(int32_t), cudaHostAllocDefault));
        CK(lamina::core::hmalloc(&h_lat, R * LT * sizeof(float), cudaHostAllocDefault));
        CK(lamina::core::hmalloc(&h_rows, ne * LT * sizeof(float), cudaHostAllocDefault));
        CK(cudaEventCreateWithFlags(&routed, cudaEventDisableTiming));
    });
    std::fprintf(
        stderr,
        "lamina: the experts in RAM on the CPU, %d threads, for windows of up to %d rows (longer prompt chunks "
        "read them across the links)\n",
        pool->threads(), kMaxT);
}

void Engine::cpu_rows(const Layer& L, int T) {
    const Geometry& g = m->g;
    const int Kp = (int) g.top_k, LT = (int) g.n_latent;
    const K::cpu::NativeFmt& f = cpu_fmt[(size_t) (&L - m->layers.data())];
    cudaError_t q = cudaErrorNotReady;
    while ((q = cudaEventQuery(routed)) == cudaErrorNotReady) lamina::platform::cpu_relax();
    CK(q);
    cpu_jobs.begin(T, (int) g.n_expert, f, h_lat, (size_t) LT, cpu_acts.data());
    for (int e = 0; e < T * Kp; ++e)
        cpu_jobs.add(e / Kp, h_ids[e], L.experts_h + (size_t) h_ids[e] * L.stride, h_rows + (size_t) e * LT);
    pool->run_native(f, cpu_jobs.jobs.data(), (int) cpu_jobs.jobs.size());
}

uint64_t Engine::ram_blob(int s) const {
    uint64_t widest = 0;
    for (int li = m->stages.begin(s); li < m->stages.end[(size_t) s]; ++li)
        if (const Layer& L = m->layers[(size_t) li]; L.in_ram || L.rest != nullptr)
            widest = std::max<uint64_t>(widest, L.stride);
    return widest;
}

void Engine::profile_write(bool now) {
    if (hits.empty()) return;
    const auto t = std::chrono::steady_clock::now();
    if (!now && (profile_every <= 0 || std::chrono::duration<double>(t - profile_at).count() < profile_every)) return;
    profile_at = t;
    const size_t E = (size_t) m->g.n_expert;
    std::vector<double> heat(hits.size() * E, 0.0);
    std::vector<uint32_t> n(2 * E);
    bool any = false;
    for (size_t li = 0; li < hits.size(); ++li) {
        if (hits[li] == nullptr) continue;
        use_card(m->stages.of((int64_t) li));
        CK(cudaMemcpyAsync(n.data(), hits[li], n.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const std::vector<int32_t>& order = m->layers[li].order;
        for (size_t part = 0; part < 2; ++part) {   // (the answers' picks and the prompts' at equal weight)
            double sum = 0;
            for (size_t k = 0; k < E; ++k) sum += n[part * E + k];
            if (sum == 0) continue;
            any = true;
            for (size_t k = 0; k < E; ++k)
                heat[li * E + (order.empty() ? k : (size_t) order[k])] += (double) n[part * E + k] / sum;
        }
    }
    use_card(n_cards() - 1);
    if (!any) return;
    std::string err;
    if (!lamina::core::write_expert_profile(
            profile_save, (int64_t) hits.size(), (int64_t) E,
            lamina::core::blend_learned_profile((int64_t) hits.size(), (int64_t) E, heat, m->ranked), err))
        std::fprintf(stderr, "lamina: the experts' ranking was not saved: %s\n", err.c_str());
}

void Engine::reset() {
    pos = 0;
    seq.clear();
    unread.clear();
    const Geometry& g = m->g;
    for (size_t li = 0; li < states.size(); ++li) {
        if (states[li].s == nullptr) continue;
        use_card(m->stages.of((int64_t) li));
        CK(cudaMemsetAsync(states[li].s, 0, (size_t) g.ssm_heads * g.ssm_state * g.ssm_v() * sizeof(float), st));
        CK(cudaMemsetAsync(states[li].conv, 0, (size_t) (g.ssm_conv - 1) * g.ssm_channels() * sizeof(float), st));
    }
    use_card(n_cards() - 1);
    if (mtp()) CK(cudaMemsetAsync(hpend, 0, (size_t) g.n_embd * sizeof(float), st));   // (row 0 reads zeros)
}

void Engine::stage_pictures(int T) {
    each_card([&](int) {
        map_on = false;
        if (img == nullptr || img->pictures.empty() || h_map == nullptr) return;
        CK(cudaStreamSynchronize(st));   // (h_map's last copy read, d_img's last forward done)
        if (!img_held) {
            if (img->rows.size() > img_cap) {
                if (d_img != nullptr) CK(lamina::core::dfree(d_img));
                img_cap = img->rows.size();
                d_img = lamina::core::dalloc<float>(img_cap);
            }
            CK(cudaMemcpyAsync(d_img, img->rows.data(), img->rows.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            img_held = true;
        }
        for (int t = 0; t < T; ++t) {
            h_map[t] = img->row(pos + t);
            map_on = map_on || h_map[t] >= 0;
        }
        if (map_on) CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    });
}

int64_t Engine::feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk) {
    mtp_settle();
    each_card([&](int) { img_held = false; });
    int64_t done = 0;
    while (done < n) {
        const int T = (int) std::min<int64_t>(tmax, n - done);
        put_tokens(toks + done, T);
        stage_pictures(T);
        forward(T, done + T == n ? 1 : 0);
        if (mtp()) mtp_after(T);
        seq.insert(seq.end(), toks + done, toks + done + T);
        advance(T);
        done += T;
        if (on_chunk && !on_chunk(done)) break;
    }
    each_card([&](int) { map_on = false; });   // (the decode's forwards are text)
    CK(cudaStreamSynchronize(st));             // (the last card's done after the others': the read's time counts them)
    return done;
}

void Engine::host_logits(int r, std::vector<float>& out) {
    const int64_t V = m->g.n_vocab;
    out.resize((size_t) V);
    CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * V, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::host_picks(int n, int32_t* out) {
    CK(cudaMemcpyAsync(out, pick, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::step(int32_t t) {
    mtp_settle();
    put_tokens(&t, 1);
    forward(1, 1);
    if (mtp()) mtp_after(1);
    seq.push_back(t);
    advance(1);
}

void Engine::mtp_settle() {
    if (unread.empty()) return;
    const int R = (int) unread.size();
    use_card(n_cards() - 1);
    mtok_stage.put(mpos0, pos - R, unread.data(), R, st);
    mtp_rows(pos - R, R, false);
    const size_t N = (size_t) m->g.n_embd;   // (hpend's last row: the next row's)
    CK(cudaMemcpyAsync(hpend, hpend + (size_t) R * N, N * sizeof(float), cudaMemcpyDeviceToDevice, st));
    unread.clear();
}

void Engine::draft_vocab(int64_t first) {
    vocab.set(first, m->g.n_vocab, m->file->meta().special_ids());
    vocab.outside_max = kDraftVocabOutside;
    use_card(n_cards() - 1);
    dtail = lamina::core::gather_draft_tail(m->head, vocab.tail, st);
}

std::vector<int32_t> Engine::draft(int32_t tok, int n) {
    // the subset or the whole vocabulary by the text's last tokens
    vocab.note_text(seq);
    vocab.note(tok);
    // the rows the block has yet to read and tok's, tok's draft the last's pick; then each draft's row in turn
    std::vector<int32_t> rows = unread, out;
    rows.push_back(tok);
    const int R = (int) rows.size();
    use_card(n_cards() - 1);
    mtok_stage.put(mpos0, pos - (R - 1), rows.data(), R, st);
    mtp_rows(pos - (R - 1), R, false);
    unread.clear();
    for (int i = 0; i < n; ++i) {
        int32_t t = -1;
        host_picks(1, &t);
        if (t < 0) break;
        out.push_back(t);
        if (i + 1 == n) break;
        mtok_stage.put(mpos0, pos + 1 + i, &t, 1, st);
        mtp_rows(pos + 1 + i, 1, true);
    }
    return out;
}

void Engine::commit(int n) {
    for (int s = 0; s < n_cards(); ++s) {
        use_card(s);
        if (use_graphs) lamina::core::graph_launch(st, gc[n], [&] { commit_part(n); });
        else commit_part(n);
    }
}

void Engine::keep_rows(const std::vector<int32_t>& win, int n) {
    commit(n);   // (the last card current after)
    seq.insert(seq.end(), win.begin(), win.begin() + n);
    advance(n);
    // the MTP block's rows of the kept drafts: their tokens, the trunk's outputs of the rows before them, and the
    // last kept row's (the next row's)
    unread.assign(win.begin() + 1, win.begin() + n);
    CK(cudaMemcpyAsync(hpend, hfin, (size_t) n * m->g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
}

int32_t Engine::pick_next(const lamina::kernels::SamplerParams& sp, int r, const std::vector<int32_t>& hist) {
    int32_t t = -1;
    const int64_t V = m->g.n_vocab;
    sampler.pick(sp, logits + (size_t) r * V, 1, (int) V, pos, hist.data(), (int64_t) hist.size(), nullptr, st, &t);
    return t;
}

// ---- the state the conversation cache keeps: each DeltaProduct layer's recurrence then its conv rows, in layer order,
// then the logits of a prompt's end
uint64_t Engine::state_bytes() const {
    const Geometry& g = m->g;
    uint64_t b = 0;
    for (const GdpState& s : states)
        if (s.s != nullptr) b += layer_state_bytes(g);
    if (mtp()) b += (uint64_t) g.n_embd * sizeof(float);
    return b + lamina::core::end_logits_bytes(g.n_vocab);
}

uint8_t* Engine::states_copy(uint8_t* host, bool to_host) {
    if (to_host) mtp_settle();
    const Geometry& g = m->g;
    const auto copy = [&](void* at, size_t n) {
        CK(to_host ? cudaMemcpyAsync(host, at, n, cudaMemcpyDeviceToHost, st)
                   : cudaMemcpyAsync(at, host, n, cudaMemcpyHostToDevice, st));
        host += n;
    };
    const size_t rec = (size_t) g.ssm_heads * g.ssm_state * g.ssm_v() * sizeof(float),
                 conv = (size_t) (g.ssm_conv - 1) * g.ssm_channels() * sizeof(float);
    for (size_t li = 0; li < states.size(); ++li) {
        if (states[li].s == nullptr) continue;
        use_card(m->stages.of((int64_t) li));
        copy(states[li].s, rec);
        copy(states[li].conv, conv);
    }
    use_card(n_cards() - 1);
    if (mtp()) copy(hpend, (size_t) g.n_embd * sizeof(float));
    return host;
}

bool Engine::state_out(uint8_t* host) {
    uint8_t* const end = states_copy(host, true);
    if (!sync_cards()) throw lamina::core::Fatal{1};
    lamina::core::end_logits_out(end, end_logits, m->g.n_vocab);
    return true;
}

bool Engine::state_in(int64_t p_at, const uint8_t* host) {
    const uint8_t* const end = states_copy(const_cast<uint8_t*>(host), false);   // (read alone)
    logits_held = lamina::core::end_logits_in(end, m->g.n_vocab, held_logits);
    if (!sync_cards()) throw lamina::core::Fatal{1};
    pos = p_at;
    unread.clear();
    return true;
}

uint64_t Engine::kv_bytes(int64_t n) const {
    uint64_t b = 0;
    for (const AttnCells& c : cells)
        if (c.k != nullptr) b += cell_bytes(m->g) * (uint64_t) n;
    return b;
}

bool Engine::kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
    const Geometry& g = m->g;
    const size_t kv = (size_t) g.head_dim * sizeof(__half), ik = (size_t) g.idx_dim * sizeof(__half);
    if (to_host) mtp_settle();
    bool ok = true;
    for (size_t li = 0; li < cells.size(); ++li) {
        const AttnCells& c = cells[li];
        if (c.k == nullptr) continue;
        use_card(cells_card(li));
        const size_t cap = (size_t) ctx;
        ok = ok && lamina::core::kv_rows_copy(c.k, 1, cap, kv, lo, hi, held, host, to_host, st) &&
             lamina::core::kv_rows_copy(c.v, 1, cap, kv, lo, hi, held, host, to_host, st) &&
             lamina::core::kv_rows_copy(c.ik, 1, cap, ik, lo, hi, held, host, to_host, st);
    }
    return sync_cards() && ok;
}

void Engine::kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const {
    const Geometry& g = m->g;
    const size_t kv = (size_t) g.head_dim * sizeof(__half), ik = (size_t) g.idx_dim * sizeof(__half);
    for (const AttnCells& c : cells) {
        if (c.k == nullptr) continue;
        lamina::core::kv_rows_pack(copy, 2, kv, lo, hi, held, out);
        lamina::core::kv_rows_pack(copy, 1, ik, lo, hi, held, out);
    }
}

}   // namespace lamina::nemochonk
