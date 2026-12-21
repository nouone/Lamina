// src/nemochonk/nemochonk_engine.cu - the NemoChonk engine's methods that launch kernels: a forward's parts on a
// card, the hand-off of the streams between cards, the head, the MTP block, a verify window's commit.  The host's:
// nemochonk_engine.cpp.
#include "nemochonk_engine.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/expert_groups.cuh"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/route.cuh"
#include "lamina/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>

#include "nemochonk_kernels.cuh"

namespace lamina::nemochonk {

namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) lamina::kernels::cuda_failed("%s: %s", what, cudaGetErrorString(e));
}

}   // namespace

void Engine::kernels_setup(int heads) {
    CK(cudaFuncSetAttribute(nck::k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nck::attn_smem(heads)));
}

int Engine::score_grid(int64_t cells) {
    int dev = 0, sms = 0, per_sm = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, nck::k_scores, nck::kScoreCells, 0));
    return (int) std::clamp<int64_t>(nck::blocks(cells, nck::kScoreCells), 1, (int64_t) sms * std::max(1, per_sm));
}

void Engine::put_tokens(const int32_t* toks, int T) {
    each_card([&](int) { tok_stage.put(pos0, pos, toks, T, st); });
}

void Engine::attention(const Layer& L, const AttnCells& c, const int32_t* p0, int64_t at, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, H = (int) g.n_head, IH = (int) g.idx_heads, K = (int) g.idx_top_k;
    quant(x, N, T);
    mm(L.wq, aq, T);
    mm(L.wk, ak, T);
    mm(L.wv, av, T);
    mm(L.ik, ikr, T);
    mm(L.iw, iw, T);
    const nck::Cells nc{c.k, c.v, c.ik};
    nck::k_put_cells<<<T, nck::kIdxDim, 0, st>>>(ak, av, ikr, L.ik_norm, L.ik_norm_b, g.eps_ln, nc, p0);
    check("k_put_cells");
    const bool picked = picks_at(at, T);
    if (picked) {
        nck::k_layer_norm<<<T, nck::kThreads, 0, st>>>(x, L.iq_norm, L.iq_norm_b, xln, N, g.eps_ln);
        quant(xln, N, T);
        mm(L.iq, iq, T);
        const float wscale = 1.0f / std::sqrt((float) (g.idx_dim * IH));
        for (int r0 = 0; r0 < T; r0 += score_rows) {
            const int nr = std::min(score_rows, T - r0);
            nck::k_scores<<<dim3(score_blocks, nr), nck::kScoreCells, 0, st>>>(iq, iw, IH, c.ik, p0, K, r0, wscale,
                                                                               scores, (size_t) ctx);
            nck::k_select<<<nr, nck::kSelectThreads, 0, st>>>(scores, (size_t) ctx, p0, K, r0, sel);
        }
        check("k_scores / k_select");
    }
    // a window's rows split over blocks of kAttnPer cells (their partials combined), as many as the most cells a row
    // attends take (the position's own: empty); a prompt chunk's a block a row (a row attends k cells at most)
    const bool window = T <= kMaxT;
    const int parts = window ? attn_parts : 1, per = window ? kAttnPer : K;
    const float scale = 1.0f / std::sqrt((float) g.head_dim);
    nck::k_attn<<<dim3(parts, T), nck::kAttnThreads, nck::attn_smem(H), st>>>(aq, nc, picked ? sel : nullptr, K, p0, H,
                                                                              scale, per, att, pm, pl, pacc);
    check("k_attn");
    if (parts > 1) {
        nck::k_attn_combine<<<dim3(H, T), nck::kHeadDim, 0, st>>>(pm, pl, pacc, parts, H, att);
        check("k_attn_combine");
    }
    quant(att, (int) g.q_width(), T);
    mm(L.wo, o, T);
}

void Engine::deltaproduct(size_t li, int T) {
    const Geometry& g = m->g;
    const Layer& L = m->layers[li];
    const int N = (int) g.n_embd, H = (int) g.ssm_heads;
    // (a verify window's inputs into the layer's own buffers, its kept rows replayed from them: commit_part)
    const GdpWindow w = verifying ? wins[li] : GdpWindow{gq, gk, gv, gmix, ga, gb};
    quant(x, N, T);
    mm(L.wq, w.q, T);
    mm(L.wk, w.k, T);
    mm(L.wv, w.v, T);
    mm(L.wg, gz, T);
    mm(L.alpha, w.a, T);
    mm(L.beta, w.b, T);
    const GdpState& s = states[li];
    const nck::ConvIn in{w.q, w.k, w.v, L.wq.n_out, L.wk.n_out, L.wv.n_out};
    const int C = (int) g.ssm_channels();
    nck::k_gdp_conv<<<dim3(nck::blocks(C, nck::kConvThreads), T), nck::kConvThreads, 0, st>>>(
        in, L.conv, s.conv, w.mix, lamina::nemochonk::kL2Eps);
    if (!verifying) nck::k_gdp_conv_state<<<nck::blocks(C), nck::kThreads, 0, st>>>(in, s.conv, T);
    const nck::GdpGates gates{w.a, w.b, L.dt_b, L.ssm_a, g.decay_min};
    nck::k_gdp_scan<<<dim3(H, nck::kSsmV / nck::kGdpCols), nck::kGdpScanThreads, 0, st>>>(s.s, w.mix, C, gates, H, gy,
                                                                                          T, !verifying);
    nck::k_gdp_norm<<<dim3(H, T), nck::kSsmV, 0, st>>>(gy, gz, L.ssm_norm, g.eps, H);
    check("deltaproduct");
    quant(gy, (int) g.ssm_inner, T);
    mm(L.wo, o, T);
}

void Engine::mlp(const Mat& up, const Mat& down, const float* in, float* out, int T) {
    quant(in, up.n_in, T);
    mm(up, fu, T);
    const int64_t n = (int64_t) T * up.n_out;
    nck::k_relu2<<<nck::blocks(n), nck::kThreads, 0, st>>>(fu, n);
    quant(fu, up.n_out, T);
    mm(down, out, T);
}

void Engine::experts_rows(const Layer& L, int r0, int T) {
    const Geometry& g = m->g;
    const int Kp = (int) g.top_k, LT = (int) g.n_latent, n_ent = T * Kp;
    const int32_t* rid = ids + (size_t) r0 * Kp;
    if (g.n_expert <= K::kGroupScanExperts && n_ent <= K::kGroupScanEntries)
        K::group_scan<false><<<1, K::kGroupScanExperts, 0, st>>>(rid, n_ent, Kp, (int) g.n_expert, nullptr, L.experts,
                                                                 L.stride, grp_ptr, grp_start, n_groups, ent_dst,
                                                                 ent_tok);
    else
        K::group_serial<1024, false><<<1, K::kGroupScanExperts, 0, st>>>(rid, n_ent, Kp, (int) g.n_expert, nullptr,
                                                                         L.experts, L.stride, grp_ptr, grp_start,
                                                                         n_groups, ent_dst, ent_tok);
    const int64_t cap = std::min<int64_t>(n_ent, g.n_expert);
    const unsigned long long* blobs = grp_ptr;
    if (L.in_ram) {   // (the routed blobs into VRAM first, by the whole card)
        nck::k_stage_blobs<<<nck::kStageBlocks, nck::kStageThreads, 0, st>>>(
            grp_ptr, n_groups, (uint32_t) (L.stride / sizeof(int4)), reinterpret_cast<int4*>(ram_stage), staged);
        blobs = staged;
    } else if (L.rest != nullptr) {   // (placed by use: those in RAM alone)
        nck::k_split_blobs<<<1, nck::kSplitThreads, 0, st>>>(
            grp_ptr, n_groups, (unsigned long long) (L.experts + (size_t) L.n_slots * L.stride), L.rest, ram_stage,
            L.stride, staged, ram_ptr, n_ram);
        nck::k_stage_blobs<<<nck::kStageBlocks, nck::kStageThreads, 0, st>>>(
            ram_ptr, n_ram, (uint32_t) (L.stride / sizeof(int4)), reinterpret_cast<int4*>(ram_stage), ram_at);
        blobs = staged;
    }
    quant(lat + (size_t) r0 * LT, LT, T);
    K::native_expert_grouped(L.gl, blobs, grp_start, n_groups, ent_dst, ent_tok, cap, n_ent, pr.xq,
                             (int64_t) (LT / 32) * lamina::kQ8_1Bytes, escr, erows + (size_t) r0 * Kp * LT, st);
}

void Engine::experts_mmq(const Layer& L, int T) {
    const Geometry& g = m->g;
    const int LT = (int) g.n_latent, E = (int) g.n_expert, Kp = (int) g.top_k, FE = (int) L.gl.n_ff, n_ent = T * Kp;
    // the entries sorted by expert, MMQ's tiles laid out from the bounds on the device (no wait for the host, so a
    // layer split's cards run a prompt's chunks at once)
    CK(K::sort_entries(ids, n_ent, Kp, E, rcnt, rcur, rbounds, rmax, ent_dst, ent_tok, rinv, st));
    // up of each expert's rows, relu^2, down into the sorted rows (k_moe_sum reads them through rinv)
    MMQ::quantize(lat, ent_tok, pr.mq_x, L.gl.gu_type, LT, LT, n_ent, st);
    MMQ::Product up;
    up.type = L.gl.gu_type;
    up.w_rows = FE;
    up.w_cols = LT;
    up.expert_bytes = L.stride;
    up.xq = pr.mq_x;
    up.ids = ident;
    up.ids_rows = ident_rows;
    up.total_rows = n_ent;
    up.max_rows = T;                     // (a token picks an expert once)
    up.opt_rows = (n_ent + E - 1) / E;   // the tile width for an expert's mean rows, as llama.cpp's launches
    up.dst = mq_u;
    up.ld_dst = FE;
    // (placed by use: the places in VRAM, then those in RAM, a launch each over their experts' bounds)
    const auto parts = [&](auto&& launch) {
        const int here = L.rest != nullptr ? L.n_slots : E;
        up.w = L.experts;
        up.n = here;
        up.bounds = rbounds;
        launch();
        if (here == E) return;
        up.w = L.rest;
        up.n = E - here;
        up.bounds = rbounds + here;
        launch();
    };
    parts([&] { pr.mctx->run(up, st); });
    const int64_t n = (int64_t) n_ent * FE;
    nck::k_relu2<<<nck::blocks(n), nck::kThreads, 0, st>>>(mq_u, n);
    parts([&] { pr.mctx->run_down(up, L.gl.down_off, L.gl.d_type, mq_u, mq_hq, erows, st, false); });
}

void Engine::moe(const Layer& L, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kp = (int) g.top_k, LT = (int) g.n_latent;
    // the routed input: its latent and the router's picks
    quant(xr, N, T);
    mm(L.latent_down, lat, T);
    const bool chunk = T > kMaxT, on_cpu = pool != nullptr && L.in_ram && !chunk;
    if (chunk) {
        K::Gemm32 r;
        r.x = xr;
        r.w = L.router;
        r.y = lg_r;
        r.T = T;
        r.N = E;
        r.K = N;
        K::gemm32(r, pr.gscr, st);
    } else {
        constexpr int kRows = nck::kThreads / 32;
        K::k_gemv_f32<<<dim3((unsigned) ((E + kRows - 1) / kRows), T), nck::kThreads, 0, st>>>(L.router, xr, lg_r, N, E,
                                                                                               1.f);
    }
    K::k_route_w<<<(unsigned) ((T + K::kRouteBlock / 32 - 1) / (K::kRouteBlock / 32)), K::kRouteBlock, 0, st>>>(
        lg_r, L.probs_b, E, Kp, g.w_norm, g.w_scale, T, ids, ewts, g.bias_on_logits);
    check("router");
    if (on_cpu) {   // (the shared expert below meanwhile; its hidden rows take the latents' and the entries' place)
        const size_t n_ent = (size_t) T * Kp;
        CK(cudaMemcpyAsync(h_ids, ids, n_ent * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_lat, lat, (size_t) T * LT * sizeof(float), cudaMemcpyDeviceToHost, st));
        part_end(WindowPart::Then::Routed, nullptr, T);
        mlp(L.up, L.down, x, o, T);
        check("shared expert");
        part_end(WindowPart::Then::Rows, &L, T);
        CK(cudaMemcpyAsync(erows, h_rows, n_ent * LT * sizeof(float), cudaMemcpyHostToDevice, st));
    } else if (chunk && use_mmq) experts_mmq(L, T);
    else
        for (int r0 = 0; r0 < T; r0 += kMaxT) experts_rows(L, r0, std::min(kMaxT, T - r0));
    K::k_moe_sum<<<dim3(nck::blocks(LT), T), nck::kThreads, 0, st>>>(erows, ewts, lsum, Kp, LT,
                                                                     chunk && use_mmq ? rinv : nullptr);
    nck::k_rms<<<T, nck::kThreads, 0, st>>>(lsum, L.routed_norm, lsum, LT, g.eps);
    check("experts");
    // the shared expert on the streams after the mixer, the latent's projection added
    if (!on_cpu) mlp(L.up, L.down, x, o, T);
    quant(lsum, LT, T);
    mm(L.latent_up, o2, T);
    const int64_t n = (int64_t) T * N;
    nck::k_add<<<nck::blocks(n), nck::kThreads, 0, st>>>(o, o2, n);
}

void Engine::head(const float* rows, int n) {
    const Geometry& g = m->g;
    quant(rows, (int) g.n_embd, n);
    mm(m->head, logits, n);
    K::argmax_rows(logits, n, (int) g.n_vocab, argmax_scratch, pick, st);
}

void Engine::commit_part(int n) {
    const Geometry& g = m->g;
    const int H = (int) g.ssm_heads, C = (int) g.ssm_channels();
    for (int li = m->stages.begin(cur); li < m->stages.end[(size_t) cur]; ++li) {
        const Layer& L = m->layers[(size_t) li];
        if (L.attn) continue;
        const GdpWindow& w = wins[(size_t) li];
        const GdpState& s = states[(size_t) li];
        const nck::ConvIn in{w.q, w.k, w.v, L.wq.n_out, L.wk.n_out, L.wv.n_out};
        nck::k_gdp_conv_state<<<nck::blocks(C), nck::kThreads, 0, st>>>(in, s.conv, n);
        const nck::GdpGates gates{w.a, w.b, L.dt_b, L.ssm_a, g.decay_min};
        nck::k_gdp_scan<<<dim3(H, nck::kSsmV / nck::kGdpCols), nck::kGdpScanThreads, 0, st>>>(s.s, w.mix, C, gates, H,
                                                                                              nullptr, n, true);
    }
    check("commit");
}

void Engine::mtp_body(const int32_t* p0, int64_t at, int R, const float* h0, int nh, const float* h1, bool head_on) {
    const Geometry& g = m->g;
    const Mtp& M = m->mtp;
    const Layer& L = M.L;
    const int N = (int) g.n_embd;
    const int64_t n = (int64_t) R * N;
    // x = eh_proj [rms(e) enorm | rms(h) hnorm]; the attention's input rms(x) attn_norm, the routed rms(x) pre_exp_norm
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, p0 + 1, R, N, x, st);
    picture_rows(x, R);   // (a prompt chunk's rows: mtp_after's)
    nck::k_mtp_in<<<R, nck::kThreads, 0, st>>>(x, h0, nh, h1, M.enorm, M.hnorm, mcat, N, g.eps);
    quant(mcat, 2 * N, R);
    mm(M.eh_proj, mx, R);
    nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.attn_norm, x, N, g.eps);
    if (L.pre_exp_norm) nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.pre_exp_norm, xr, N, g.eps);
    attention(L, cells.back(), p0, at, R);
    // r = x + attention; out = r + moe(rms(r) ffn_norm, the routed input), into mx
    nck::k_add<<<nck::blocks(n), nck::kThreads, 0, st>>>(mx, o, n);
    nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.ffn_norm, x, N, g.eps);
    if (!L.pre_exp_norm) nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.ffn_norm, xr, N, g.eps);
    moe(L, R);
    nck::k_add<<<nck::blocks(n), nck::kThreads, 0, st>>>(mx, o, n);
    check("mtp");
    if (!head_on) return;
    nck::k_rms<<<1, nck::kThreads, 0, st>>>(mx + (size_t) (R - 1) * N, M.shnorm, hseed, N, g.eps);
    draft_head();
}

void Engine::draft_head() {
    if (vocab.wide()) {
        head(hseed, 1);
        return;
    }
    quant(hseed, (int) m->g.n_embd, 1);
    Mat first = m->head;   // (its first rows: the matrix is row-major, so they are its first bytes)
    first.n_out = vocab.n;
    mm(first, logits, 1);
    const bool tail = dtail.rows.d != nullptr;
    if (tail) mm(dtail.rows, logits + vocab.n, 1);
    K::argmax_rows(logits, 1, vocab.n + (tail ? dtail.rows.n_out : 0), argmax_scratch, pick, st);
    if (tail) K::pick_tail(pick, vocab.n, dtail.ids, st);
}

void Engine::mtp_after(int T) {
    const int N = (int) m->g.n_embd;
    mtp_body(pos0, pos, T, hpend, 1, hfin, false);
    CK(cudaMemcpyAsync(hpend, hfin + (size_t) (T - 1) * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, st));
}

void Engine::mtp_rows(int64_t at, int R, bool chained) {
    const auto body = [&] { mtp_body(mpos0, at, R, chained ? hseed : hpend, R, nullptr, true); };
    if (use_graphs)
        lamina::core::graph_launch(st, gm[chained ? 1 : 0][picks_at(at, R) ? 1 : 0][vocab.wide() ? 1 : 0][R], body);
    else body();
}

void Engine::part_body(int T, int heads) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd;
    if (cur == 0) {   // the embedding's rows as every stream
        K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, pos0 + 1, T, N, x, st);
        picture_rows(x, T);
        const int64_t n = (int64_t) T * N;
        nck::k_streams<<<nck::blocks(n), nck::kThreads, 0, st>>>(x, hs, N, T);
    }
    nck::HcWrite pend;   // the last part's write, applied with the next part's read
    auto hc = [&](nck::HcRead r0, nck::HcRead r1) {
        nck::k_hc<<<T, nck::kThreads, 0, st>>>(hs, N, pend, r0, r1, g.eps);
        check("k_hc");
        pend = {};
    };
    for (int li = m->stages.begin(cur); li < m->stages.end[(size_t) cur]; ++li) {
        const Layer& L = m->layers[(size_t) li];
        hc({L.hc_attn.read, L.attn_norm, x}, g.moe(li) ? nck::HcRead{L.hc_moe, L.pre_exp_norm, xr} : nck::HcRead{});
        if (L.attn) attention(L, cells[(size_t) li], pos0, pos, T);
        else deltaproduct((size_t) li, T);
        pend = {L.hc_attn.mix, L.hc_attn.write, o};
        if (!g.has_ffn(li)) continue;
        hc({L.hc_ffn.read, L.ffn_norm, x}, {});
        if (g.moe(li)) {
            moe(L, T);
            if (!hits.empty()) {
                const int n = T * (int) g.top_k;
                nck::k_count_picks<<<nck::blocks(n), nck::kThreads, 0, st>>>(
                    ids, n, hits[(size_t) li] + (T > kMaxT ? (size_t) g.n_expert : 0));
            }
        } else mlp(L.up, L.down, x, o, T);
        pend = {L.hc_ffn.mix, L.hc_ffn.write, o};
    }
    if (!last_card()) {
        hc({}, {});   // (the last write, before the hand-off)
        return;
    }
    if (heads == 0 && !mtp()) return;   // (the streams are the forward's alone; the MTP block reads every row's)
    hc({m->hc_head, m->out_norm, hfin}, {});
    if (heads > 0) head(hfin + (size_t) (T - heads) * N, heads);
}

void Engine::picture_rows(float* rows, int T) {
    if (map_on) nck::k_picture_rows<<<T, nck::kThreads, 0, st>>>(rows, d_img, d_map, (int) m->g.n_embd);
}

void Engine::forward_part(int T, int heads) {
    // a window's every row's logits through a graph (a graph each: the rows, whether the indexer picks), else eagerly
    // (a chunk with a picture's rows too)
    if (use_graphs && T <= kMaxT && heads == T && !map_on) {
        if (pool != nullptr && ram_blob(cur) > 0) {
            launch_parts(wparts[verifying ? 1 : 0][picks(T) ? 1 : 0][T], T, heads);
            return;
        }
        lamina::core::graph_launch(st, gx[verifying ? 1 : 0][picks(T) ? 1 : 0][T], [&] { part_body(T, heads); });
        return;
    }
    part_body(T, heads);
}

void Engine::launch_parts(std::vector<WindowPart>& w, int T, int heads) {
    if (!w.empty()) {
        for (const WindowPart& p : w) {
            CK(cudaGraphLaunch(p.graph, st));
            host_work(p.then, p.layer, T);
        }
        return;
    }
    recording = &w;
    try {
        lamina::core::capture_begin(st);
        part_body(T, heads);
        part_end(WindowPart::Then::Go, nullptr, T);
    } catch (...) {
        recording = nullptr;
        w.clear();
        lamina::core::capture_abandon(st);
        throw;
    }
    recording = nullptr;
}

void Engine::part_end(WindowPart::Then then, const Layer* L, int T) {
    if (recording != nullptr) {
        recording->push_back({lamina::core::graph_end(st), then, L});
        CK(cudaGraphLaunch(recording->back().graph, st));
    }
    host_work(then, L, T);
    if (recording != nullptr && then != WindowPart::Then::Go) lamina::core::capture_begin(st);
}

void Engine::host_work(WindowPart::Then then, const Layer* L, int T) {
    if (then == WindowPart::Then::Routed) CK(cudaEventRecord(routed, st));
    if (then == WindowPart::Then::Rows) cpu_rows(*L, T);
}

void Engine::forward(int T, int heads, bool verify) {
    verifying = verify;
    for (int s = 0; s < n_cards(); ++s) {
        use_card(s);
        forward_part(T, heads);
        if (s + 1 < n_cards()) hand(s + 1, T);
    }
    verifying = false;
}

}   // namespace lamina::nemochonk
