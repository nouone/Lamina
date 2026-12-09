// tests/kernels/gdn_parity.cpp - the GDN kernels the engine runs, against float64 host references, then each against
// itself a token at a time: the conv, SiLU and q/k L2 norm (gdn_conv_l2_multi, gdn_conv_commit), the alpha and beta
// projections (gdn_ab_multi), the recurrence and its output norm (gdn_step_norm_multi, gdn_step_commit; fused_gdn_seq,
// the qwen35 path's, with either output gate).
//
// A rival reading of the SOURCE often produces well-formed output.  The ones these kernels can be wrong about are each
// asserted OBSERVABLE against a deliberately wrong reference before a kernel is judged:
//
//   1. MODULO head pairing, h % h_k, not INTERLEAVE: value head 1 reads q/k head 1, not head 0.  Both produce a
//      full-rank state of the right shape.
//   2. The decay applied BEFORE the rank-1 update.  After it is a one-line move that keeps every shape and magnitude.
//   3. The conv's SLIDE DIRECTION: tap 0 reads the OLDEST history entry, the new input is the last tap.  Reversed, it
//      is invisible on a symmetric history, so the history's entries are labelled by their position.
//   4. The conv weight's layout: tap i of channel c at c * 4 + i (ggml's ne = [4, channels], ne0 fast), not the
//      reference's (4, channels) row-major.
//   5. The L2 norm's eps on the SQUARED NORM, x / sqrt(sum(x^2) + eps), not on its mean: sqrt(128) = 11.3x apart.
//   6. The output gate: sigmoid(z) on Flash-Next, SiLU(z) on the qwen35 path's models.
//
// The STATE LAYOUT is (S, h_v, S) = [row][head][col], col fastest, where the reference's is (S, S, h_v): a mix-up is
// silent, so the state starts from a value that encodes its own coordinates.
//
// Then each window kernel at T = 1 .. kVerifyMaxT against one-token windows in turn, and gdn_step_norm_multi against
// fused_gdn_seq's sigmoid gate, bitwise: a verify window's tokens compute what decode steps compute.
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/fused_gdn.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace kn = lamina::kernels;

constexpr int S = 128;             // the state size: a head's width
constexpr int kTaps = 4;           // the conv's taps (d_conv)
constexpr int kHist = kTaps - 1;   // the conv history's entries
constexpr float kEps = 1e-6f;      // the L2 norm's and the output norm's
constexpr double kApart = 0.05;    // a rival reading differs from the right one by more (relative L1)
constexpr int kMaxT = kn::kVerifyMaxT;
constexpr int kLongT = 37;   // a conv over more tokens than a window holds (the prompt path runs whole chunks)

// the bound against float64 (relative L1): the float32 kernels' rounding (sums in float, __expf, rsqrtf), which
// measures 0.4-2.1e-7
constexpr double kTol = 1e-6;

/// a layer's GDN widths at a compiled shape
struct Geo {
    int h_k = 0, h_v = 0, n_embd = 0;
    int qk() const { return S * h_k; }          // q's channels, and k's
    int vd() const { return S * h_v; }          // v's, z's and y's
    int C() const { return 2 * qk() + vd(); }   // the conv's: q | k | v
};

/// a rival reading's distance from the right one, shown and judged observable: 1 when it is not
int apart(const char* what, double rel) {
    const bool ok = rel > kApart;
    std::printf("  %-50s %s (%.1f%% apart)\n", what, ok ? "observable" : "*** NOT OBSERVABLE ***", rel * 100);
    return ok ? 0 : 1;
}

/// a kernel's distance from the float64 reference, shown and judged within `tol`: 1 when it is over
int within(const std::string& what, double rel, double tol) {
    const bool ok = rel <= tol;
    std::printf("  %-50s rel %.2e%s\n", what.c_str(), rel, ok ? "" : "  *** over the bound ***");
    return ok ? 0 : 1;
}

/// rows [r0, r1) of `width` floats bitwise the same in two results: 0, else 1 and a line naming them
int differs(const std::string& what, const std::vector<float>& a, const std::vector<float>& b, size_t width, int r0,
            int r1) {
    const size_t at = (size_t) r0 * width, n = r1 > r0 ? (size_t) (r1 - r0) * width : 0;
    if (n == 0 || std::memcmp(a.data() + at, b.data() + at, n * sizeof(float)) == 0) return 0;
    std::printf("    *** %s differs ***\n", what.c_str());
    return 1;
}

/// two results bitwise the same: 0, else 1 and a line naming them
int differs(const std::string& what, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() == b.size()) return differs(what, a, b, a.size(), 0, 1);
    std::printf("    *** %s differs in size ***\n", what.c_str());
    return 1;
}

/// a (rows, cols) row-major matrix as (cols, rows)
std::vector<float> transpose(const std::vector<float>& m, int rows, int cols) {
    std::vector<float> t(m.size());
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) t[(size_t) c * rows + r] = m[(size_t) r * cols + c];
    return t;
}

// ---- the conv, SiLU and the q/k heads' L2 norm

/// entry e of [history | x_0 ..] for channel c, the history (3, C) row-major, oldest first
float conv_entry(const std::vector<float>& hist, const std::vector<float>& x, int C, int e, int c) {
    return e < kHist ? hist[(size_t) e * C + c] : x[(size_t) (e - kHist) * C + c];
}

/// gdn_conv_l2_multi's outputs for T tokens in float64: tap i of token t reads entry t + i of [history | x_0 .. x_t],
/// then SiLU, then the L2 norm of each of the first qk_heads 128-channel heads; the weight `kern` (4, C) row-major. The
/// rival readings: `reversed` puts tap 0 on the newest entry, `eps_on_mean` the L2 norm's eps on the mean square.
std::vector<double> ref_conv_l2(const std::vector<float>& hist, const std::vector<float>& x,
                                const std::vector<float>& kern, int C, int T, int qk_heads, bool reversed = false,
                                bool eps_on_mean = false) {
    std::vector<double> out((size_t) T * C);
    for (int t = 0; t < T; ++t) {
        double* o = out.data() + (size_t) t * C;
        for (int c = 0; c < C; ++c) {
            double sum = 0;
            for (int i = 0; i < kTaps; ++i)
                sum +=
                    (double) conv_entry(hist, x, C, t + (reversed ? kTaps - 1 - i : i), c) * kern[(size_t) i * C + c];
            o[c] = sum / (1.0 + std::exp(-sum));
        }
        for (int hd = 0; hd < qk_heads; ++hd) {
            double ss = 0;
            for (int j = 0; j < S; ++j) ss += o[hd * S + j] * o[hd * S + j];
            const double inv = 1.0 / std::sqrt((eps_on_mean ? ss / S : ss) + kEps);
            for (int j = 0; j < S; ++j) o[hd * S + j] *= inv;
        }
    }
    return out;
}

/// the history after n tokens as the kernels hold it, [channel][3]: the last three entries of [history | x_0 .. x_n-1]
std::vector<float> history_after(const std::vector<float>& hist, const std::vector<float>& x, int C, int n) {
    std::vector<float> h((size_t) C * kHist);
    for (int c = 0; c < C; ++c)
        for (int j = 0; j < kHist; ++j) h[(size_t) c * kHist + j] = conv_entry(hist, x, C, n + j, c);
    return h;
}

/// the conv against float64 over a window and over one committed token (decode's), each rival reading first; the
/// history the verify half leaves and the commit's: the failures
int check_conv(const Geo& g, std::mt19937& rng) {
    const int C = g.C(), qk_heads = 2 * g.h_k, T = kMaxT;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    // the history labelled by position: entry i of channel c is 0.5 (i + 1) plus the channel's offset
    std::vector<float> hist((size_t) kHist * C), x((size_t) T * C), kern((size_t) kTaps * C);
    for (int i = 0; i < kHist; ++i)
        for (int c = 0; c < C; ++c) hist[(size_t) i * C + c] = 0.5f * (float) (i + 1) + 0.01f * (float) (c % 50);
    for (auto& v : x) v = gauss(rng);
    for (auto& v : kern) v = 0.5f * gauss(rng);
    const std::vector<float> kW = transpose(kern, kTaps, C);   // tap i of channel c at c * 4 + i
    const std::vector<double> want = ref_conv_l2(hist, x, kern, C, T, qk_heads);
    std::printf("  the conv, SiLU and the q/k L2 norm, %d tokens:\n", T);
    int bad = apart("slide direction: tap 0 on the oldest entry",
                    rel_l1(want, ref_conv_l2(hist, x, kern, C, T, qk_heads, true)));
    bad += apart("weight layout: [channel][tap]", rel_l1(want, ref_conv_l2(hist, x, kW, C, T, qk_heads)));
    bad += apart("L2 norm: eps on the sum, not on the mean",
                 rel_l1(want, ref_conv_l2(hist, x, kern, C, T, qk_heads, false, true)));

    const std::vector<float> hist_k = transpose(hist, kHist, C);   // [channel][3]
    DevBuf<float> d_hist(hist_k), d_x(x), d_w(kW), d_h((size_t) T * C);
    DevBuf<int32_t> d_n(std::vector<int32_t>{T});
    kn::gdn_conv_l2_multi(d_hist.p, d_x.p, d_w.p, d_h.p, C, qk_heads, kEps, T, nullptr);
    bad += within("gdn_conv_l2_multi vs float64", rel_l1(want, d_h.get()), kTol);
    bad += differs("gdn_conv_l2_multi's history (left as it was)", d_hist.get(), hist_k);
    kn::gdn_conv_commit(d_hist.p, d_x.p, C, d_n.p, nullptr);
    bad += differs("gdn_conv_commit's history", d_hist.get(), history_after(hist, x, C, T));
    // a one-token window keeps its token itself (decode)
    d_hist.put(hist_k);
    kn::gdn_conv_l2_multi(d_hist.p, d_x.p, d_w.p, d_h.p, C, qk_heads, kEps, 1, nullptr, 0, true);
    std::vector<float> got1 = d_h.get();
    got1.resize((size_t) C);
    bad += within("gdn_conv_l2_multi, one token committed, vs float64",
                  rel_l1(std::vector<double>(want.begin(), want.begin() + C), got1), kTol);
    bad += differs("the one-token commit's history", d_hist.get(), history_after(hist, x, C, 1));
    return bad;
}

/// gdn_conv_l2_multi over T tokens (and from t_begin, a split window's later group) against T one-token windows in
/// turn, each committing its token; gdn_conv_commit's history after n tokens against theirs; bitwise: the failures
int conv_windows(const Geo& g, std::mt19937& rng) {
    const int C = g.C(), qk_heads = 2 * g.h_k;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> kW((size_t) C * kTaps), hist((size_t) C * kHist);
    for (auto& v : kW) v = 0.5f * gauss(rng);
    DevBuf<float> d_w(kW);
    std::vector<int> lengths;
    for (int T = 1; T <= kMaxT; ++T) lengths.push_back(T);
    lengths.push_back(kLongT);
    int bad = 0, cases = 0;
    for (const int T : lengths) {
        std::vector<float> x((size_t) T * C);
        for (auto& v : x) v = gauss(rng);
        for (auto& v : hist) v = gauss(rng);
        DevBuf<float> d_x(x), d_hist(hist), d_h1((size_t) T * C), d_h((size_t) T * C);
        std::vector<std::vector<float>> hist_at = {hist};   // the history after each one-token window
        for (int t = 0; t < T; ++t) {
            kn::gdn_conv_l2_multi(d_hist.p, d_x.p + (size_t) t * C, d_w.p, d_h1.p + (size_t) t * C, C, qk_heads, kEps,
                                  1, nullptr, 0, true);
            hist_at.push_back(d_hist.get());
        }
        const std::vector<float> h1 = d_h1.get();
        const std::string at = "T=" + std::to_string(T) + ": ";
        d_hist.put(hist);
        kn::gdn_conv_l2_multi(d_hist.p, d_x.p, d_w.p, d_h.p, C, qk_heads, kEps, T, nullptr);
        bad += differs(at + "gdn_conv_l2_multi", d_h.get(), h1);
        const int tb = T / 2;
        check(cudaMemset(d_h.p, 0, (size_t) T * C * sizeof(float)), "memset");
        kn::gdn_conv_l2_multi(d_hist.p, d_x.p, d_w.p, d_h.p, C, qk_heads, kEps, T - tb, nullptr, tb);
        bad += differs(at + "gdn_conv_l2_multi from t_begin", d_h.get(), h1, (size_t) C, tb, T);
        cases += 2;
        for (int n = 0; n <= T; ++n) {
            d_hist.put(hist);
            DevBuf<int32_t> d_n(std::vector<int32_t>{n});
            kn::gdn_conv_commit(d_hist.p, d_x.p, C, d_n.p, nullptr);
            bad += differs(at + "gdn_conv_commit of " + std::to_string(n), d_hist.get(), hist_at[(size_t) n]);
            ++cases;
        }
    }
    std::printf("  %-50s %s (%d cases, 1-%d and %d tokens)\n", "the conv's windows == one-token windows",
                bad ? "*** NO ***" : "bitwise", cases, kMaxT, kLongT);
    return bad;
}

// ---- alpha and beta

/// gdn_ab_multi's outputs in float64 for T tokens' x: gate = softplus(w_alpha x + dt) * ssm_a, beta =
/// sigmoid(w_beta x), (T, h_v) each
void ref_ab(const std::vector<uint16_t>& wa, const std::vector<uint16_t>& wb, const std::vector<float>& dt,
            const std::vector<float>& ssm_a, const std::vector<float>& x, const Geo& g, int T,
            std::vector<double>& gate, std::vector<double>& beta) {
    gate.assign((size_t) T * g.h_v, 0.0);
    beta.assign(gate.size(), 0.0);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < g.h_v; ++r) {
            double a = 0, b = 0;
            for (int j = 0; j < g.n_embd; ++j) {
                const double xj = x[(size_t) t * g.n_embd + j];
                a += (double) kn::f32_from_bf16(wa[(size_t) r * g.n_embd + j]) * xj;
                b += (double) kn::f32_from_bf16(wb[(size_t) r * g.n_embd + j]) * xj;
            }
            gate[(size_t) t * g.h_v + r] = std::log1p(std::exp(a + dt[r])) * ssm_a[r];
            beta[(size_t) t * g.h_v + r] = 1.0 / (1.0 + std::exp(-b));
        }
}

/// gdn_ab_multi against float64, then over T = 1 .. kVerifyMaxT columns against one column at a time, bitwise: the
/// failures
int check_ab(const Geo& g, std::mt19937& rng) {
    const int h_v = g.h_v, n = g.n_embd;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<uint16_t> wa((size_t) h_v * n), wb(wa.size());
    for (auto& w : wa) w = kn::bf16_from_f32(0.05f * gauss(rng));
    for (auto& w : wb) w = kn::bf16_from_f32(0.05f * gauss(rng));
    std::vector<float> dt((size_t) h_v), ssm_a((size_t) h_v), x((size_t) kMaxT * n);
    for (auto& v : dt) v = gauss(rng);
    dt[0] = 30.0f;   // softplus's linear branch (above 20)
    for (auto& v : ssm_a) v = -(0.1f + 2.0f * uni(rng));
    for (auto& v : x) v = gauss(rng);
    DevBuf<uint16_t> d_wa(wa), d_wb(wb);
    DevBuf<float> d_dt(dt), d_sa(ssm_a), d_x(x), d_g((size_t) kMaxT * h_v), d_b((size_t) kMaxT * h_v);
    DevBuf<float> d_g1((size_t) kMaxT * h_v), d_b1((size_t) kMaxT * h_v);
    std::vector<double> want_g, want_b;
    ref_ab(wa, wb, dt, ssm_a, x, g, kMaxT, want_g, want_b);
    kn::gdn_ab_multi(d_x.p, d_wa.p, d_wb.p, d_dt.p, d_sa.p, d_g.p, d_b.p, n, h_v, kMaxT, nullptr);
    std::printf("  alpha and beta, %d tokens:\n", kMaxT);
    int bad = within("gdn_ab_multi: gate vs float64", rel_l1(want_g, d_g.get()), kTol);
    bad += within("gdn_ab_multi: beta vs float64", rel_l1(want_b, d_b.get()), kTol);
    for (int t = 0; t < kMaxT; ++t)
        kn::gdn_ab_multi(d_x.p + (size_t) t * n, d_wa.p, d_wb.p, d_dt.p, d_sa.p, d_g1.p + (size_t) t * h_v,
                         d_b1.p + (size_t) t * h_v, n, h_v, 1, nullptr);
    const std::vector<float> g1 = d_g1.get(), b1 = d_b1.get();
    int wbad = 0;
    for (int T = 1; T <= kMaxT; ++T) {
        kn::gdn_ab_multi(d_x.p, d_wa.p, d_wb.p, d_dt.p, d_sa.p, d_g.p, d_b.p, n, h_v, T, nullptr);
        const std::string at = "T=" + std::to_string(T) + ": gdn_ab_multi's ";
        wbad += differs(at + "gate", d_g.get(), g1, (size_t) h_v, 0, T) +
                differs(at + "beta", d_b.get(), b1, (size_t) h_v, 0, T);
    }
    std::printf("  %-50s %s (%d cases)\n", "gdn_ab_multi's columns == one column", wbad ? "*** NO ***" : "bitwise",
                kMaxT);
    return bad + wbad;
}

// ---- the recurrence and its output norm

/// One token of the recurrence in float64 on the reference's layout (S, S, h_v) = (i, j, h): o = S^T q per value head
/// (before the 1/sqrt(S) scale).  The rival readings: `interleave` pairs value head h with q/k head h / (h_v / h_k),
/// `decay_after` decays the state after the rank-1 update.
std::vector<double> ref_step(std::vector<double>& state, const float* q, const float* k, const float* v,
                             const float* gate, const float* beta, const Geo& g, bool interleave = false,
                             bool decay_after = false) {
    const int h_v = g.h_v;
    auto at = [&](int i, int j, int h) -> double& { return state[((size_t) i * S + j) * h_v + h]; };
    std::vector<double> o((size_t) h_v * S);
    for (int h = 0; h < h_v; ++h) {
        const int src = interleave ? h / (h_v / g.h_k) : h % g.h_k;
        const float* kh = k + (size_t) src * S;
        const float* qh = q + (size_t) src * S;
        const double dec = std::exp((double) gate[h]), b = beta[h];
        for (int j = 0; j < S; ++j) {
            if (!decay_after)
                for (int i = 0; i < S; ++i) at(i, j, h) *= dec;
            double sk = 0;
            for (int i = 0; i < S; ++i) sk += at(i, j, h) * kh[i];
            const double d = ((double) v[(size_t) h * S + j] - sk) * b;
            for (int i = 0; i < S; ++i) at(i, j, h) += kh[i] * d;
            if (decay_after)
                for (int i = 0; i < S; ++i) at(i, j, h) *= dec;
            double dot = 0;
            for (int i = 0; i < S; ++i) dot += at(i, j, h) * qh[i];
            o[(size_t) h * S + j] = dot;
        }
    }
    return o;
}

/// The output norm in float64 per value head: y = o' / sqrt(mean(o'^2) + eps) * gamma * gate(z), o' = o / sqrt(S);
/// the gate SiLU(z) with `silu`, else sigmoid(z)
std::vector<double> ref_out_norm(const std::vector<double>& o, const float* z, const std::vector<float>& gamma, int h_v,
                                 bool silu) {
    std::vector<double> y(o.size());
    const double scale = 1.0 / std::sqrt((double) S);
    for (int h = 0; h < h_v; ++h) {
        double ss = 0;
        for (int j = 0; j < S; ++j) ss += (o[(size_t) h * S + j] * scale) * (o[(size_t) h * S + j] * scale);
        const double inv = 1.0 / std::sqrt(ss / S + kEps);
        for (int j = 0; j < S; ++j) {
            const double zz = z[(size_t) h * S + j], sg = 1.0 / (1.0 + std::exp(-zz));
            y[(size_t) h * S + j] = o[(size_t) h * S + j] * scale * inv * gamma[(size_t) j] * (silu ? zz * sg : sg);
        }
    }
    return y;
}

/// a window's inputs to the recurrence: h (T, C) as q | k | v a token (q and k L2-normalized a head, as the conv
/// leaves them), gate and beta (T, h_v), z (T, h_v * S), the norm's gamma (S)
struct StepInputs {
    std::vector<float> h, gate, beta, z, gamma;
};

/// The decay deep, as the model's (ssm_a < 0, softplus > 0): exp(gate) in (0.0025, 0.135].  The decay-order trap
/// differs by k (x) (beta v (1 - exp(gate))), so it shows only where the decay is far from 1 and beta far from 0.
StepInputs step_inputs(const Geo& g, int T, std::mt19937& rng) {
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    StepInputs in;
    in.h.resize((size_t) T * g.C());
    for (auto& v : in.h) v = gauss(rng);
    for (int t = 0; t < T; ++t)
        for (int hd = 0; hd < 2 * g.h_k; ++hd) {   // q's heads, then k's
            float* p = in.h.data() + (size_t) t * g.C() + (size_t) hd * S;
            double ss = 0;
            for (int j = 0; j < S; ++j) ss += (double) p[j] * p[j];
            for (int j = 0; j < S; ++j) p[j] = (float) (p[j] / std::sqrt(ss));
        }
    in.gate.resize((size_t) T * g.h_v);
    in.beta.resize(in.gate.size());
    for (auto& v : in.gate) v = -(2.0f + 4.0f * uni(rng));
    for (auto& v : in.beta) v = uni(rng);
    in.z.resize((size_t) T * g.vd());
    for (auto& v : in.z) v = gauss(rng);
    in.gamma.resize((size_t) S);
    for (auto& v : in.gamma) v = 1.0f + 0.1f * gauss(rng);
    return in;
}

/// the float64 reference over a window's first n tokens from `state` (advanced): each token's y, (n, h_v * S)
std::vector<double> ref_window(std::vector<double>& state, const StepInputs& in, const Geo& g, int n, bool silu) {
    std::vector<double> y;
    for (int t = 0; t < n; ++t) {
        const float* ht = in.h.data() + (size_t) t * g.C();
        const std::vector<double> o =
            ref_step(state, ht, ht + g.qk(), ht + 2 * g.qk(), in.gate.data() + (size_t) t * g.h_v,
                     in.beta.data() + (size_t) t * g.h_v, g);
        const std::vector<double> yt = ref_out_norm(o, in.z.data() + (size_t) t * g.vd(), in.gamma, g.h_v, silu);
        y.insert(y.end(), yt.begin(), yt.end());
    }
    return y;
}

/// the reference's state (S, S, h_v) as the kernels hold it, (S, h_v, S)
std::vector<float> kernel_layout(const std::vector<double>& ref, int h_v) {
    std::vector<float> k(ref.size());
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j)
            for (int h = 0; h < h_v; ++h)
                k[((size_t) i * h_v + h) * S + j] = (float) ref[((size_t) i * S + j) * h_v + h];
    return k;
}

/// a kernel's state against the reference's, read through the declared layout: the relative L1
double state_rel(const std::vector<double>& ref, const std::vector<float>& got, int h_v) {
    std::vector<double> mapped(ref.size());
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j)
            for (int h = 0; h < h_v; ++h) mapped[((size_t) i * S + j) * h_v + h] = got[((size_t) i * h_v + h) * S + j];
    return rel_l1(ref, mapped);
}

/// the recurrence and its norm against float64 at one token and at a window's: each rival reading first (on the first
/// token's y), then the window kernels' forms (verify, commit, the commit's replay) and fused_gdn_seq with either gate;
/// a zero state with gate = beta = 0 stays zero: the failures
int check_step(const Geo& g, std::mt19937& rng) {
    const int C = g.C(), qk = g.qk();
    const StepInputs in = step_inputs(g, kMaxT, rng);
    // the state encodes its coordinates: reading (i, j, h) where the buffer holds (i, h, j) gives another number
    std::vector<double> st0((size_t) S * S * g.h_v);
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j)
            for (int h = 0; h < g.h_v; ++h) st0[((size_t) i * S + j) * g.h_v + h] = 0.001 * (i + 2 * j + 3 * h) - 1.0;
    const std::vector<float> st0_k = kernel_layout(st0, g.h_v);
    std::printf("  the recurrence and its norm:\n");
    int bad = 0;
    {
        const float *q = in.h.data(), *k = q + qk, *v = k + qk;
        std::vector<double> a = st0, b = st0, c = st0;
        const std::vector<double> o = ref_step(a, q, k, v, in.gate.data(), in.beta.data(), g);
        const std::vector<double> y = ref_out_norm(o, in.z.data(), in.gamma, g.h_v, false);
        auto y_of = [&](const std::vector<double>& oo, bool silu) {
            return ref_out_norm(oo, in.z.data(), in.gamma, g.h_v, silu);
        };
        bad += apart("head pairing: h % h_k, not interleaved",
                     rel_l1(y, y_of(ref_step(b, q, k, v, in.gate.data(), in.beta.data(), g, true), false)));
        bad += apart("the decay before the update, not after",
                     rel_l1(y, y_of(ref_step(c, q, k, v, in.gate.data(), in.beta.data(), g, false, true), false)));
        bad += apart("output gate: sigmoid, not SiLU", rel_l1(y, y_of(o, true)));
    }
    DevBuf<float> d_h(in.h), d_gate(in.gate), d_beta(in.beta), d_z(in.z), d_gamma(in.gamma), d_st(st0_k);
    DevBuf<float> d_y((size_t) kMaxT * g.vd());
    for (const int T : {1, kMaxT}) {
        DevBuf<int32_t> d_n(std::vector<int32_t>{T});
        const std::string at = std::to_string(T) + (T == 1 ? " token: " : " tokens: ");
        for (const bool silu : {false, true}) {
            std::vector<double> st = st0;
            std::vector<double> want = ref_window(st, in, g, T, silu);
            auto y_rel = [&] {
                std::vector<float> got = d_y.get();
                got.resize(want.size());
                return rel_l1(want, got);
            };
            if (!silu) {   // the window kernels: Flash-Next's gate
                kn::gdn_step_norm_multi(d_st.p, d_h.p, C, d_gate.p, d_beta.p, d_z.p, d_gamma.p, kEps, d_y.p, g.h_k,
                                        g.h_v, T, nullptr, nullptr);
                bad += within(at + "gdn_step_norm_multi (verify): y", y_rel(), kTol);
                bad += differs(at + "gdn_step_norm_multi (verify)'s state (left as it was)", d_st.get(), st0_k);
                kn::gdn_step_norm_multi(d_st.p, d_h.p, C, d_gate.p, d_beta.p, d_z.p, d_gamma.p, kEps, d_y.p, g.h_k,
                                        g.h_v, T, d_n.p, nullptr);
                bad += within(at + "gdn_step_norm_multi (commit): y", y_rel(), kTol);
                bad += within(at + "gdn_step_norm_multi (commit): the state", state_rel(st, d_st.get(), g.h_v), kTol);
                d_st.put(st0_k);
                kn::gdn_step_commit(d_st.p, d_h.p, C, d_gate.p, d_beta.p, g.h_k, g.h_v, T, d_n.p, nullptr);
                bad += within(at + "gdn_step_commit: the state", state_rel(st, d_st.get(), g.h_v), kTol);
                d_st.put(st0_k);
            }
            kn::fused_gdn_seq(d_st.p, d_h.p, d_h.p + qk, d_h.p + 2 * qk, C, d_gate.p, d_beta.p, d_z.p, d_gamma.p, kEps,
                              d_y.p, g.h_k, g.h_v, T, true, silu, nullptr);
            const std::string seq = at + "fused_gdn_seq (" + (silu ? "SiLU" : "sigmoid") + "): ";
            bad += within(seq + "y", y_rel(), kTol);
            bad += within(seq + "the state", state_rel(st, d_st.get(), g.h_v), kTol);
            d_st.put(st0_k);
        }
    }
    // gate = beta = 0 from a zero state leaves it zero: an invariant no layout can fake
    const std::vector<float> zero(st0_k.size(), 0.0f), z_gb((size_t) kMaxT * g.h_v, 0.0f);
    d_st.put(zero);
    d_gate.put(z_gb);
    d_beta.put(z_gb);
    DevBuf<int32_t> d_n(std::vector<int32_t>{kMaxT});
    kn::gdn_step_commit(d_st.p, d_h.p, C, d_gate.p, d_beta.p, g.h_k, g.h_v, kMaxT, d_n.p, nullptr);
    bad += differs("gate = beta = 0 from a zero state: the state", d_st.get(), zero);
    return bad;
}

/// gdn_step_norm_multi's windows of T tokens (verify, from t_out_begin, commit, a commit of fewer) and gdn_step_commit
/// against T one-token windows in turn, each committing its token (decode steps); fused_gdn_seq's T tokens in one
/// launch against a launch a token, with either gate, and its sigmoid gate against the one-token windows; bitwise: the
/// failures
int step_windows(const Geo& g, std::mt19937& rng) {
    const int C = g.C(), qk = g.qk(), vd = g.vd();
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> st0((size_t) S * g.h_v * S);
    int bad = 0, cases = 0;
    for (int T = 1; T <= kMaxT; ++T) {
        const StepInputs in = step_inputs(g, T, rng);
        for (auto& v : st0) v = 0.1f * gauss(rng);
        DevBuf<float> d_h(in.h), d_gate(in.gate), d_beta(in.beta), d_z(in.z), d_gamma(in.gamma), d_st(st0);
        DevBuf<float> d_y((size_t) T * vd), d_y1((size_t) T * vd);
        DevBuf<int32_t> d_one(std::vector<int32_t>{1});
        std::vector<std::vector<float>> st_at = {st0};   // the state after each one-token window
        for (int t = 0; t < T; ++t) {
            kn::gdn_step_norm_multi(d_st.p, d_h.p + (size_t) t * C, C, d_gate.p + (size_t) t * g.h_v,
                                    d_beta.p + (size_t) t * g.h_v, d_z.p + (size_t) t * vd, d_gamma.p, kEps,
                                    d_y1.p + (size_t) t * vd, g.h_k, g.h_v, 1, d_one.p, nullptr);
            st_at.push_back(d_st.get());
        }
        const std::vector<float> y1 = d_y1.get();
        const std::string at = "T=" + std::to_string(T) + ": ";
        struct Case {
            const char* name;
            int n_keep;   // -1: the verify half
            int tb;       // t_out_begin
        };
        std::vector<Case> forms = {{"verify", -1, 0},
                                   {"verify from t_out_begin", -1, T / 2},
                                   {"commit", T, 0},
                                   {"commit from t_out_begin", T, T / 2},
                                   {"commit, the state alone", T, T}};
        if (T > 1) forms.push_back({"commit of T - 1", T - 1, T - 1});
        for (const Case& f : forms) {
            const int n = f.n_keep < 0 ? T : f.n_keep;
            DevBuf<int32_t> d_n(std::vector<int32_t>{n});
            d_st.put(st0);
            check(cudaMemset(d_y.p, 0, (size_t) T * vd * sizeof(float)), "memset");
            kn::gdn_step_norm_multi(d_st.p, d_h.p, C, d_gate.p, d_beta.p, d_z.p, d_gamma.p, kEps, d_y.p, g.h_k, g.h_v,
                                    T, f.n_keep < 0 ? nullptr : d_n.p, nullptr, f.tb);
            const std::string what = at + "gdn_step_norm_multi " + f.name;
            bad += differs(what + ": y", d_y.get(), y1, (size_t) vd, f.tb, n);
            bad += differs(what + ": the state", d_st.get(), f.n_keep < 0 ? st0 : st_at[(size_t) n]);
            ++cases;
            if (f.n_keep < 0) continue;
            d_st.put(st0);
            kn::gdn_step_commit(d_st.p, d_h.p, C, d_gate.p, d_beta.p, g.h_k, g.h_v, T, d_n.p, nullptr);
            bad += differs(at + "gdn_step_commit of " + std::to_string(n), d_st.get(), st_at[(size_t) n]);
            ++cases;
        }
        for (const bool silu : {false, true}) {
            const std::string seq = at + "fused_gdn_seq (" + (silu ? "SiLU" : "sigmoid") + ")";
            d_st.put(st0);
            for (int t = 0; t < T; ++t) {
                const float* ht = d_h.p + (size_t) t * C;
                kn::fused_gdn_seq(d_st.p, ht, ht + qk, ht + 2 * qk, C, d_gate.p + (size_t) t * g.h_v,
                                  d_beta.p + (size_t) t * g.h_v, d_z.p + (size_t) t * vd, d_gamma.p, kEps,
                                  d_y.p + (size_t) t * vd, g.h_k, g.h_v, 1, true, silu, nullptr);
            }
            const std::vector<float> ys = d_y.get(), ss = d_st.get();
            d_st.put(st0);
            kn::fused_gdn_seq(d_st.p, d_h.p, d_h.p + qk, d_h.p + 2 * qk, C, d_gate.p, d_beta.p, d_z.p, d_gamma.p, kEps,
                              d_y.p, g.h_k, g.h_v, T, true, silu, nullptr);
            bad += differs(seq + ": y", d_y.get(), ys) + differs(seq + ": the state", d_st.get(), ss);
            ++cases;
            if (silu) continue;
            bad += differs(seq + " vs the windows: y", ys, y1) +
                   differs(seq + " vs the windows: the state", ss, st_at.back());
            ++cases;
        }
    }
    std::printf("  %-50s %s (%d cases)\n", "the recurrence's windows == one-token windows",
                bad ? "*** NO ***" : "bitwise", cases);
    return bad;
}

/// every check at a compiled shape's widths: the failures
int run(const lamina::core::ModelGeometry& mg, unsigned seed) {
    const Geo g{(int) mg.ssm_k_heads, (int) mg.ssm_v_heads, (int) mg.n_embd};
    std::printf("\n== %d value heads, n_embd %d ==\n", g.h_v, g.n_embd);
    std::mt19937 rng(seed);
    int bad = check_conv(g, rng);   // one after another: the checks draw from one generator
    bad += conv_windows(g, rng);
    bad += check_ab(g, rng);
    bad += check_step(g, rng);
    bad += step_windows(g, rng);
    return bad;
}

}   // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else {
            std::fprintf(stderr, "usage: gdn_parity [--selftest]\n");
            return 2;
        }
    }
    int bad = 0;
    for (int shape = 0; shape < lamina::core::kShapeCount; ++shape)
        bad += run(lamina::core::kCompiledShapes[shape], 2024u + (unsigned) shape);
    std::printf("\ngdn: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("gdn_parity OK\n");
    return 0;
}
