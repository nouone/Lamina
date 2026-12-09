// tests/kernels/gr_parity.cpp - the hyper-connection read and write the engine runs, the verify windows' fused read
// (kernels/fused_gr.hpp) and gr_write (kernels/gr.hpp), against a float64 host reference at each compiled shape.
//
// The hyper-connection has details a prose reading gets wrong, and every one of them is a reading that has the RIGHT
// SHAPES and produces a PLAUSIBLE number.  So each is computed here the wrong way round and required to differ
// materially BEFORE the kernel is judged against the right one.  A test that only does the second half passes against
// either reading:
//
//   1. PER-STREAM RMSNorm.  The source comment reads ambiguously; the code reduces over ne[0] = n_embd, i.e. one RMS
//      per stream.  The rival reading is one RMS over the whole hc*n_embd stack.
//   2. `/ hc` INSIDE the silu: `lo = silu(proj / hc)`.  Moving it outside is a one-line change that keeps every shape.
//   3. SiLU on `lo` and SIGMOID on the gate, a few lines apart in the same function.  Swapping them is the obvious
//      slip, and both are monotone saturating functions so the magnitudes stay comparable.
//   4. `mean` over the stream axis, not `sum`.  A factor of hc = 4, which is exactly the kind of error that looks like
//      a scale problem rather than a structural one.
//   5. FP32 activations: the BF16 weights multiply xn and lo unrounded (llama.cpp's CUDA single-token MMVF), not
//      rounded to BF16 (its CPU backend and some batched paths).
//   6. The weights' orientation: both as the file stores them; transposed copies through the same kernel must give
//      another answer.
//   7. `gr_write`'s `2*sigmoid`, which centres the gate on 1 so a ZERO injection is a plain residual add.  Asserted as
//      a property, not as a value, because that is what the source comment claims.
//
// The read's element-wise float64 bounds (its 8-bit projections, the folded write, the gates' average, the estimate)
// are verify_parity's; here its window: 8 tokens bitwise 8 one-token reads, inside a graph replayed on changed inputs.
//
//     gr_parity [--selftest]   the checks
//     gr_parity --bench        the fused read timed at each compiled shape
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/gr.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace kn = lamina::kernels;
using kn::bf16_from_f32;

constexpr float kEps = 1e-6f;
constexpr double kApart = 0.05;      // a rival reading differs from the right one by more (relative L1)
constexpr double kSumApart = 0.50;   // the sum over the streams: hc times the mean
// the read against float64 (relative L1): float32 sums of BF16 products, __expf; it measures up to 2.3e-7
constexpr double kTol = 1e-5;
// FP32 activations against BF16-rounded ones: apart by more than the bound, by this factor
constexpr double kPrecisionMargin = 10.0;
// gr_write against float64, |error| over the sum of the terms' magnitudes (`R + block_out * w` cancels where the two
// are close, and |want - got| / |want| would report the condition number instead of the arithmetic)
constexpr double kWriteTol = 1e-6;

/// a BF16 value as float
float bf16_round(float f) { return kn::f32_from_bf16(bf16_from_f32(f)); }

/// a compiled shape's hyper-connection widths
struct Hc {
    int n_embd = 0, hc = 0, hc_lr = 0;
    int dim() const { return hc * n_embd; }
};

struct Opts {
    bool per_stream_norm = true;     ///< false: one RMS over the whole stack (WRONG)
    bool scale_inside_silu = true;   ///< false: silu(proj)/hc instead of silu(proj/hc) (WRONG)
    bool sigmoid_on_gate = true;     ///< false: silu on the gate and sigmoid on lo (WRONG)
    bool mean_over_streams = true;   ///< false: sum over streams instead of mean (WRONG)
    bool round_activation = false;   ///< true: xn and lo rounded to BF16 before the projections (WRONG)
};

double silu(double x) { return x / (1.0 + std::exp(-x)); }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double maybe_bf16(double x, bool round) { return round ? (double) bf16_round((float) x) : x; }

/// The read of one token's R (hc, n_embd) in float64, with switches for the rival readings: mixed (n_embd) and inject
/// (hc).  w_down (hc_lr, hc*n_embd), w_up (hc*n_embd, hc_lr) and w_inject (hc, hc*n_embd) row-major, the file's
/// orientation; their BF16 values as float.
void reference(const std::vector<float>& R, const std::vector<float>& w_norm, const std::vector<float>& w_down,
               const std::vector<float>& w_up, const std::vector<float>& w_inject, const Hc& s, const Opts& o,
               std::vector<double>& mixed, std::vector<double>& inject) {
    const int N = s.n_embd, HC = s.hc, LR = s.hc_lr, D = s.dim();
    std::vector<double> xn((size_t) D), act((size_t) D);
    const int norm_rows = o.per_stream_norm ? HC : 1, norm_width = D / norm_rows;
    for (int r = 0; r < norm_rows; ++r) {
        double ss = 0;
        for (int j = 0; j < norm_width; ++j)
            ss += (double) R[(size_t) r * norm_width + j] * R[(size_t) r * norm_width + j];
        const double rs = 1.0 / std::sqrt(ss / norm_width + kEps);
        for (int j = 0; j < norm_width; ++j) {
            const size_t i = (size_t) r * norm_width + j;
            xn[i] = R[i] * rs * w_norm[i];
            act[i] = maybe_bf16(xn[i], o.round_activation);
        }
    }
    std::vector<double> lo((size_t) LR);
    for (int k = 0; k < LR; ++k) {
        double p = 0;
        for (int i = 0; i < D; ++i) p += act[(size_t) i] * w_down[(size_t) k * D + i];
        const double v = o.scale_inside_silu ? p / HC : p;
        const double f = o.sigmoid_on_gate ? silu(v) : sigmoid(v);
        lo[(size_t) k] = maybe_bf16(o.scale_inside_silu ? f : f / HC, o.round_activation);
    }
    mixed.assign((size_t) N, 0.0);
    for (int c = 0; c < HC; ++c)
        for (int d = 0; d < N; ++d) {
            const size_t i = (size_t) c * N + d;
            double gate = 0;
            for (int k = 0; k < LR; ++k) gate += lo[(size_t) k] * w_up[i * LR + k];
            mixed[(size_t) d] += xn[i] * (o.sigmoid_on_gate ? sigmoid(gate) : silu(gate));
        }
    if (o.mean_over_streams)
        for (auto& m : mixed) m /= HC;
    inject.assign((size_t) HC, 0.0);
    for (int c = 0; c < HC; ++c)
        for (int i = 0; i < D; ++i) inject[(size_t) c] += act[(size_t) i] * w_inject[(size_t) c * D + i];
}

/// Relative error against the magnitude of the TERMS, not of the result: for a sum, the denominator is the sum of the
/// term magnitudes.
double rel_terms(double want, double got, double term_a, double term_b) {
    const double den = std::fabs(term_a) + std::fabs(term_b);
    return std::fabs(want - got) / (den > 1e-30 ? den : 1e-30);
}

/// a rival reading's distance from the right one, shown and judged above `floor`: 1 when it is not
int apart(const char* what, double rel, double floor) {
    const bool ok = rel > floor;
    std::printf("  %-44s %s (%.4f%% apart, floor %.4f%%)\n", what, ok ? "observable" : "*** NOT OBSERVABLE ***",
                rel * 100, floor * 100);
    return ok ? 0 : 1;
}

/// a kernel's distance from the float64 reference, shown and judged within `tol`: 1 when it is over
int within(const char* what, double rel, double tol) {
    const bool ok = rel <= tol;
    std::printf("  %-44s rel %.2e%s\n", what, rel, ok ? "" : "  *** over the bound ***");
    return ok ? 0 : 1;
}

/// one token's read (no folded write) through fused_gr_read_multi: mixed, and inject_out when w_inject is given
void fused_read(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
                const uint16_t* w_inject, const Hc& s, int shape, float* scratch, float* mixed, float* inject_out) {
    DevBuf<float> lo((size_t) s.hc_lr), rs((size_t) s.hc);
    kn::FusedGrArgs a;
    a.R = R;
    a.R_out = const_cast<float*>(R);   // not written: no folded write
    a.w_norm = w_norm;
    a.w_down = w_down;
    a.w_up = w_up;
    a.w_inject = w_inject;
    a.eps = kEps;
    a.lo = lo.p;
    a.rs = rs.p;
    a.inject_out = inject_out;
    a.mixed = mixed;
    kn::fused_gr_read_multi(&a, 1, scratch, nullptr, shape);
    check(cudaDeviceSynchronize(), "fused read");
}

int fused_multi_lds_parity(const float* d_norm, const uint16_t* d_down, const uint16_t* d_up, const uint16_t* d_inject,
                           float eps, int shape) {
    using namespace lamina::kernels;
    const lamina::core::ModelGeometry& g = lamina::core::kCompiledShapes[shape];
    const int N = (int) g.n_embd, HC = (int) g.hc, LR = (int) g.hc_lr, D = N * HC;
    constexpr int T = kFusedGrMaxT;
    std::mt19937 rng(0x6f8a);
    std::normal_distribution<float> normal(0.0f, 0.3f);
    std::vector<float> r((size_t) T * D), bo((size_t) T * N), inj((size_t) T * HC);
    for (auto& x : r) x = normal(rng);
    for (auto& x : bo) x = normal(rng);
    for (auto& x : inj) x = normal(rng);

    float *d_r = nullptr, *d_r_out = nullptr, *d_bo = nullptr, *d_inj = nullptr;
    float *d_lo = nullptr, *d_rs = nullptr, *d_inj_out = nullptr, *d_mixed = nullptr, *d_xn = nullptr;
    check(cudaMalloc(&d_r, r.size() * sizeof(float)), "multi R");
    check(cudaMalloc(&d_r_out, r.size() * sizeof(float)), "multi R_out");
    check(cudaMalloc(&d_bo, bo.size() * sizeof(float)), "multi bo");
    check(cudaMalloc(&d_inj, inj.size() * sizeof(float)), "multi inj");
    check(cudaMalloc(&d_lo, (size_t) T * LR * sizeof(float)), "multi lo");
    check(cudaMalloc(&d_rs, (size_t) T * HC * sizeof(float)), "multi rs");
    check(cudaMalloc(&d_inj_out, (size_t) T * HC * sizeof(float)), "multi injection");
    check(cudaMalloc(&d_mixed, (size_t) T * N * sizeof(float)), "multi mixed");
    check(cudaMalloc(&d_xn, (size_t) T * D * sizeof(float)), "multi xn");
    // the reads' scratch (fused_gr_scratch_bytes, which fits in it): zero before the first read, as its contract asks
    // and a new allocation does not promise
    check(cudaMemset(d_xn, 0, (size_t) T * D * sizeof(float)), "multi scratch");
    check(cudaMemcpy(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice), "multi copy R");
    check(cudaMemcpy(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice), "multi copy bo");
    check(cudaMemcpy(d_inj, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice), "multi copy inj");

    std::vector<FusedGrArgs> args(T);
    for (int t = 0; t < T; ++t) {
        auto& a = args[t];
        a.R = d_r + (size_t) t * D;
        a.R_out = d_r_out + (size_t) t * D;
        a.apply = true;
        a.bo_prev = d_bo + (size_t) t * N;
        a.inj_prev = d_inj + (size_t) t * HC;
        a.w_norm = d_norm;
        a.w_down = d_down;
        a.w_up = d_up;
        a.w_inject = d_inject;
        a.eps = eps;
        a.lo = d_lo + (size_t) t * LR;
        a.rs = d_rs + (size_t) t * HC;
        a.inject_out = d_inj_out + (size_t) t * HC;
        a.mixed = d_mixed + (size_t) t * N;
    }

    struct Snapshot {
        std::vector<float> r_out, lo, rs, inject, mixed;
    };
    auto snapshot = [&]() {
        Snapshot s;
        s.r_out.resize((size_t) T * D);
        s.lo.resize((size_t) T * LR);
        s.rs.resize((size_t) T * HC);
        s.inject.resize((size_t) T * HC);
        s.mixed.resize((size_t) T * N);
        check(cudaMemcpy(s.r_out.data(), d_r_out, s.r_out.size() * sizeof(float), cudaMemcpyDeviceToHost),
              "multi read R_out");
        check(cudaMemcpy(s.lo.data(), d_lo, s.lo.size() * sizeof(float), cudaMemcpyDeviceToHost), "multi read lo");
        check(cudaMemcpy(s.rs.data(), d_rs, s.rs.size() * sizeof(float), cudaMemcpyDeviceToHost), "multi read rs");
        check(cudaMemcpy(s.inject.data(), d_inj_out, s.inject.size() * sizeof(float), cudaMemcpyDeviceToHost),
              "multi read inject");
        check(cudaMemcpy(s.mixed.data(), d_mixed, s.mixed.size() * sizeof(float), cudaMemcpyDeviceToHost),
              "multi read mixed");
        return s;
    };
    auto same = [](const Snapshot& a, const Snapshot& b) {
        auto eq = [](const std::vector<float>& x, const std::vector<float>& y) {
            return std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
        };
        return eq(a.r_out, b.r_out) && eq(a.lo, b.lo) && eq(a.rs, b.rs) && eq(a.inject, b.inject) &&
               eq(a.mixed, b.mixed);
    };

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "multi stream");
    // the uploads above (and the caller's weights) run on the legacy
    // stream, which the non-blocking `stream` does not wait for
    check(cudaDeviceSynchronize(), "multi setup");
    // Max T: the kernel's largest dynamic shared-memory request, 8 * 1280 * sizeof(float) = 40 KiB.
    fused_gr_read_multi(args.data(), T, d_xn, stream, shape);
    check(cudaStreamSynchronize(stream), "multi max-T sync");
    const Snapshot multi = snapshot();
    for (int t = 0; t < T; ++t) fused_gr_read_multi(&args[t], 1, d_xn, stream, shape);
    check(cudaStreamSynchronize(stream), "single reference sync");
    const Snapshot single = snapshot();
    int bad = 0;
    if (!same(multi, single)) {
        std::printf("  fused GR multi max-T differs from single-token calls\n");
        ++bad;
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "multi graph begin");
    fused_gr_read_multi(args.data(), T, d_xn, stream, shape);
    check(cudaStreamEndCapture(stream, &graph), "multi graph end");
    check(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "multi graph instantiate");
    check(cudaGraphLaunch(graph_exec, stream), "multi graph initial replay");
    check(cudaStreamSynchronize(stream), "multi graph initial sync");
    const Snapshot captured = snapshot();
    if (!same(multi, captured)) {
        std::printf("  fused GR multi captured graph differs from direct max-T call\n");
        ++bad;
    }

    // Reuse the same captured pointers with new payloads; then independently run the single-token path again.
    for (size_t i = 0; i < r.size(); ++i) r[i] = -0.7f * r[i] + 0.001f * (float) (i % 17);
    for (size_t i = 0; i < bo.size(); ++i) bo[i] = -0.4f * bo[i] + 0.02f;
    for (size_t i = 0; i < inj.size(); ++i) inj[i] += 0.3f;
    check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "multi replay R");
    check(cudaMemcpyAsync(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
          "multi replay bo");
    check(cudaMemcpyAsync(d_inj, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
          "multi replay inj");
    check(cudaGraphLaunch(graph_exec, stream), "multi graph changed replay");
    check(cudaStreamSynchronize(stream), "multi graph changed sync");
    const Snapshot replay = snapshot();
    if (std::memcmp(multi.mixed.data(), replay.mixed.data(), multi.mixed.size() * sizeof(float)) == 0) {
        std::printf("  fused GR graph replay ignored changed inputs\n");
        ++bad;
    }
    for (int t = 0; t < T; ++t) fused_gr_read_multi(&args[t], 1, d_xn, stream, shape);
    check(cudaStreamSynchronize(stream), "changed single reference sync");
    if (!same(replay, snapshot())) {
        std::printf("  fused GR changed graph replay differs from single-token calls\n");
        ++bad;
    }

    std::printf("  fused GR multi max-T=8 LDS launch and changing graph replay (n_embd %d) %s\n", N,
                bad == 0 ? "pass" : "FAIL");
    check(cudaGraphExecDestroy(graph_exec), "multi graph exec destroy");
    check(cudaGraphDestroy(graph), "multi graph destroy");
    check(cudaStreamDestroy(stream), "multi stream destroy");
    check(cudaFree(d_xn), "free multi xn");
    check(cudaFree(d_mixed), "free multi mixed");
    check(cudaFree(d_inj_out), "free multi injection");
    check(cudaFree(d_rs), "free multi rs");
    check(cudaFree(d_lo), "free multi lo");
    check(cudaFree(d_inj), "free multi inj");
    check(cudaFree(d_bo), "free multi bo");
    check(cudaFree(d_r_out), "free multi R_out");
    check(cudaFree(d_r), "free multi R");
    return bad;
}

// --bench: the fused read's microseconds a call at compiled shape `shape`, 1, 2, 4 and 8 tokens with the previous
// half's write folded in, BF16 and 8-bit weights, in a CUDA graph of 50 calls each after an L2 flush (a 128 MiB memset,
// its own time subtracted): the weights come from VRAM, as between the engine's layers
void bench_fused(int shape) {
    using namespace lamina::kernels;
    const lamina::core::ModelGeometry& g = lamina::core::kCompiledShapes[shape];
    const int N = (int) g.n_embd, HC = (int) g.hc, LR = (int) g.hc_lr, D = N * HC, T = kFusedGrMaxT, reps = 50;
    const size_t flush_bytes = (size_t) 128 << 20;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    auto upload = [](const auto& h) {
        using V = typename std::decay_t<decltype(h)>::value_type;
        V* d = nullptr;
        check(cudaMalloc(&d, h.size() * sizeof(V)), "bench alloc");
        check(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice), "bench upload");
        return d;
    };
    std::vector<float> r((size_t) T * D), bo((size_t) T * N), inj((size_t) T * HC), wn((size_t) D);
    for (auto* v : {&r, &bo, &inj, &wn})
        for (auto& x : *v) x = nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D), sd(wd.size() / 32),
        su(wu.size() / 32);
    for (auto* v : {&wd, &wu, &wi})
        for (auto& x : *v) x = bf16_from_f32(0.02f * nd(rng));
    for (auto* v : {&sd, &su})
        for (auto& x : *v) x = (uint16_t) 0x1c00;   // f16 2^-8
    std::vector<int8_t> qd(wd.size()), qu(wu.size());
    for (auto* v : {&qd, &qu})
        for (auto& x : *v) x = (int8_t) (int) (rng() % 255 - 127);
    float *d_r = upload(r), *d_bo = upload(bo), *d_inj = upload(inj), *d_wn = upload(wn);
    uint16_t *d_wd = upload(wd), *d_wu = upload(wu), *d_wi = upload(wi), *d_sd = upload(sd), *d_su = upload(su);
    int8_t *d_qd = upload(qd), *d_qu = upload(qu);
    float *d_lo = nullptr, *d_rs = nullptr, *d_io = nullptr, *d_mixed = nullptr, *d_scratch = nullptr;
    check(cudaMalloc(&d_lo, (size_t) T * LR * 4), "bench lo");
    check(cudaMalloc(&d_rs, (size_t) T * HC * 4), "bench rs");
    check(cudaMalloc(&d_io, (size_t) T * HC * 4), "bench inject");
    check(cudaMalloc(&d_mixed, (size_t) T * N * 4), "bench mixed");
    check(cudaMalloc(&d_scratch, fused_gr_scratch_bytes()), "bench scratch");
    check(cudaMemset(d_scratch, 0, fused_gr_scratch_bytes()), "bench scratch");
    void* d_flush = nullptr;
    check(cudaMalloc(&d_flush, flush_bytes), "bench flush");
    cudaStream_t st = nullptr;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "bench stream");
    check(cudaDeviceSynchronize(), "bench setup");
    // microseconds a graph of `reps` flushes, each followed by a read of n tokens when n > 0
    auto time_graph = [&](const FusedGrArgs* a, int n) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "bench capture");
        for (int i = 0; i < reps; ++i) {
            check(cudaMemsetAsync(d_flush, i & 0xff, flush_bytes, st), "bench flush");
            if (n > 0) fused_gr_read_multi(a, n, d_scratch, st, shape);
        }
        check(cudaStreamEndCapture(st, &graph), "bench capture");
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "bench instantiate");
        cudaEvent_t e0, e1;
        check(cudaEventCreate(&e0), "bench event");
        check(cudaEventCreate(&e1), "bench event");
        float best = 1e30f;
        for (int k = 0; k < 5; ++k) {   // the fastest of five, the first a warm-up among them
            check(cudaEventRecord(e0, st), "bench record");
            check(cudaGraphLaunch(exec, st), "bench launch");
            check(cudaEventRecord(e1, st), "bench record");
            check(cudaEventSynchronize(e1), "bench sync");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, e0, e1), "bench time");
            best = std::min(best, ms);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        return 1000.0 * best / reps;
    };
    const double flush_us = time_graph(nullptr, 0);
    for (const bool q8 : {false, true}) {
        std::printf("  n_embd %d, %s:", N, q8 ? "8-bit" : "BF16 ");
        for (const int n : {1, 2, 4, 8}) {
            std::vector<FusedGrArgs> args((size_t) n);
            for (int t = 0; t < n; ++t) {
                FusedGrArgs& a = args[(size_t) t];
                a.R = d_r + (size_t) t * D;
                a.R_out = d_r + (size_t) t * D;
                a.apply = true;
                a.bo_prev = d_bo + (size_t) t * N;
                a.inj_prev = d_inj + (size_t) t * HC;
                a.w_norm = d_wn;
                a.w_down = d_wd;
                a.w_up = d_wu;
                a.w_inject = d_wi;
                if (q8) {
                    a.q_down = d_qd;
                    a.s_down = d_sd;
                    a.q_up = d_qu;
                    a.s_up = d_su;
                }
                a.lo = d_lo + (size_t) t * LR;
                a.rs = d_rs + (size_t) t * HC;
                a.inject_out = d_io + (size_t) t * HC;
                a.mixed = d_mixed + (size_t) t * N;
            }
            std::printf("  %d tok %6.2f us", n, time_graph(args.data(), n) - flush_us);
        }
        std::printf("\n");
    }
    check(cudaStreamDestroy(st), "bench stream");
    for (void* q : {(void*) d_r, (void*) d_bo, (void*) d_inj, (void*) d_wn, (void*) d_wd, (void*) d_wu, (void*) d_wi,
                    (void*) d_sd, (void*) d_su, (void*) d_qd, (void*) d_qu, (void*) d_lo, (void*) d_rs, (void*) d_io,
                    (void*) d_mixed, (void*) d_scratch, d_flush})
        cudaFree(q);
}

/// two results bitwise the same
bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

/// gr_write at a shape's widths on R: a zero injection is a plain residual add, its 2*sigmoid observable, and every
/// stream adds the same block output by its own weight: the failures
int check_write(const Hc& s, const std::vector<float>& R, std::mt19937& rng) {
    const int N = s.n_embd, HC = s.hc, D = s.dim();
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    const kn::GrShapes sh{N, HC};
    std::vector<float> bo((size_t) N), inj((size_t) HC, 0.0f);
    for (auto& x : bo) x = gauss(rng);
    DevBuf<float> d_R(R), d_bo(bo), d_inj(inj), d_out((size_t) D);
    auto write = [&] {
        kn::gr_write(d_R.p, d_bo.p, d_inj.p, sh, d_out.p, nullptr);
        return d_out.get();
    };
    // the worst error of R + block_out x weight(c), with the weights of each stream, over the terms' magnitudes
    auto worst = [&](const std::vector<float>& got, auto weight) {
        double w = 0;
        for (int c = 0; c < HC; ++c)
            for (int d = 0; d < N; ++d) {
                const size_t i = (size_t) c * N + d;
                const double add = (double) bo[(size_t) d] * weight(c);
                w = std::max(w, rel_terms((double) R[i] + add, got[i], R[i], add));
            }
        return w;
    };
    const std::vector<float> plain = write();
    // the rival reading, sigmoid without the 2, halves the update
    std::vector<float> rival((size_t) D);
    for (int c = 0; c < HC; ++c)
        for (int d = 0; d < N; ++d) rival[(size_t) c * N + d] = R[(size_t) c * N + d] + 0.5f * bo[(size_t) d];
    int bad = apart("gr_write's 2*sigmoid, not sigmoid", worst(rival, [](int) { return 1.0; }), kApart);
    bad += within("gr_write, a zero injection: R + block_out", worst(plain, [](int) { return 1.0; }), kWriteTol);
    for (auto& x : inj) x = 3.0f * gauss(rng);
    d_inj.put(inj);
    const std::vector<float> got = write();
    bad += within("gr_write: each stream + block_out x its weight",
                  worst(got, [&](int c) { return 2.0 * sigmoid((double) inj[(size_t) c] / HC); }), kWriteTol);
    return bad;
}

/// the read's rival readings and the read against float64 at compiled shape `shape`, its weights transposed, the final
/// mixer's read (no injection), the read's window (fused_multi_lds_parity), then gr_write: the failures
int check_shape(int shape) {
    const lamina::core::ModelGeometry& g = lamina::core::kCompiledShapes[shape];
    const Hc s{(int) g.n_embd, (int) g.hc, (int) g.hc_lr};
    const int N = s.n_embd, HC = s.hc, LR = s.hc_lr, D = s.dim();
    std::printf("\n== n_embd %d, hc %d, hc_lr %d ==\n", N, HC, LR);
    std::mt19937 rng(99u + (unsigned) shape);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    // BF16-valued weights, what the file holds: float32 weights would make the kernel, which reads 16 bits, differ from
    // the reference by the rounding itself.  Their scales keep proj / hc and the gates' sums near 1, away from the
    // saturated ends of silu and sigmoid, where the readings would agree.
    auto weights = [&](size_t n, double sigma, std::vector<uint16_t>& bits) {
        std::vector<float> v(n);
        bits.resize(n);
        for (size_t i = 0; i < n; ++i) {
            bits[i] = bf16_from_f32((float) (gauss(rng) * sigma));
            v[i] = kn::f32_from_bf16(bits[i]);
        }
        return v;
    };
    std::vector<uint16_t> b_down, b_up, b_inj;
    const std::vector<float> w_down = weights((size_t) LR * D, HC / std::sqrt((double) D), b_down);
    const std::vector<float> w_up = weights((size_t) D * LR, 1.5 / std::sqrt((double) LR), b_up);
    const std::vector<float> w_inj = weights((size_t) HC * D, 1.0 / std::sqrt((double) D), b_inj);
    // STREAM SCALES 1, 4, 16, 64.  Four streams of i.i.d. normal noise have nearly the same RMS by accident, so a
    // whole-stack RMS and a per-stream one would agree within the noise: different magnitudes give "per-stream" its
    // content.  gamma is stored as (1 + w), values near 1: a reader expecting a plain scale is the one this catches.
    std::vector<float> R((size_t) D), w_norm((size_t) D);
    for (int c = 0; c < HC; ++c)
        for (int d = 0; d < N; ++d) R[(size_t) c * N + d] = gauss(rng) * std::pow(4.0f, (float) c);
    for (auto& x : w_norm) x = 1.0f + 0.1f * gauss(rng);

    DevBuf<float> d_R(R), d_norm(w_norm), d_mixed((size_t) N), d_inject((size_t) HC);
    DevBuf<uint16_t> d_down(b_down), d_up(b_up), d_inj(b_inj);
    DevBuf<float> d_scratch(kn::fused_gr_scratch_bytes() / sizeof(float));
    check(cudaMemset(d_scratch.p, 0, kn::fused_gr_scratch_bytes()), "scratch");   // zeroed once, as the read asks

    std::vector<double> want_mixed, want_inject;
    reference(R, w_norm, w_down, w_up, w_inj, s, Opts{}, want_mixed, want_inject);
    Opts whole, outside, swapped, sum, rounded;
    whole.per_stream_norm = false;
    outside.scale_inside_silu = false;
    swapped.sigmoid_on_gate = false;
    sum.mean_over_streams = false;
    rounded.round_activation = true;
    struct Trap {
        const char* name;
        Opts o;
        double floor;
    };
    const Trap traps[] = {
        {"per-stream RMSNorm, not whole-stack", whole, kApart},
        {"/hc inside the silu, not outside", outside, kApart},
        {"SiLU on lo and sigmoid on the gate", swapped, kApart},
        {"the mean over the streams, not the sum", sum, kSumApart},
        {"FP32 activations, not rounded to BF16", rounded, kPrecisionMargin * kTol},
    };
    int bad = 0;
    for (const Trap& t : traps) {
        std::vector<double> m, i;
        reference(R, w_norm, w_down, w_up, w_inj, s, t.o, m, i);
        bad += apart(t.name, rel_l1(want_mixed, m), t.floor);
    }
    fused_read(d_R.p, d_norm.p, d_down.p, d_up.p, d_inj.p, s, shape, d_scratch.p, d_mixed.p, d_inject.p);
    const std::vector<float> got_mixed = d_mixed.get();
    bad += within("the fused read: mixed vs float64", rel_l1(want_mixed, got_mixed), kTol);
    bad += within("the fused read: inject vs float64", rel_l1(want_inject, d_inject.get()), kTol);
    {   // transposed copies of both projections through the same kernel
        std::vector<uint16_t> t_down(b_down.size()), t_up(b_up.size());
        for (int k = 0; k < LR; ++k)
            for (int i = 0; i < D; ++i) t_down[(size_t) i * LR + k] = b_down[(size_t) k * D + i];
        for (int i = 0; i < D; ++i)
            for (int k = 0; k < LR; ++k) t_up[(size_t) k * D + i] = b_up[(size_t) i * LR + k];
        DevBuf<uint16_t> d_tdown(t_down), d_tup(t_up);
        DevBuf<float> d_tmixed((size_t) N);
        fused_read(d_R.p, d_norm.p, d_tdown.p, d_tup.p, d_inj.p, s, shape, d_scratch.p, d_tmixed.p, d_inject.p);
        bad += apart("the weights' orientation (transposed)", rel_l1(want_mixed, d_tmixed.get()), kApart);
    }
    {   // the FINAL mixer has no injection: nothing is written there, and its mixed is a layer read's
        const std::vector<float> sentinel((size_t) HC, -12345.0f);
        d_inject.put(sentinel);
        fused_read(d_R.p, d_norm.p, d_down.p, d_up.p, nullptr, s, shape, d_scratch.p, d_mixed.p, d_inject.p);
        const bool ok = bitwise(d_inject.get(), sentinel) && bitwise(d_mixed.get(), got_mixed);
        std::printf("  %-44s %s\n", "no injection: none written, the same mixed", ok ? "yes" : "*** NO ***");
        bad += ok ? 0 : 1;
    }
    bad += fused_multi_lds_parity(d_norm.p, d_down.p, d_up.p, d_inj.p, kEps, shape);
    bad += check_write(s, R, rng);
    return bad;
}

}   // namespace

int main(int argc, char** argv) {
    bool selftest = false, bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else if (std::string(argv[i]) == "--bench") bench = true;
        else {
            std::fprintf(stderr, "usage: gr_parity [--selftest | --bench]\n");
            return 2;
        }
    }
    if (bench) {
        std::printf("the fused read, a call after an L2 flush (in a CUDA graph):\n");
        for (int shape = 0; shape < lamina::core::kShapeCount; ++shape) bench_fused(shape);
        return 0;
    }
    int bad = 0;
    for (int shape = 0; shape < lamina::core::kShapeCount; ++shape) bad += check_shape(shape);
    std::printf("\ngr: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("gr_parity OK\n");
    return 0;
}
