// tests/kernels/shared_expert_parity.cpp - the shared expert and the MoE combine against float64 host references.
//
// The weights are Q8_0 GGUF blocks (the draft layer's shared expert) driven with the Q8_1 activation the native MMVQ
// takes; the reference rounds the activation and the SwiGLU intermediate to Q8_1 by the same rule, so the two differ
// by evaluation order and the fast-math SiLU alone.  The bound stays loose (1e-2 of the output's scale) because the
// test is for the STRUCTURE, which was once believed wrong in two ways:
//
//   1. SILU ON GATE, not on up.  Both readings have the right shapes, so the test computes the WHOLE reference the
//      wrong way round and requires it to differ materially before comparing the kernel.
//   2. THE SCALAR GATE.  `ffn_gate_inp_shexp` is (n_embd,) and yields ONE value per token, dotted with the F32
//      hidden state: a witness value BF16 cannot hold shows the gate reads it unrounded.
//
// And `native_moe_combine`: the routed outputs router-weighted, the shared output added plain, each rival reading
// computed and required to differ first.
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_moe.hpp"
#include "lamina/kernels/shared_expert.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace K = lamina::kernels;

constexpr int kQ8 = 32;                   // values a Q8_0 / Q8_1 block
constexpr size_t kQ8_0Block = 2 + kQ8;    // fp16 d, then 32 int8
constexpr float kWitness = 1.00390625f;   // 1 + 2^-8: BF16 rounds it to 1
constexpr double kStructureTol = 1e-2;    // of the output's largest magnitude
constexpr double kGateTol = 2e-6;         // the gate alone: one sigmoid, one product
constexpr double kCombineTol = 1e-6;      // k products in FP32 against float64
constexpr double kTrapFloor = 0.5;        // silu on up: orders of magnitude apart, not percent
constexpr double kReadingFloor = 0.05;    // the combine's rival readings

/// Q8_0 rows: `n_out` rows of `n_in` values, each block's scale `d` and its codes from `code`.
template <typename F> std::vector<uint8_t> q8_0_rows(int64_t n_in, int64_t n_out, float d, F code) {
    std::vector<uint8_t> w((size_t) (n_in / kQ8 * n_out) * kQ8_0Block);
    const uint16_t d16 = K::f16_from_f32(d);
    for (size_t b = 0; b < w.size(); b += kQ8_0Block) {
        std::memcpy(&w[b], &d16, 2);
        for (int i = 0; i < kQ8; ++i) w[b + 2 + i] = (uint8_t) (int8_t) code();
    }
    return w;
}

/// A vector rounded to Q8_1 as the CUDA quantizer rounds it: per block d = amax / 127, q = roundf(x / d), d held
/// in fp16.  Returns the codes and each block's fp16 scale as a float.
struct Q8 {
    std::vector<int8_t> q;
    std::vector<double> d;
};
Q8 q8_1(const std::vector<double>& x) {
    Q8 r;
    r.q.resize(x.size());
    for (size_t b = 0; b < x.size(); b += kQ8) {
        float amax = 0.0f;
        for (size_t i = b; i < b + kQ8; ++i) amax = std::max(amax, std::fabs((float) x[i]));
        const float d = amax / 127;
        for (size_t i = b; i < b + kQ8; ++i) r.q[i] = amax == 0.0f ? 0 : (int8_t) std::roundf((float) x[i] / d);
        r.d.push_back((double) K::f32_from_f16(K::f16_from_f32(d)));
    }
    return r;
}

/// One Q8_0 matrix against a Q8_1 vector, in float64 over the exact integer block sums.
std::vector<double> product(const std::vector<uint8_t>& w, const Q8& x, int64_t n_in, int64_t n_out) {
    std::vector<double> y((size_t) n_out, 0.0);
    const int64_t nb = n_in / kQ8;
    for (int64_t o = 0; o < n_out; ++o)
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = w.data() + (size_t) (o * nb + b) * kQ8_0Block;
            uint16_t d16;
            std::memcpy(&d16, blk, 2);
            int64_t s = 0;
            for (int i = 0; i < kQ8; ++i) s += (int64_t) (int8_t) blk[2 + i] * x.q[(size_t) (b * kQ8 + i)];
            y[(size_t) o] += (double) K::f32_from_f16(d16) * x.d[(size_t) b] * (double) s;
        }
    return y;
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }

/// the largest |a - b| over the largest |a|
double scaled_max(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs((double) a[i] - (double) b[i]));
        m = std::max(m, std::fabs((double) a[i]));
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = dev<T>(v.size());
    check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

std::vector<float> download(const float* d, size_t n) {
    std::vector<float> v(n);
    check(cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    return v;
}

/// `ok` reported under `what`; false adds a failure
void verdict(int& bad, bool ok, const char* what, const std::string& detail) {
    std::printf("  %-46s %s (%s)\n", what, ok ? "yes" : "*** NO ***", detail.c_str());
    if (!ok) ++bad;
}

std::string num(const char* label, double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%s %.3e", label, v);
    return b;
}

/// The shared expert's checks; the failures counted into `bad`.
void shared_expert_checks(int& bad, cudaStream_t stream) {
    const int64_t n_embd = 256, n_ff = 64;   // small, so the host reference can be a plain loop
    std::mt19937 rng(77);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // POSITIVE activations, gate codes POSITIVE and up codes NEGATIVE: the gate projection is strongly positive and
    // the up projection strongly negative, where silu(g) * u and silu(u) * g differ by orders of magnitude
    std::vector<float> x((size_t) n_embd);
    for (float& v : x) v = std::fabs(gauss(rng)) + 0.5f;
    const std::vector<uint8_t> wg = q8_0_rows(n_embd, n_ff, 0.001f, [&] { return 40 + (int) (rng() % 88); });
    const std::vector<uint8_t> wu = q8_0_rows(n_embd, n_ff, 0.0005f, [&] { return -40 - (int) (rng() % 88); });
    const std::vector<uint8_t> wd = q8_0_rows(n_ff, n_embd, 0.004f, [&] { return (int) (rng() % 255) - 127; });
    std::vector<uint16_t> ginp((size_t) n_embd);
    for (uint16_t& v : ginp) v = K::bf16_from_f32(gauss(rng) * 0.05f);

    auto reference = [&](const std::vector<float>& xf, const std::vector<uint16_t>& gi, bool silu_on_up,
                         bool bf16_gate) {
        const Q8 xq = q8_1(std::vector<double>(xf.begin(), xf.end()));
        const std::vector<double> g = product(wg, xq, n_embd, n_ff), u = product(wu, xq, n_embd, n_ff);
        std::vector<double> h((size_t) n_ff);
        for (size_t r = 0; r < h.size(); ++r) h[r] = silu_on_up ? silu(u[r]) * g[r] : silu(g[r]) * u[r];
        const std::vector<double> o = product(wd, q8_1(h), n_ff, n_embd);
        double dot = 0;
        for (size_t i = 0; i < xf.size(); ++i) {
            const double xv = bf16_gate ? (double) K::f32_from_bf16(K::bf16_from_f32(xf[i])) : (double) xf[i];
            dot += xv * (double) K::f32_from_bf16(gi[i]);
        }
        const double sg = 1.0 / (1.0 + std::exp(-dot));
        std::vector<float> out(o.size());
        for (size_t i = 0; i < o.size(); ++i) out[i] = (float) (o[i] * sg);
        return out;
    };

    float* d_x = upload(x);
    uint16_t* d_ginp = upload(ginp);
    K::NativeSharedWeights nw;
    nw.gate_type = nw.up_type = nw.down_type = lamina::GgmlType::Q8_0;
    nw.gate_data = upload(wg);
    nw.up_data = upload(wu);
    nw.down_data = upload(wd);
    nw.q8_1 = dev<uint8_t>(K::native_q8_1_bytes((int) std::max(n_embd, n_ff)));
    float* d_scratch = dev<float>(K::shared_expert_scratch_bytes(n_ff) / sizeof(float) + 1);
    float* d_out = dev<float>((size_t) n_embd);
    auto run = [&](const K::NativeSharedWeights& w, const float* xf) {
        K::shared_expert(xf, w, d_ginp, d_scratch, d_out, n_embd, n_ff, stream);
        check(cudaStreamSynchronize(stream), "shared_expert");
        return download(d_out, (size_t) n_embd);
    };

    // ---- the trap, asserted observable BEFORE the kernel is judged; then the kernel against the right reading
    const std::vector<float> got = run(nw, d_x);
    const std::vector<float> want = reference(x, ginp, false, false);
    const double trap = rel_l1(want, reference(x, ginp, true, false));
    verdict(bad, trap > kTrapFloor, "silu-on-gate vs silu-on-up is observable", num("apart", trap));
    // `!(x > floor)` and `!(e <= tol)` throughout: a NaN must fail a check, not pass it
    long long nonfinite = 0;
    for (size_t i = 0; i < got.size(); ++i) nonfinite += !std::isfinite(got[i]) || !std::isfinite(want[i]);
    verdict(bad, nonfinite == 0, "every output finite", std::to_string(nonfinite) + " not");
    const double err = scaled_max(want, got);
    verdict(bad, err <= kStructureTol, "the structure against the reference", num("worst, scaled", err));

    // ---- the scalar gate alone: a zero gate weight gives half the ungated output; then the gate weight 1 at
    // element 0 against an input holding the witness there alone.  The projections are the same in both runs, so
    // their rows cancel and only the gate is compared.
    {
        std::vector<float> xw((size_t) n_embd, 0.0f);
        xw[0] = kWitness;
        float* d_xw = upload(xw);
        std::vector<uint16_t> basis((size_t) n_embd, 0);
        check(cudaMemcpy(d_ginp, basis.data(), basis.size() * 2, cudaMemcpyHostToDevice), "zero gate");
        const std::vector<float> half = run(nw, d_xw);
        basis[0] = K::bf16_from_f32(1.0f);
        check(cudaMemcpy(d_ginp, basis.data(), basis.size() * 2, cudaMemcpyHostToDevice), "basis gate");
        const std::vector<float> gated = run(nw, d_xw);
        std::vector<float> f32_gate(half.size()), bf16_gate(half.size());
        const float sg = 1.0f / (1.0f + std::exp(-kWitness)), sg16 = 1.0f / (1.0f + std::exp(-1.0f));
        for (size_t i = 0; i < half.size(); ++i) {
            f32_gate[i] = half[i] * 2.0f * sg;
            bf16_gate[i] = half[i] * 2.0f * sg16;
        }
        double mag = 0;
        for (float v : half) mag += std::fabs((double) v);
        const double sep = rel_l1(f32_gate, bf16_gate), gerr = rel_l1(f32_gate, gated);
        verdict(bad, mag > 0 && sep > 100 * kGateTol, "the gate's BF16 reading is observable", num("apart", sep));
        verdict(bad, gerr <= kGateTol, "the gate reads the F32 input", num("rel", gerr));
        check(cudaMemcpy(d_ginp, ginp.data(), ginp.size() * 2, cudaMemcpyHostToDevice), "restore gate");
        cudaFree(d_xw);
    }

    // ---- refusals before anything is enqueued: no F32 input, a projection the MMVQ has no kernel for
    {
        auto refused = [&](const K::NativeSharedWeights& w, const float* xf) {
            try {
                K::shared_expert(xf, w, d_ginp, d_scratch, d_out, n_embd, n_ff, stream);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        K::NativeSharedWeights bf = nw;
        bf.gate_type = lamina::GgmlType::BF16;
        const bool a = refused(nw, nullptr), b = refused(bf, d_x);
        verdict(bad, a && b, "a missing input and a BF16 projection refused",
                std::string(a ? "input refused" : "input taken") + ", " + (b ? "BF16 refused" : "BF16 taken"));
    }

    // ---- captured: the graph replays the direct run's bytes (no allocation, no sync inside), the inputs restored
    {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        K::shared_expert(d_x, nw, d_ginp, d_scratch, d_out, n_embd, n_ff, stream);
        check(cudaStreamEndCapture(stream, &graph), "capture end");
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        check(cudaMemsetAsync(d_out, 0xff, (size_t) n_embd * sizeof(float), stream), "poison");
        check(cudaGraphLaunch(exec, stream), "replay");
        check(cudaStreamSynchronize(stream), "replay sync");
        const std::vector<float> replay = download(d_out, (size_t) n_embd);
        const bool same = std::memcmp(replay.data(), got.data(), got.size() * sizeof(float)) == 0;
        verdict(bad, same, "a captured graph replays the direct run", same ? "byte-identical" : "differs");
        check(cudaGraphExecDestroy(exec), "exec destroy");
        check(cudaGraphDestroy(graph), "graph destroy");
    }
    cudaFree(d_x);
    cudaFree(d_ginp);
    cudaFree((void*) nw.gate_data);
    cudaFree((void*) nw.up_data);
    cudaFree((void*) nw.down_data);
    cudaFree(nw.q8_1);
    cudaFree(d_scratch);
    cudaFree(d_out);
}

/// The MoE combine: the layer's output is `routed + shared`, the routed half `w[t,i] * parts[i]`.  Two rival readings
/// give a plausible vector of the right shape - the routed sum UNWEIGHTED, and the SHARED output router-weighted
/// like the routed ones - so each is computed and required to differ before the kernel is judged.
void combine_checks(int& bad, cudaStream_t stream) {
    const int64_t n_embd = 256, k = 10;
    std::mt19937 rng(31337);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> parts((size_t) (k * n_embd)), w((size_t) k), shared((size_t) n_embd);
    for (float& v : parts) v = gauss(rng);
    // weights that VARY and miss 1/k (uniform ones would make the unweighted reading coincide), renormalised as the
    // router emits them
    double wsum = 0;
    for (float& v : w) {
        v = std::fabs(gauss(rng)) + 0.05f;
        wsum += v;
    }
    for (float& v : w) v = (float) (v / wsum);
    for (float& v : shared) v = gauss(rng) * 3.0f;
    auto ref = [&](bool weight_routed, bool weight_shared, bool with_shared) {
        std::vector<float> y((size_t) n_embd);
        for (int64_t j = 0; j < n_embd; ++j) {
            double a = 0;
            for (int64_t e = 0; e < k; ++e)
                a += (weight_routed ? (double) w[(size_t) e] : 1.0) * (double) parts[(size_t) (e * n_embd + j)];
            if (with_shared) a += (weight_shared ? (double) w[0] : 1.0) * (double) shared[(size_t) j];
            y[(size_t) j] = (float) a;
        }
        return y;
    };
    const std::vector<float> want = ref(true, false, true);
    const double unweighted = rel_l1(want, ref(false, false, true)), weighted = rel_l1(want, ref(true, true, true));
    verdict(bad, unweighted > kReadingFloor, "routed sum left UNWEIGHTED is observable", num("apart", unweighted));
    verdict(bad, weighted > kReadingFloor, "shared output router-WEIGHTED is observable", num("apart", weighted));

    float *d_p = upload(parts), *d_w = upload(w), *d_s = upload(shared), *d_y = dev<float>((size_t) n_embd);
    K::native_moe_combine(d_p, d_w, d_s, d_y, n_embd, k, stream);
    check(cudaStreamSynchronize(stream), "combine");
    const double err = rel_l1(want, download(d_y, (size_t) n_embd));
    verdict(bad, err <= kCombineTol, "native_moe_combine against the reference", num("rel", err));
    // a null `shared` means no shared expert: the routed sum alone
    K::native_moe_combine(d_p, d_w, nullptr, d_y, n_embd, k, stream);
    check(cudaStreamSynchronize(stream), "combine, no shared");
    const double none = rel_l1(ref(true, false, false), download(d_y, (size_t) n_embd));
    const double apart = rel_l1(want, ref(true, false, false));
    verdict(bad, none <= kCombineTol && apart > kReadingFloor, "a null `shared` omits it",
            num("rel", none) + ", " + num("apart", apart));
    cudaFree(d_p);
    cudaFree(d_w);
    cudaFree(d_s);
    cudaFree(d_y);
}

}   // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else {
            std::fprintf(stderr, "usage: shared_expert_parity [--selftest]\n");
            return 2;
        }
    }
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    int bad = 0;
    shared_expert_checks(bad, stream);
    combine_checks(bad, stream);
    check(cudaStreamDestroy(stream), "stream destroy");
    std::printf("\nshared_expert: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("shared_expert_parity OK\n");
    return 0;
}
