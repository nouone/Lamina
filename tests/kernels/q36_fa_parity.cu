// q36_fa_parity: the qwen35 path's prompt attention (src/qwen35/q36_attn.cuh's k_fa_prompt) against FP64 on synthetic
// queries, keys, values and gates: the FP16 cache and q8_0 rows, Qwen3.6's heads (16 over 2) and Qwen3.8-27B's (24
// over 4), chunks at the context's start and deep in it, short and odd ones; sampled rows against the exact softmax
// over the cells their token sees; in one part and in parts of each block's cells joined by k_fa_merge (some of them
// empty).  --bench: its time per chunk (a captured graph, the median of its launches) at Qwen3.6's 2,048-token chunk
// and the 27B's 1,536, at 0, 16K and 60K cells before the chunk, in 1-4 parts, and the count parts_for picks there.
#include "../../src/qwen35/q36_attn.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "%s failed: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);                   \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

constexpr int HD = q36a::kHD;
constexpr double kTol = 3e-3;   // the largest error against FP64, relative to the row's largest output: FP16 Q and P
int g_fail = 0, g_checks = 0;

/// A chunk's inputs: T tokens at p0 .. p0 + T - 1, the cache of ctx cells (the first p0 + T written), FP32 queries and
/// gates [T][H][HD]; the cache's values on the host as the kernels read them (FP16, or q8_0's int8 times its scale)
struct Case {
    int G, HKV, T, p0, ctx;
    bool q8;
    int H() const { return G * HKV; }
    std::vector<float> q, gate, kref, vref;   // kref / vref: [HKV][cells][HD], the values the cache holds
    std::vector<uint8_t> kc, vc;              // the cache's bytes
    size_t row() const { return q8 ? (size_t) q36a::kQ8Row : (size_t) HD * 2; }
};

Case make(int G, int HKV, int T, int p0, bool q8, uint32_t seed) {
    Case c{G, HKV, T, p0, p0 + T + 7, q8, {}, {}, {}, {}, {}, {}};
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t qn = (size_t) T * c.H() * HD, cells = (size_t) p0 + T;
    c.q.resize(qn);
    c.gate.resize(qn);
    for (auto& v : c.q) v = nd(rng) * 1.5f;   // scores of a few units: softmaxes neither flat nor one-hot
    for (auto& v : c.gate) v = nd(rng);
    c.kref.assign((size_t) HKV * cells * HD, 0.f);
    c.vref.assign((size_t) HKV * cells * HD, 0.f);
    c.kc.assign((size_t) HKV * c.ctx * c.row(), 0);
    c.vc.assign((size_t) HKV * c.ctx * c.row(), 0);
    for (int side = 0; side < 2; ++side) {
        std::vector<float>& ref = side ? c.vref : c.kref;
        std::vector<uint8_t>& dst = side ? c.vc : c.kc;
        for (int h = 0; h < HKV; ++h)
            for (size_t p = 0; p < cells; ++p) {
                float x[HD];
                for (float& v : x) v = nd(rng);
                uint8_t* r = dst.data() + ((size_t) h * c.ctx + p) * c.row();
                float* o = ref.data() + ((size_t) h * cells + p) * HD;
                if (!q8) {
                    for (int i = 0; i < HD; ++i) {
                        const __half hv = __float2half(x[i]);
                        std::memcpy(r + 2 * i, &hv, 2);
                        o[i] = __half2float(hv);
                    }
                    continue;
                }
                for (int b = 0; b < HD / 32; ++b) {   // q8_0: a block's 32 values in int8, its FP16 scale after them
                    float amax = 0.f;
                    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
                    const __half d = __float2half(amax / 127.f);
                    const float df = __half2float(d);
                    std::memcpy(r + HD + 2 * b, &d, 2);
                    for (int i = 0; i < 32; ++i) {
                        const int v = df > 0.f ? (int) std::lround(x[b * 32 + i] / df) : 0;
                        const int8_t q = (int8_t) std::clamp(v, -127, 127);
                        r[b * 32 + i] = (uint8_t) q;
                        o[b * 32 + i] = q * df;
                    }
                }
            }
    }
    return c;
}

/// The output row of (token t, head h) in FP64
void reference(const Case& c, int t, int h, double* out) {
    const int kvh = h / c.G, n = c.p0 + t + 1;
    const size_t cells = (size_t) c.p0 + c.T;
    const float* qr = c.q.data() + ((size_t) t * c.H() + h) * HD;
    std::vector<double> s((size_t) n);
    double mx = -1e300;
    for (int p = 0; p < n; ++p) {
        const float* k = c.kref.data() + ((size_t) kvh * cells + p) * HD;
        double a = 0;
        for (int i = 0; i < HD; ++i) a += (double) qr[i] * k[i];
        s[(size_t) p] = a / std::sqrt((double) HD);
        mx = std::max(mx, s[(size_t) p]);
    }
    double sum = 0;
    for (double& v : s) sum += v = std::exp(v - mx);
    for (int i = 0; i < HD; ++i) out[i] = 0;
    for (int p = 0; p < n; ++p) {
        const float* v = c.vref.data() + ((size_t) kvh * cells + p) * HD;
        for (int i = 0; i < HD; ++i) out[i] += s[(size_t) p] * v[i];
    }
    const float* gr = c.gate.data() + ((size_t) t * c.H() + h) * HD;
    for (int i = 0; i < HD; ++i) out[i] = out[i] / sum / (1.0 + std::exp(-(double) gr[i]));
}

/// The device's copies of a case and a kernel's launch over it
struct Dev {
    float *q = nullptr, *gate = nullptr, *out = nullptr, *scratch = nullptr;   // scratch: the parts' (kMaxParts)
    __half *kc = nullptr, *vc = nullptr;
    explicit Dev(const Case& c) {
        CK(cudaMalloc(&scratch, (size_t) q36a::kMaxParts * c.T * c.H() * (HD + 2) * 4));
        CK(cudaMalloc(&q, c.q.size() * 4));
        CK(cudaMalloc(&gate, c.gate.size() * 4));
        CK(cudaMalloc(&out, c.q.size() * 4));
        CK(cudaMalloc(&kc, c.kc.size()));
        CK(cudaMalloc(&vc, c.vc.size()));
        CK(cudaMemcpy(q, c.q.data(), c.q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gate, c.gate.data(), c.gate.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(kc, c.kc.data(), c.kc.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(vc, c.vc.data(), c.vc.size(), cudaMemcpyHostToDevice));
    }
    ~Dev() {
        for (void* p : {(void*) q, (void*) gate, (void*) out, (void*) scratch, (void*) kc, (void*) vc}) cudaFree(p);
    }
};

template <int G, bool Q8> void launch(const Case& c, const Dev& d, int np, cudaStream_t st) {
    constexpr int tt = q36a::kRows / G;
    static bool set = false;
    if (!set)
        CK(cudaFuncSetAttribute(q36a::k_fa_prompt<G, Q8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) q36a::smem_bytes(Q8)));
    set = true;
    q36a::Parts parts;
    if (np > 1) {
        parts.o0 = d.out;   // (part 0 in the output, as the engine has it)
        parts.o = d.scratch;
        parts.m = parts.o + (size_t) (np - 1) * c.T * c.H() * HD;
        parts.l = parts.m + (size_t) np * c.T * c.H();
    }
    q36a::k_fa_prompt<G, Q8><<<dim3((c.T + tt - 1) / tt, c.HKV, np), q36a::kThreads, q36a::smem_bytes(Q8), st>>>(
        d.q, d.kc, d.vc, d.gate, d.out, c.T, c.H(), c.ctx, c.p0, 1.0f / std::sqrt((float) HD), parts);
    if (np > 1) q36a::k_fa_merge<<<c.T * c.H(), HD, 0, st>>>(parts, np, c.T * c.H(), d.gate, d.out);
}

void run(const Case& c, const Dev& d, int np, cudaStream_t st) {
    auto by_g = [&](auto g) {
        if (c.q8) launch<decltype(g)::value, true>(c, d, np, st);
        else launch<decltype(g)::value, false>(c, d, np, st);
    };
    if (c.G == 8) by_g(std::integral_constant<int, 8>{});
    else by_g(std::integral_constant<int, 6>{});
    CK(cudaGetLastError());
}

void check(const Case& c, int np, cudaStream_t st) {
    Dev d(c);
    CK(cudaMemset(d.out, 0xff, c.q.size() * 4));   // (NaN: a row the kernel misses shows)
    run(c, d, np, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> got(c.q.size());
    CK(cudaMemcpy(got.data(), d.out, c.q.size() * 4, cudaMemcpyDeviceToHost));
    std::mt19937 rng(c.T * 31 + c.p0);
    double worst = 0;
    std::vector<double> ref(HD);
    const int samples = std::min(c.T * c.H(), 48);
    for (int sidx = 0; sidx < samples; ++sidx) {
        // the first and last tokens, then random ones
        const int t = sidx == 0 ? 0 : sidx == 1 ? c.T - 1 : (int) (rng() % (uint32_t) c.T);
        const int h = (int) (rng() % (uint32_t) c.H());
        reference(c, t, h, ref.data());
        double mag = 1e-30;
        for (double v : ref) mag = std::max(mag, std::fabs(v));
        for (int i = 0; i < HD; ++i) {
            const double e = std::fabs(got[((size_t) t * c.H() + h) * HD + i] - ref[(size_t) i]) / mag;
            worst = std::isfinite(e) ? std::max(worst, e) : 1e30;
        }
    }
    ++g_checks;
    const bool ok = worst < kTol;
    if (!ok) ++g_fail;
    std::printf("  G %d T %5d p0 %6d %-5s parts %d: worst %.2e of the row's largest%s\n", c.G, c.T, c.p0,
                c.q8 ? "q8_0" : "fp16", np, worst, ok ? "" : "  FAILED");
}

double time_ms(const Case& c, const Dev& d, int np, cudaStream_t st) {
    constexpr int kReps = 20;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    run(c, d, np, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<float> ms;
    for (int r = 0; r < kReps + 2; ++r) {
        CK(cudaEventRecord(a, st));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float x = 0;
        CK(cudaEventElapsedTime(&x, a, b));
        if (r >= 2) ms.push_back(x);
    }
    std::sort(ms.begin(), ms.end());
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms[ms.size() / 2];
}

void bench(cudaStream_t st) {
    int sms = 0, dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    for (const bool q8 : {false, true})
        for (const int G : {8, 6})
            for (const int p0 : {0, 16384, 61440}) {
                const int HKV = G == 8 ? 2 : 4, T = G == 8 ? 2048 : 1536;
                const Case c = make(G, HKV, T, p0, q8, 7);
                const Dev d(c);
                // a causal chunk's products: QK^T and PV over the cells each row sees
                const double flops = 4.0 * HD * c.H() * ((double) T * p0 + (double) T * (T + 1) / 2);
                const int bx = (T + q36a::kRows / G - 1) / (q36a::kRows / G);
                std::printf("  bench G %d T %d p0 %6d %-5s:", G, T, p0, q8 ? "q8_0" : "fp16");
                for (int np = 1; np <= q36a::kMaxParts; ++np) {
                    const double ms = time_ms(c, d, np, st);
                    std::printf("  %d parts %7.3f ms (%5.1f TFLOPS)", np, ms, flops / ms / 1e9);
                }
                std::printf("  (parts_for: %d)\n", q36a::parts_for(bx * HKV, sms, q36a::kMaxParts, p0, T));
            }
}

}   // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("q36_fa_parity: no CUDA device\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench(st);
        return 0;
    }
    std::printf("q36_fa_parity\n");
    for (const bool q8 : {false, true})
        for (const int G : {8, 6}) {
            const int HKV = G == 8 ? 2 : 4;
            check(make(G, HKV, 2048, 0, q8, 1), 1, st);   // a first chunk
            check(make(G, HKV, 2048, 0, q8, 1), 2, st);
            check(make(G, HKV, 1536, 9000, q8, 2), 1, st);   // deep, the cells not a whole tile
            check(make(G, HKV, 1536, 9000, q8, 2), 3, st);
            check(make(G, HKV, 37, 101, q8, 3), 1, st);   // a short one, rows of a block left over
            check(make(G, HKV, 37, 101, q8, 3), 2, st);
            check(make(G, HKV, 9, 4096, q8, 4), 1, st);   // the shortest the path sends here
            check(make(G, HKV, 9, 0, q8, 5), 3, st);      // one tile in three parts: two of them empty
        }
    if (g_fail) {
        std::printf("FAILED: %d of %d checks\n", g_fail, g_checks);
        return 1;
    }
    std::printf("all %d checks within %.0e of FP64\n", g_checks, kTol);
    return 0;
}
