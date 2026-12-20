// tests/kernels/dflash_test.cu - the DFlash2 drafter's kernels (kernels/dflash.hpp) against plain host arithmetic of
// llama.cpp's graph and walk: the two-tap convolutions of both sides (written and added), the queries' norm and
// rotation, K/V into a ring across its wrap, the block's causal attention over a context window cut by its first
// valid position and its width (one and several splits), each row's 16 likeliest of a vocabulary, the selector's
// walk over Q8_0 tables (and a candidate outside the vocabulary), the prompt's FP16 rows.  A GPU, well under a second;
// no device: skipped (77).
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dflash.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace lamina::kernels;
constexpr int HD = kDFlashHeadDim;

int g_fail = 0;
std::mt19937 g_rng(1234);

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}
std::vector<float> rnd(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = u(g_rng);
    return v;
}
bool close(const std::vector<float>& a, const std::vector<float>& b, double tol) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(std::fabs((double) a[i] - (double) b[i]) <= tol * (1.0 + std::fabs((double) b[i])))) {
            std::printf("    at %zu: %.7g against %.7g\n", i, a[i], b[i]);
            return false;
        }
    return true;
}

// device buffers freed at the test's end
std::vector<void*> g_dev;
template <class T> T* up(const std::vector<T>& h) {
    void* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size(), 1) * sizeof(T));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    g_dev.push_back(p);
    return (T*) p;
}
template <class T> T* zeros(size_t n) { return up(std::vector<T>(n, T{})); }
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
DFlashArgs* args_on(const DFlashArgs& a) { return up(std::vector<DFlashArgs>{a}); }
float h2f(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return __half2float(x);
}

// ---- host references
void rms_rope(float* x, const float* gamma, float eps, int pos, float theta_scale) {
    double ss = 0;
    for (int d = 0; d < HD; ++d) ss += (double) x[d] * x[d];
    const double sc = 1.0 / std::sqrt(ss / HD + eps);
    for (int d = 0; d < HD; ++d) x[d] = (float) (x[d] * sc * gamma[d]);
    for (int i = 0; i < HD / 2; ++i) {
        const double th = (double) pos * std::pow((double) theta_scale, (double) i);
        const double a = x[i], b = x[i + HD / 2];
        x[i] = (float) (a * std::cos(th) - b * std::sin(th));
        x[i + HD / 2] = (float) (a * std::sin(th) + b * std::cos(th));
    }
}

void test_conv(cudaStream_t s) {
    const int R = 5, N = 256, G = 16, K = 2, ng = N / G;
    const std::vector<float> x = rnd((size_t) R * N), dyn = rnd((size_t) R * 2 * K * ng),
                             base = rnd((size_t) N * K * 2);
    const std::vector<float> prior = rnd((size_t) R * N);
    for (int side = 0; side < 2; ++side)
        for (const bool add : {false, true}) {
            std::vector<float> want(prior);
            for (int t = 0; t < R; ++t)
                for (int h = 0; h < N; ++h) {
                    double acc = 0;
                    for (int k = 0; k < K && k <= t; ++k) {
                        const int sk = k + K * side;
                        acc += ((double) dyn[(size_t) t * 2 * K * ng + h / G + ng * sk] + base[h + (size_t) N * sk]) *
                               x[(size_t) (t - k) * N + h];
                    }
                    float& w = want[(size_t) t * N + h];
                    w = add ? (float) (acc + w) : (float) acc;
                }
            float* out = up(prior);
            dflash_conv(up(x), up(dyn), up(base), side, K, G, R, N, out, add, s);
            char what[64];
            std::snprintf(what, sizeof what, "convolution, side %d%s", side, add ? ", added" : "");
            check(close(down(out, want.size()), want, 1e-5), what);
        }
}

void test_norm_rope_and_store(cudaStream_t s) {
    const int R = 3, NH = 4, NKV = 2, L = 2, cap = 8, pos0 = 6;   // the ring's slots 6, 7, 0
    const float eps = 1e-6f, ts = std::pow(1e7f, -2.0f / HD);
    const std::vector<float> q = rnd((size_t) R * NH * HD), gq = rnd(HD, 0.5f, 1.5f);
    std::vector<float> want(q);
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < NH; ++h) rms_rope(&want[((size_t) r * NH + h) * HD], gq.data(), eps, pos0 + r, ts);
    float* qd = up(q);
    const int32_t* pd = up(std::vector<int32_t>{pos0});
    dflash_q_norm_rope(qd, R, NH, up(gq), eps, pd, ts, s);
    check(close(down(qd, q.size()), want, 2e-5), "queries' norm and rotation");

    const std::vector<float> k = rnd((size_t) L * R * NKV * HD), v = rnd((size_t) L * R * NKV * HD);
    DFlashKv kv;
    std::vector<std::vector<float>> gk;
    for (int l = 0; l < L; ++l) {
        gk.push_back(rnd(HD, 0.5f, 1.5f));
        kv.k_norm[l] = up(gk.back());
        kv.k[l] = zeros<uint16_t>((size_t) cap * NKV * HD);
        kv.v[l] = zeros<uint16_t>((size_t) cap * NKV * HD);
    }
    dflash_kv_store(up(k), up(v), L, R, NKV, kv, eps, pd, cap, ts, s);
    bool ok = true;
    for (int l = 0; l < L && ok; ++l) {
        const std::vector<uint16_t> kh = down(kv.k[l], (size_t) cap * NKV * HD),
                                    vh = down(kv.v[l], (size_t) cap * NKV * HD);
        for (int slot = 0; slot < cap && ok; ++slot) {
            const int r = (slot - pos0 + cap) % cap;   // the row this slot holds, if any
            for (int h = 0; h < NKV && ok; ++h) {
                std::vector<float> kw(HD, 0.0f), vw(HD, 0.0f);
                if (r < R) {
                    const size_t in = (((size_t) l * R + r) * NKV + h) * HD;
                    std::copy(k.begin() + (long) in, k.begin() + (long) in + HD, kw.begin());
                    std::copy(v.begin() + (long) in, v.begin() + (long) in + HD, vw.begin());
                    rms_rope(kw.data(), gk[(size_t) l].data(), eps, pos0 + r, ts);
                }
                for (int d = 0; d < HD && ok; ++d) {
                    const size_t at = ((size_t) slot * NKV + h) * HD + d;
                    ok = std::fabs(h2f(kh[at]) - kw[(size_t) d]) <= 2e-3 * (1 + std::fabs(kw[(size_t) d])) &&
                         std::fabs(h2f(vh[at]) - vw[(size_t) d]) <= 2e-3 * (1 + std::fabs(vw[(size_t) d]));
                }
            }
        }
    }
    check(ok, "K/V into the ring across its wrap, the slots past the rows untouched");
}

// the block's attention of R rows and NH heads over NKV at block start n, its first valid context position lo, a window
// and a ring of `cap`
void test_attention(cudaStream_t s, int n, int lo, int window, int cap, const char* what, int R = 4, int NH = 4,
                    int NKV = 2) {
    const int group = NH / NKV;
    const float scale = 1.0f / std::sqrt((float) HD);
    const std::vector<float> q = rnd((size_t) R * NH * HD);
    std::vector<uint16_t> rk((size_t) cap * NKV * HD), rv(rk.size()), bk((size_t) R * NKV * HD), bv(bk.size());
    for (auto* a : {&rk, &rv, &bk, &bv})
        for (uint16_t& e : *a) {
            const __half h = __float2half(std::uniform_real_distribution<float>(-1.0f, 1.0f)(g_rng));
            std::memcpy(&e, &h, 2);
        }
    std::vector<float> want((size_t) R * NH * HD, 0.0f);
    for (int r = 0; r < R; ++r)
        for (int qh = 0; qh < NH; ++qh) {
            const int h = qh / group, first = std::max(lo, n + r - window + 1);
            std::vector<std::pair<double, const uint16_t*>> keys;   // (score, V row)
            auto key = [&](const uint16_t* krow, const uint16_t* vrow) {
                double sc = 0;
                for (int d = 0; d < HD; ++d)   // (the queries rounded to FP16, as the kernel and llama.cpp's)
                    sc += (double) __half2float(__float2half(q[((size_t) r * NH + qh) * HD + d])) * h2f(krow[d]);
                keys.push_back({sc * scale, vrow});
            };
            for (int p = first; p < n; ++p)
                key(&rk[((size_t) (p % cap) * NKV + h) * HD], &rv[((size_t) (p % cap) * NKV + h) * HD]);
            for (int b = 0; b <= r; ++b) key(&bk[((size_t) b * NKV + h) * HD], &bv[((size_t) b * NKV + h) * HD]);
            double m = -1e300, l = 0;
            for (const auto& kv : keys) m = std::max(m, kv.first);
            std::vector<double> o(HD, 0.0);
            for (const auto& kv : keys) {
                const double e = std::exp(kv.first - m);
                l += e;
                for (int d = 0; d < HD; ++d) o[(size_t) d] += e * h2f(kv.second[d]);
            }
            for (int d = 0; d < HD; ++d) want[((size_t) r * NH + qh) * HD + d] = (float) (o[(size_t) d] / l);
        }
    DFlashArgs a;
    a.n = n;
    a.lo = lo;
    float* out = zeros<float>(want.size());
    void* scratch = zeros<uint8_t>(dflash_attention_scratch_bytes(R, NH, window));
    dflash_attention(up(q), up(rk), up(rv), up(bk), up(bv), args_on(a), R, NH, NKV, cap, window, scale, scratch, out,
                     s);
    check(close(down(out, want.size()), want, 1e-4), what);
}

void test_top_k(cudaStream_t s) {
    const int R = 3, V = 70001;
    std::vector<float> logits((size_t) R * V);
    std::vector<int> idx((size_t) V);
    for (int r = 0; r < R; ++r) {   // distinct values, shuffled
        for (int i = 0; i < V; ++i) idx[(size_t) i] = i;
        std::shuffle(idx.begin(), idx.end(), g_rng);
        for (int i = 0; i < V; ++i) logits[(size_t) r * V + (size_t) idx[(size_t) i]] = (float) i * 1e-3f - 30.0f;
    }
    int32_t* ids = zeros<int32_t>((size_t) R * kDFlashTopK);
    float* vals = zeros<float>((size_t) R * kDFlashTopK);
    dflash_top_k(up(logits), R, V, zeros<uint8_t>(dflash_top_k_scratch_bytes(R, V)), ids, vals, s);
    const std::vector<int32_t> hi = down(ids, (size_t) R * kDFlashTopK);
    const std::vector<float> hv = down(vals, (size_t) R * kDFlashTopK);
    bool ok = true;
    for (int r = 0; r < R && ok; ++r) {
        std::vector<int32_t> got(hi.begin() + r * kDFlashTopK, hi.begin() + (r + 1) * kDFlashTopK), want;
        for (int i = V - kDFlashTopK; i < V; ++i) want.push_back(idx[(size_t) i]);   // (idx is row R-1's alone)
        if (r == R - 1) {
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
            ok = got == want;
        }
        for (int j = 0; j < kDFlashTopK && ok; ++j)
            ok = hv[(size_t) (r * kDFlashTopK + j)] ==
                     logits[(size_t) r * V + (size_t) hi[(size_t) (r * kDFlashTopK + j)]] &&
                 hv[(size_t) (r * kDFlashTopK + j)] >= (float) (V - kDFlashTopK) * 1e-3f - 30.0f - 1e-3f;
    }
    check(ok, "each row's 16 likeliest of a vocabulary of 70,001 (three passes)");
}

// Q8_0 rows of kDFlashRank values: 8 blocks of a half scale and 32 codes
std::vector<uint8_t> q8_table(int rows, std::vector<float>& values) {
    constexpr int kBlock = 2 + 32;
    std::vector<uint8_t> t((size_t) rows * (kDFlashRank / 32) * kBlock);
    values.assign((size_t) rows * kDFlashRank, 0.0f);
    std::uniform_int_distribution<int> code(-127, 127);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < kDFlashRank / 32; ++b) {
            uint8_t* blk = &t[((size_t) r * (kDFlashRank / 32) + b) * kBlock];
            const __half d = __float2half(std::uniform_real_distribution<float>(0.001f, 0.01f)(g_rng));
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t c = (int8_t) code(g_rng);
                blk[2 + i] = (uint8_t) c;
                values[(size_t) r * kDFlashRank + b * 32 + i] = __half2float(d) * (float) c;
            }
        }
    return t;
}

void test_walk(cudaStream_t s) {
    const int V = 64, S = 5, anchor = 7;
    const float scale = 0.5f;
    std::vector<float> pv, sv;
    const std::vector<uint8_t> pred = q8_table(V, pv), succ = q8_table(V, sv);
    const std::vector<float> gate = rnd((size_t) S * kDFlashRank, -4.0f, 4.0f),
                             clog = rnd((size_t) S * kDFlashTopK, 0, 3);
    std::vector<int32_t> cand((size_t) S * kDFlashTopK);
    std::uniform_int_distribution<int> tok(0, V - 1);
    for (int32_t& c : cand) c = tok(g_rng);
    cand[3 * kDFlashTopK + 5] = V + 3;   // outside the vocabulary: scores nothing
    std::vector<int32_t> wd;
    std::vector<float> wp;
    int prev = anchor;
    for (int st = 0; st < S; ++st) {
        double sc[kDFlashTopK];
        for (int j = 0; j < kDFlashTopK; ++j) {
            const int c = cand[(size_t) st * kDFlashTopK + j];
            if (c < 0 || c >= V) {
                sc[j] = -INFINITY;
                continue;
            }
            double dot = 0;
            for (int k = 0; k < kDFlashRank; ++k)
                dot += (double) sv[(size_t) c * kDFlashRank + k] *
                       ((double) pv[(size_t) prev * kDFlashRank + k] * gate[(size_t) st * kDFlashRank + k]);
            sc[j] = dot + scale * clog[(size_t) st * kDFlashTopK + j];
        }
        int best = 0;
        for (int j = 1; j < kDFlashTopK; ++j)
            if (sc[j] > sc[best]) best = j;
        double sum = 0;
        for (int j = 0; j < kDFlashTopK; ++j) sum += std::exp(sc[j] - sc[best]);
        prev = cand[(size_t) st * kDFlashTopK + best];
        wd.push_back(prev);
        wp.push_back((float) (1.0 / sum));
    }
    DFlashArgs a;
    a.anchor = anchor;
    int32_t* drafts = zeros<int32_t>(S);
    float* probs = zeros<float>(S);
    dflash_walk(lamina::GgmlType::Q8_0, up(pred), up(succ), up(gate), up(cand), up(clog), args_on(a), S, V, scale,
                drafts, probs, s);
    check(down(drafts, S) == wd && close(down(probs, S), wp, 1e-4), "the selector's walk over Q8_0 tables");
}

void test_rows(cudaStream_t s) {
    const int W = 40, rows = 3, row0 = 2;
    std::vector<uint16_t> src((size_t) (row0 + rows + 1) * W);
    std::vector<float> want;
    for (size_t i = 0; i < src.size(); ++i) {
        const __half h = __float2half((float) i * 0.25f);
        std::memcpy(&src[i], &h, 2);
        if (i >= (size_t) row0 * W && i < (size_t) (row0 + rows) * W) want.push_back((float) i * 0.25f);
    }
    DFlashArgs a;
    a.row0 = row0;
    float* dst = zeros<float>(want.size());
    dflash_rows_from_f16(up(src), args_on(a), W, rows, dst, s);
    check(down(dst, want.size()) == want, "the prompt's FP16 rows from row args.row0");
}

}   // namespace

int main() {
    std::printf("dflash_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    test_conv(s);
    test_norm_rope_and_store(s);
    test_attention(s, 300, 150, 100, 128, "attention: the window's 99 positions and the block (two splits)");
    test_attention(s, 300, 260, 100, 128, "attention: from the first valid position on (one split)");
    test_attention(s, 3000, 0, 2048, 4096, "attention: a window of 2,048 in a ring of 4,096");
    test_attention(s, 3000, 0, 2048, 4096, "attention: 8 rows, 16 heads over 2", 8, 16, 2);
    test_attention(s, 700, 10, 2048, 4096, "attention: 3 rows, 32 heads over 1 (a warp four heads)", 3, 32, 1);
    test_top_k(s);
    test_walk(s);
    test_rows(s);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        ++g_fail;
    }
    for (void* p : g_dev) cudaFree(p);
    cudaStreamDestroy(s);
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
