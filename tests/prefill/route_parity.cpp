// tests/prefill/route_parity.cpp - the prompt path's router (prefill::route) at each routing with_routing compiles
// (512 experts, 10 a token; 256, 8; 256, 10) against a host reference: the softmax in FP64, the K largest
// probabilities with ties to the lower expert, the weights renormalised over the K.  Rows of random logits, then a row
// of equal logits, ties across the K-th place, every pick among one lane's experts (more picks than it has at 256 /
// 10), -INF logits, and as many finite ones as picks; a token count past a block's eight.  The ids exactly the
// reference's (a random row whose neighbouring probabilities FP32 could order either way left out, counted), the
// weights within 1e-5 relative.  A GPU, well under a second; no device: skipped (77).
#include "lamina/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr int kRandomRows = 1002;     // with the five rows below, 1,007 tokens: the last block of eight part empty
constexpr double kOrderGap = 1e-5;    // relative: two probabilities closer than this may round either way in FP32
constexpr double kWeightTol = 1e-5;   // relative
constexpr float kTied = 6.0f;         // the tied logits, above every random one here
constexpr int kLane = 5;              // the lane whose experts take the picks

int g_fail = 0;

struct Reference {
    std::vector<int32_t> ids;
    std::vector<double> w;
    bool decided = true;   // false: two neighbours among the first K + 1 FP32 could order either way
};

Reference reference(const float* x, int ne, int k) {
    double mx = -INFINITY;
    for (int i = 0; i < ne; ++i) mx = std::max(mx, (double) x[i]);
    std::vector<double> p(ne);   // unnormalised: the order and the weights over the K do not need the sum
    for (int i = 0; i < ne; ++i) p[i] = std::exp((double) x[i] - mx);
    std::vector<int32_t> order(ne);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return p[a] > p[b]; });
    Reference r;
    r.ids.assign(order.begin(), order.begin() + k);
    double picked = 0;
    for (int j = 0; j < k; ++j) picked += p[order[j]];
    for (int j = 0; j < k; ++j) r.w.push_back(p[order[j]] / picked);
    for (int j = 0; j < k && j + 1 < ne; ++j) {   // equal logits tie in FP32 as here; close ones may not
        const double a = p[order[j]], b = p[order[j + 1]];
        if (x[order[j]] != x[order[j + 1]] && a - b <= kOrderGap * a) r.decided = false;
    }
    return r;
}

// the rows: random ones, then the five edge rows (their index: kRandomRows + 0..4)
std::vector<float> rows(int ne, int k, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> x((size_t) (kRandomRows + 5) * ne);
    for (int r = 0; r < kRandomRows; ++r)
        for (int i = 0; i < ne; ++i) x[(size_t) r * ne + i] = nd(rng);
    float* e = x.data() + (size_t) kRandomRows * ne;
    for (int i = 0; i < ne; ++i) e[i] = 0.5f;   // equal: the picks 0..K-1
    e += ne;
    for (int i = 0; i < ne; ++i) e[i] = nd(rng) * 0.5f;   // K + 2 tied at the top, spread over the lanes
    for (int j = 0; j < k + 2; ++j) e[(j * 37 + ne - 1) % ne] = kTied;
    e += ne;
    for (int i = 0; i < ne; ++i) e[i] = -2.0f - 0.001f * (float) i;   // one lane's experts above the rest
    for (int s = 0; s < ne / 32; ++s) e[kLane + 32 * s] = 8.0f - 0.25f * (float) s;
    e += ne;
    for (int i = 0; i < ne; ++i) e[i] = i % 2 ? 3.0f - 0.003f * (float) (i * 37 % ne) : -INFINITY;   // even: masked
    e += ne;
    for (int i = 0; i < ne; ++i) e[i] = -INFINITY;   // exactly K finite
    for (int j = 0; j < k; ++j) e[(7 + 37 * j) % ne] = 2.0f - 0.3f * (float) j;
    return x;
}

bool run(int ne, int k, std::mt19937& rng, cudaStream_t s) {
    const std::vector<float> x = rows(ne, k, rng);
    const int64_t T = (int64_t) (x.size() / (size_t) ne);
    float *d_x = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    std::vector<int32_t> ids((size_t) T * k);
    std::vector<float> w((size_t) T * k);
    bool ok = cudaMalloc((void**) &d_x, x.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &d_ids, ids.size() * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &d_w, w.size() * sizeof(float)) == cudaSuccess &&
              cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, s) == cudaSuccess;
    if (ok) {
        lamina::prefill::route(d_x, d_ids, d_w, T, s, ne, k);
        ok = cudaMemcpyAsync(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s) ==
                 cudaSuccess &&
             cudaMemcpyAsync(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;
    }
    cudaFree(d_x);
    cudaFree(d_ids);
    cudaFree(d_w);
    if (!ok) {
        std::printf("  FAIL %d experts, %d a token: %s\n", ne, k, cudaGetErrorString(cudaGetLastError()));
        ++g_fail;
        return false;
    }
    int left_out = 0, bad = 0;
    for (int64_t t = 0; t < T; ++t) {
        const Reference r = reference(x.data() + t * ne, ne, k);
        if (!r.decided) {
            if (t >= kRandomRows) ++bad;   // an edge row is always decided
            ++left_out;
            continue;
        }
        for (int j = 0; j < k; ++j) {
            const int32_t id = ids[(size_t) t * k + j];
            const double wj = w[(size_t) t * k + j];
            if (id == r.ids[(size_t) j] && std::fabs(wj - r.w[(size_t) j]) <= kWeightTol * r.w[(size_t) j]) continue;
            if (bad++ < 4)
                std::printf("    token %lld pick %d: expert %d weight %.9g, the reference's %d %.9g\n", (long long) t,
                            j, id, wj, r.ids[(size_t) j], r.w[(size_t) j]);
        }
    }
    std::printf("  %s %d experts, %d a token: %lld tokens (%d random ones left out: FP32 may order them either way)\n",
                bad ? "FAIL" : "ok  ", ne, k, (long long) T, left_out);
    if (bad) ++g_fail;
    return bad == 0;
}

}   // namespace

int main() {
    std::printf("route_parity\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL: a stream: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::mt19937 rng(20261209);
    for (const auto& [ne, k] : {std::pair{512, 10}, std::pair{256, 8}, std::pair{256, 10}}) run(ne, k, rng, s);
    cudaStreamDestroy(s);
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
