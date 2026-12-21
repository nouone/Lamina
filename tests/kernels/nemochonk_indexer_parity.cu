// NemoChonk's indexer against integer dot products and a stable sort. Scores are exactly representable.
#include "../../src/nemochonk/nemochonk_kernels.cuh"
#include "parity.hpp"

#include <algorithm>
#include <numeric>
#include <random>

namespace {

bool scores(int heads) {
    constexpr int n = 2051, dim = nck::kIdxDim;
    std::mt19937 rng(31);
    auto sample = [&] { return (float) ((int) (rng() % 7) - 3); };
    std::vector<float> q(heads * dim), w(heads);
    std::generate(q.begin(), q.end(), sample);
    std::generate(w.begin(), w.end(), sample);
    std::vector<__half> keys(n * dim);
    for (auto& x : keys) x = __float2half(sample());
    DevBuf<float> query(q), weights(w), out(n);
    DevBuf<__half> cells(keys);
    DevBuf<int32_t> pos(std::vector<int32_t>{n - 1});
    nck::k_scores<<<2, nck::kScoreCells>>>(query.p, weights.p, heads, cells.p, pos.p, 2048, 0, 1.f, out.p, n);
    check(cudaGetLastError(), "k_scores");
    const auto got = out.get();
    for (int c = 0; c < n; ++c) {
        float expected = 0;
        for (int h = 0; h < heads; ++h) {
            float dot = 0;
            for (int d = 0; d < dim; ++d) dot += q[h * dim + d] * __half2float(keys[c * dim + d]);
            expected += std::max(dot, 0.f) * w[h];
        }
        if (got[c] != expected) {
            std::fprintf(stderr, "%d heads, cell %d: score %g, expected %g\n", heads, c, got[c], expected);
            return false;
        }
    }
    return true;
}

bool picks(int n, int k, int bins) {
    std::mt19937 rng(42);
    std::vector<float> row(n);
    for (float& x : row) x = (float) ((int) (rng() % bins) - bins / 2);
    std::vector<int32_t> expected(n);
    std::iota(expected.begin(), expected.end(), 0);
    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return row[a] > row[b]; });
    expected.resize(k);
    std::sort(expected.begin(), expected.end());

    DevBuf<float> input(row);
    DevBuf<int32_t> pos(std::vector<int32_t>{n - 1}), out(k);
    nck::k_select<<<1, nck::kSelectThreads>>>(input.p, n, pos.p, k, 0, out.p);
    check(cudaGetLastError(), "k_select");
    const auto got = out.get();
    for (int i = 0; i < k; ++i) {
        if (got[i] == expected[i]) continue;
        std::fprintf(stderr, "%d cells, k=%d, %d bins: pick %d is %d, expected %d\n", n, k, bins, i, got[i],
                     expected[i]);
        return false;
    }
    return true;
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int heads : {1, 4, 8})
        if (!scores(heads)) return 1;
    for (int n : {2049, 4095, 4096, 4097, 8194, 63085, 131072})
        for (int bins : {1, 7, 1000000})
            if (!picks(n, 2048, bins)) return 1;
    return picks(8193, 4097, 1) && picks(4097, 1, 3) ? 0 : 1;
}
