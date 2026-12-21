// The row-major Q8_0 products (nemo_q8_rows.hpp) against the GGUF-layout kernels, on the shapes NemoChonk uses.
//
//     build-nemo/Release/nemo_q8_rows_parity [--bench]
//
// The activations' codes and scales must be the Q8_1 quantizer's to the bit. The products add the same terms in
// another order, so they are compared to a small fraction of the mean output.
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/nemo_prompt.hpp"
#include "lamina/kernels/nemo_q8_rows.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace lamina::kernels;

namespace {

constexpr int kQ8_0 = 8;   // GgmlType::Q8_0
int failures = 0;

void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Buffer {
    uint8_t* p = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc(&p, n)); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    float* f() const { return reinterpret_cast<float*>(p); }
};

template <class T> std::vector<T> host(const void* p, size_t n, cudaStream_t s) {
    std::vector<T> v(n);
    ck(cudaStreamSynchronize(s));
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

void compare(const std::vector<float>& want, const std::vector<float>& got, const char* what, int k, int n, int rows) {
    double worst = 0, mean = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = std::fabs(double(want[i]) - got[i]);
        worst = std::isfinite(d) ? std::max(worst, d) : INFINITY;
        mean += std::fabs(want[i]);
    }
    worst /= mean / double(want.size()) + 1e-30;
    if (!(worst < 1e-5)) {
        std::printf("FAIL %s %d x %d, %d rows: worst error %.2e of the mean output\n", what, k, n, rows, worst);
        ++failures;
    }
}

struct Matrix {
    int k, n;
    Buffer gguf, rows;
    Matrix(int k_, int n_, std::mt19937& rng, cudaStream_t s)
        : k(k_), n(n_), gguf(size_t(n_) * k_ / 32 * 34), rows(size_t(n_) * k_ / 32 * 34) {
        std::vector<uint8_t> w(size_t(n) * k / 32 * 34);
        for (auto& b : w) b = uint8_t(rng());
        for (size_t i = 0; i < w.size(); i += 34) {
            const uint16_t d = uint16_t(0x1400 + rng() % 0x400);   // halves near 1e-3
            std::memcpy(&w[i], &d, 2);
            for (int j = 2; j < 34; ++j)
                if (w[i + j] == 128) w[i + j] = 129;   // Q8_0 codes stay within +-127
        }
        ck(cudaMemcpy(gguf.p, w.data(), w.size(), cudaMemcpyHostToDevice));
        nemo_q8_rows_repack(gguf.p, rows.p, k, n, s);
    }
};

void group(int k, const std::vector<int>& outputs, std::mt19937& rng, cudaStream_t s) {
    std::vector<Matrix*> mats;
    for (int n : outputs) mats.push_back(new Matrix(k, n, rng, s));
    const int most = 200;
    std::vector<float> hx(size_t(most) * k);
    std::normal_distribution<float> nd;
    for (auto& v : hx) v = nd(rng);
    std::fill_n(hx.begin() + 32, 32, 0.0f);   // an all-zero block
    Buffer x(hx.size() * 4), act(size_t(k) * 36), q81(size_t(most) * k / 32 * 36), packed(size_t(most) * k / 32 * 36);
    ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

    for (int rows = 1; rows <= kNemoQ8Rows; ++rows) {
        native_quantize_q8_1(x.f(), q81.p, k, rows, s);
        nemo_q8_rows_pack(x.f(), act.p, k, rows, false, s);
        const auto blocks = host<uint8_t>(q81.p, size_t(rows) * k / 32 * 36, s);
        const auto flat = host<uint8_t>(act.p, size_t(rows) * k / 32 * 36, s);
        // block_q8_1: half2 {d, sum}, int8 qs[32]
        for (size_t b = 0; b < size_t(rows) * k / 32; ++b) {
            float d;
            std::memcpy(&d, &flat[size_t(rows) * k + b * 4], 4);
            uint16_t h;
            std::memcpy(&h, &blocks[b * 36], 2);
            const int e = (h >> 10) & 31, m = h & 1023;
            const float want = e ? std::ldexp(float(m + 1024), e - 25) : std::ldexp(float(m), -24);
            if (std::memcmp(&flat[b * 32], &blocks[b * 36 + 4], 32) != 0 || d != want) {
                std::printf("FAIL activation codes, width %d, row count %d, block %zu\n", k, rows, b);
                ++failures;
                break;
            }
        }
        std::vector<NemoQ8Job> jobs;
        std::vector<Buffer*> out;
        for (auto* m : mats) {
            out.push_back(new Buffer(size_t(rows) * m->n * 4));
            jobs.push_back({m->rows.p, out.back()->f(), m->n});
        }
        nemo_q8_rows_mul(jobs.data(), int(jobs.size()), act.p, k, rows, s);
        for (size_t i = 0; i < mats.size(); ++i) {
            const int n = mats[i]->n;
            Buffer y(size_t(rows) * n * 4);
            native_mmvq(kQ8_0, mats[i]->gguf.p, q81.p, y.f(), k, n, rows, s);
            const auto want = host<float>(y.p, size_t(rows) * n, s);
            compare(want, host<float>(out[i]->p, size_t(rows) * n, s), "grouped", k, n, rows);
            const NemoQ8Job one{mats[i]->rows.p, out[i]->f(), n};
            nemo_q8_rows_mul(&one, 1, act.p, k, rows, s);
            compare(want, host<float>(out[i]->p, size_t(rows) * n, s), "single", k, n, rows);
        }
        for (auto* b : out) delete b;
    }
    for (int rows : {5, 64, 65, 128, most}) {
        nemo_tc_pack_act(x.f(), packed.p, k, rows, false, s);
        for (auto* m : mats) {
            Buffer a(size_t(rows) * m->n * 4), b(size_t(rows) * m -> n * 4);
            nemo_tc_dense(kQ8_0, m->gguf.p, packed.p, a.f(), k, m->n, rows, s);
            nemo_q8_rows_tc(m->rows.p, packed.p, b.f(), k, m->n, rows, s);
            if (host<float>(a.p, size_t(rows) * m->n, s) != host<float>(b.p, size_t(rows) * m->n, s)) {
                std::printf("FAIL tensor cores %d x %d, %d rows: not bitwise equal\n", k, m->n, rows);
                ++failures;
            }
        }
    }
    for (auto* m : mats) delete m;
}

void relu(cudaStream_t s, std::mt19937& rng) {
    const int k = 4096, rows = 2;
    std::vector<float> hx(size_t(k) * rows);
    std::normal_distribution<float> nd(0.f, 8.f);
    for (auto& v : hx) v = nd(rng);
    Buffer x(hx.size() * 4), a(hx.size() / 32 * 36), b(hx.size() / 32 * 36);
    ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    nemo_clamped_relu2_q8_1(x.f(), int64_t(k) * rows, a.p, s);
    nemo_q8_rows_pack(x.f(), b.p, k, rows, true, s);
    const auto blocks = host<uint8_t>(a.p, hx.size() / 32 * 36, s);
    const auto flat = host<uint8_t>(b.p, hx.size() / 32 * 36, s);
    int off = 0;
    for (size_t i = 0; i < hx.size() / 32; ++i)
        for (int j = 0; j < 32; ++j)
            off = std::max(off, std::abs(int8_t(blocks[i * 36 + 4 + j]) - int8_t(flat[i * 32 + j])));
    if (off > 1) {   // tanhf differs in its last bit between a fast-math file and one that is not
        std::printf("FAIL clamped_relu2 activations: codes differ by %d\n", off);
        ++failures;
    }
}

double time_us(cudaStream_t s, const std::vector<Matrix*>& ring, int k, int rows, bool tc, Buffer& packed, Buffer& y) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    float best = 1e9f;
    for (int rep = 0; rep < 5; ++rep) {
        ck(cudaEventRecord(a, s));
        for (int i = 0; i < 40; ++i) {
            const Matrix& m = *ring[i % ring.size()];
            if (tc) {
                nemo_q8_rows_tc(m.rows.p, packed.p, y.f(), k, m.n, rows, s);
            } else {
                for (int r = 0; r < rows; r += kNemoQ8Rows) {
                    const NemoQ8Job j{m.rows.p, y.f() + size_t(r) * m.n, m.n};
                    nemo_q8_rows_mul(&j, 1, packed.p, k, std::min(rows - r, kNemoQ8Rows), s);
                }
            }
        }
        ck(cudaEventRecord(b, s));
        ck(cudaEventSynchronize(b));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms * 1000 / 40);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}

void bench(cudaStream_t s, std::mt19937& rng) {
    for (auto [k, n] : {std::pair{3072, 9216}, {3072, 4096}, {4096, 3072}, {12288, 3072}, {3072, 768}}) {
        std::vector<Matrix*> ring;
        const size_t bytes = size_t(n) * k / 32 * 34;
        for (size_t have = 0; have < size_t(40) << 20; have += bytes) ring.push_back(new Matrix(k, n, rng, s));
        Buffer packed(size_t(64) * k / 32 * 36), y(size_t(64) * n * 4);
        ck(cudaMemset(packed.p, 0, size_t(64) * k / 32 * 36));
        std::printf("%5d x %5d", k, n);
        for (int rows : {4, 5, 8, 12, 16, 24, 32, 47})
            std::printf("  %d: %.0f/%.0f", rows, time_us(s, ring, k, rows, false, packed, y),
                        time_us(s, ring, k, rows, true, packed, y));
        std::puts("  us (4 rows at a time / tensor cores)");
        for (auto* m : ring) delete m;
    }
}

}   // namespace

int main(int argc, char** argv) {
    try {
        cudaStream_t s;
        ck(cudaStreamCreate(&s));
        std::mt19937 rng(7);
        if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
            bench(s, rng);
            return 0;
        }
        group(3072, {9216, 4608, 3072, 1536, 72, 24}, rng, s);
        group(3072, {4096, 512, 256, 256, 128}, rng, s);
        group(3072, {12288, 768}, rng, s);
        for (auto [k, n] : {std::pair{768, 3072}, {1536, 3072}, {4096, 3072}, {6144, 3072}, {12288, 3072}})
            group(k, {n}, rng, s);
        relu(s, rng);
        ck(cudaStreamDestroy(s));
    } catch (const std::exception& e) {
        std::printf("nemo_q8_rows_parity: %s\n", e.what());
        return 1;
    }
    std::printf("nemo_q8_rows_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
