// mxfp4_rows512 against ggml's MXFP4 dot product, bit for bit, for 1 to 11 tokens. --bench: a layer's cold experts as
// NemoChonk's CPU tier runs them, on ggml's product and on Lamina's.
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/mxfp4_avx512.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
constexpr int kLat = 768, kFf = 4096;
using lamina::kernels::cpu::mxfp4_rows512;

void bench(const ggml_type_traits_cpu* tr, const ggml_type_traits_cpu* q) {
    const size_t ur = ggml_row_size(GGML_TYPE_MXFP4, kLat), dr = ggml_row_size(GGML_TYPE_MXFP4, kFf);
    const size_t doff = kFf * ur, blob = doff + kLat * dr, xb = ggml_row_size(GGML_TYPE_Q8_0, kLat),
                 hb = ggml_row_size(GGML_TYPE_Q8_0, kFf);
    constexpr int kExperts = 1200, kLayers = 100, kThreads = 16;
    std::vector<uint8_t> w(kExperts * blob, 0x5a), x(xb);
    for (size_t i = 0; i < w.size(); i += 17) w[i] = 120;
    std::vector<float> f(kFf, 0.5f);
    q->from_float(f.data(), x.data(), kLat);
    struct Shape {
        const char* name;
        std::vector<int> tokens;
    };
    Shape shapes[] = {{"prompt, 45 experts of 15 tokens", std::vector<int>(45, 15)},
                      {"prompt, 120 experts of 4 tokens", std::vector<int>(120, 4)},
                      {"decode, 4 experts of 1 token", std::vector<int>(4, 1)}};
    for (const Shape& s : shapes)
        for (int mode = 0; mode < 4; ++mode) {   // ggml's by 4, Lamina's by 4, 8, 16
            const int cap = mode == 0 ? 4 : 2 << mode;
            const bool decode = s.tokens[0] == 1;
            if (decode && mode > 1) continue;
            const int stripes = decode ? 16 : 1;
            struct Job {
                size_t expert;
                int tokens;
            };
            std::vector<std::vector<Job>> layers(kLayers);
            size_t next = 0;
            for (auto& l : layers)
                for (int n : s.tokens) {
                    const size_t e = next++ * 7 % kExperts;
                    for (int o = 0; o < n; o += cap) l.push_back({e, std::min(cap, n - o)});
                }
            std::atomic<int> layer{-1}, job{0}, done{0};
            auto work = [&](int l) {
                static thread_local std::vector<float> mid(16 * kFf);
                static thread_local std::vector<uint8_t> h(16 * ggml_row_size(GGML_TYPE_Q8_0, kFf));
                const int n = int(layers[l].size()) * stripes;
                for (int k; (k = job++) < n;) {
                    const Job& j = layers[l][k / stripes];
                    const uint8_t* p = w.data() + j.expert * blob;
                    const void *a[16], *b[16];
                    float* o[16];
                    for (int t = 0; t < j.tokens; ++t) {
                        a[t] = x.data();
                        b[t] = h.data() + t * hb;
                        o[t] = mid.data() + t * kFf;
                    }
                    const auto run = [&](const uint8_t* m, size_t row, int n_in, const void* const* in, int n_out) {
                        const int r0 = n_out / stripes * (k % stripes), r1 = r0 + n_out / stripes;
                        if (mode) return mxfp4_rows512(m, row, n_in, in, j.tokens, o, r0, r1);
                        for (int t = 0; t < j.tokens; ++t)
                            for (int r = r0; r < r1; ++r) tr->vec_dot(n_in, o[t] + r, 0, m + r * row, 0, in[t], 0, 1);
                    };
                    run(p, ur, kLat, a, kFf);
                    if (!decode)
                        for (int t = 0; t < j.tokens; ++t) q->from_float(o[t], h.data() + t * hb, kFf);
                    run(p + doff, dr, kFf, b, kLat);
                }
            };
            std::vector<std::thread> threads;
            for (int t = 1; t < kThreads; ++t)
                threads.emplace_back([&] {
                    for (int l = 0; l < kLayers; ++l) {
                        while (layer.load() < l) std::this_thread::yield();
                        work(l);
                        ++done;
                    }
                });
            const auto t0 = std::chrono::steady_clock::now();
            for (int l = 0; l < kLayers; ++l) {
                job = 0;
                done = 0;
                layer = l;
                work(l);
                while (done.load() < kThreads - 1) std::this_thread::yield();
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            for (auto& t : threads) t.join();
            std::printf("%-34s %s, %2d tokens a job: %.3f ms per layer\n", s.name, mode ? "Lamina" : "ggml  ", cap,
                        ms / kLayers);
        }
}
}   // namespace

int main(int argc, char** argv) {
    if (!lamina::kernels::cpu::cpu_avx512_ok()) {
        std::printf("mxfp4_rows_parity: no AVX-512, skipped\n");
        return 0;
    }
    ggml_cpu_init();
    const auto* tr = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const auto* q = ggml_get_type_traits_cpu(tr->vec_dot_type);
    if (tr->vec_dot_type != GGML_TYPE_Q8_0) return 1;
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.f, 2.f);
    int failures = 0;
    for (int n : {64, kLat, kFf}) {
        constexpr int kRows = 37, kMax = 11;
        const size_t row = ggml_row_size(GGML_TYPE_MXFP4, n), act = ggml_row_size(GGML_TYPE_Q8_0, n);
        std::vector<uint8_t> w(kRows * row), x(kMax * act);
        for (auto& b : w) b = uint8_t(rng());
        for (size_t i = 0; i < w.size(); i += 17) w[i] = uint8_t(i % 51 == 0 ? rng() % 3 : 100 + rng() % 40);
        std::vector<float> f(n);
        for (int t = 0; t < kMax; ++t) {
            for (float& v : f) v = normal(rng);
            q->from_float(f.data(), x.data() + t * act, n);
        }
        for (int nt = 1; nt <= kMax; ++nt) {
            std::vector<float> got(size_t(nt) * kRows, -1.f);
            const void* in[kMax];
            float* out[kMax];
            for (int t = 0; t < nt; ++t) {
                in[t] = x.data() + t * act;
                out[t] = got.data() + t * kRows;
            }
            mxfp4_rows512(w.data(), row, n, in, nt, out, 2, kRows);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < kRows; ++r) {
                    float want = -1.f;
                    if (r >= 2) tr->vec_dot(n, &want, 0, w.data() + r * row, 0, in[t], 0, 1);
                    failures += std::memcmp(&want, &out[t][r], sizeof(float)) != 0;
                }
        }
    }
    std::printf("mxfp4_rows_parity: %d failures\n", failures);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench(tr, q);
    return failures != 0;
}
