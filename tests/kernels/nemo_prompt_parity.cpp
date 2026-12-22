// Exercise both prompt projections without a model file. The reference uses
// one token per MMVQ call so it never enters the multi-column implementation.
#include "lamina/core/cuda_owners.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/iq_avx2.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/nemo_prompt.hpp"
#include "nemo_engine.hpp"
#include <stdexcept>

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace lamina::kernels;
using lamina::GgmlType;

void check(cudaError_t result) {
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
}

void compare(int type, int k, int n, int cols, bool expert, cudaStream_t stream, int tile_rows = 0) {
    const int rows = tile_rows ? tile_rows : kNemoMaxGrouped;
    const bool q80 = type == GgmlType::Q8_0;
    const size_t block = q80 ? lamina::kQ8_0Bytes : iq_row_bytes(type, 256);
    const size_t matrix = block * (k / (q80 ? 32 : 256)) * n;
    std::mt19937 rng(42);
    std::vector<uint8_t> weights(matrix * (expert ? 2 : 1));
    for (auto& b : weights) b = uint8_t(rng());
    // Give all superblocks small finite FP16 scales.
    for (size_t i = 0; i < weights.size(); i += block) weights[i + 1] = 0x14;
    std::vector<float> x(rows * k);
    for (auto& f : x) f = float(int(rng() % 2000) - 1000) / 300.f;

    lamina::core::DeviceBuffer dw, dx, q, ref, out;
    if (!dw.alloc(weights.size()) || !dx.alloc(x.size() * 4) || !q.alloc(rows * k / 32 * 36) ||
        !ref.alloc(rows * n * 4) || !out.alloc(rows * n * 4))
        std::exit(1);
    check(cudaMemcpyAsync(dw.get(), weights.data(), weights.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dx.get(), x.data(), x.size() * 4, cudaMemcpyHostToDevice, stream));
    native_quantize_q8_1(dx.as<float>(), q.get(), k * rows, 1, stream);
    NemoPromptBatch tiles{};
    tiles.count = tile_rows;
    NemoExpertBatch batch{};
    batch.count = rows;
    const bool up = k == 768;
    if (tile_rows && !up) lamina::nemochonk::prompt_relu2_q8(dx.as<float>(), q.as<uint8_t>(), rows, stream);
    for (int i = 0; i < rows; ++i) {
        const int src = expert && up ? (i * 7 + 3) % rows : i;
        const int dst = expert && !up ? rows - i - 1 : i;
        const uint8_t* w = dw.as<uint8_t>() + (expert && (i / cols) % 2 ? matrix : 0);
        if (tile_rows) {
            tiles.up[i / 8] = tiles.dn[i / 8] = w;
            tiles.tok[i] = src;
            tiles.dst[i] = dst;
        } else {
            batch.up[i] = batch.dn[i] = w;
            batch.tok[i] = src;
            batch.dst[i] = dst;
        }
        native_mmvq(type, w, q.as<uint8_t>() + src * k / 32 * 36, ref.as<float>() + dst * n, k, n, 1, stream);
    }
    lamina::core::DeviceBuffer packed;
    if (tile_rows) {
        if (!packed.alloc(rows * k / 32 * 36)) std::exit(1);
        if (up) nemo_gather_latent(tiles, q.get(), packed.get(), stream);
        else lamina::nemochonk::prompt_relu2_tiles(dx.as<float>(), packed.as<uint8_t>(), rows, stream);
        nemo_prompt_tiles(tiles, up, packed.get(), out.as<float>(), stream);
    } else if (expert) {
        nemo_prompt_iq3_xxs(batch, cols, up, q.get(), out.as<float>(), stream);
    } else {
        nemo_pack_prompt(dx.as<float>(), q.get(), k, rows, stream);
        if (q80) nemo_q80_prompt(dw.get(), q.get(), out.as<float>(), k, n, rows, stream);
        else nemo_dense_prompt(type, dw.get(), q.get(), out.as<float>(), k, n, rows, stream);
    }
    check(cudaStreamSynchronize(stream));
    std::vector<float> expected(rows * n), actual(rows * n);
    check(cudaMemcpy(expected.data(), ref.get(), expected.size() * 4, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual.data(), out.get(), actual.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
            std::fprintf(stderr, "type %d, K %d, cols %d, index %zu, expected %a, got %a\n", type, k, cols, i,
                         expected[i], actual[i]);
            std::exit(1);
        }
    }
}
// Force a short last weight slice and compare the entire output,
// including the FP32 addition order, with the previous prompt kernel.
void compare_mma(int type, int width, cudaStream_t stream) {
    constexpr int rows = 128, outputs = 80, slice = 32;
    const size_t scratch = width / 32 * 36;
    const size_t block = iq_row_bytes(type, 256);
    std::mt19937 rng(57);
    std::vector<uint8_t> weights(iq_row_bytes(type, width) * outputs);
    for (auto& v : weights) v = uint8_t(rng());
    for (size_t i = 0; i < weights.size(); i += block) weights[i + 1] = 0x10 + rng() % 12;
    std::vector<float> x(rows * width);
    for (size_t i = width; i < x.size(); ++i) x[i] = float(int(rng() % 2000) - 1000) / 300.f;
    lamina::core::DeviceBuffer dw, dx, xs, ws, ref, out;
    const size_t bytes = rows * outputs * sizeof(float);
    if (!dw.alloc(weights.size()) || !dx.alloc(x.size() * sizeof(float)) || !xs.alloc(rows * scratch) ||
        !ws.alloc(slice * scratch) || !ref.alloc(bytes) || !out.alloc(bytes))
        std::exit(1);
    check(cudaMemcpyAsync(dw.get(), weights.data(), weights.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dx.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    nemo_pack_prompt(dx.as<float>(), xs.get(), width, rows, stream);
    nemo_dense_prompt(type, dw.get(), xs.get(), ref.as<float>(), width, outputs, rows, stream);
    nemo_mma_prompt(type, dw.get(), dx.as<float>(), out.as<float>(), width, outputs, rows, ws.get(), slice * scratch,
                    xs.get(), rows * scratch, stream);
    std::vector<float> expected(rows * outputs), actual(rows * outputs);
    check(cudaMemcpyAsync(expected.data(), ref.get(), bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(actual.data(), out.get(), bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
            std::fprintf(stderr, "Integer MMA mismatch for type %d, K %d, index %zu, expected %a, got %a\n", type,
                         width, i, expected[i], actual[i]);
            std::exit(1);
        }
    }
}

// Exercise short phases, including fewer jobs than threads. Publish ordinary
// output from each task and check it as soon as the caller regains control.
void compare_drain() {
    using namespace lamina::nemochonk;
    for (int threads : {1, 4, 8}) {
        CpuPool pool(threads);
        std::atomic<int> seen[97]{};
        int result[97]{};
        for (int step = 1; step <= 1500; ++step) {
            const int n = (step * 31) % 98;
            pool.parallel_for(n, [&](int task, int tid) {
                if (task < 0 || task >= n || tid < 0 || tid >= threads || seen[task].fetch_add(1)) std::exit(1);
                if ((task + step) % 19 == 0) std::this_thread::yield();
                result[task] = step * 100 + task;
            });
            for (int i = 0; i < n; ++i) {
                if (seen[i].exchange(0) != 1 || result[i] != step * 100 + i) std::exit(1);
            }
        }
    }
}

// CPU workers can read the pinned latent rows while their caller queues
// CUDA work. No worker may outlive the references passed to parallel_for.
void compare_pool() {
    using namespace lamina::nemochonk;
    for (int threads : {1, 4}) {
        CpuPool pool(threads);
        const auto caller = std::this_thread::get_id();
        int launches = 0;
        for (int n : {0, 1, 3, 8, 64}) {
            std::atomic<int> finished{0};
            auto task = [&](int, int) { ++finished; };
            const int before = launches;
            pool.parallel_for(n, task, [&] {
                if (std::this_thread::get_id() != caller) std::exit(1);
                ++launches;
            });
            if (launches != before + 1 || finished != n) std::exit(1);
        }
        if (threads == 1) continue;
        std::atomic<int> finished{0};
        try {
            pool.parallel_for(64, [&](int, int) { ++finished; }, [] { throw std::runtime_error("launch failed"); });
            std::exit(1);
        } catch (const std::runtime_error&) {
            if (finished != 64) std::exit(1);
        }
        pool.parallel_for(5, [&](int, int) { ++finished; });
        if (finished != 69) std::exit(1);
    }
}

// Four queries stay on the warp indexer and single-block selector. Compare
// those results with the tiled prompt path and the parallel decode selector.
// All paths work in FP32 and agree bitwise, but one: from 32 queries on, the
// FP8 cache is read by flash_mqa_fp8_kernel, on FP16 tensor cores. The queries
// here are exact in FP16, as FP8 keys and values are, so what that kernel may
// differ by is the rounding of the softmax weights to FP16: 2^-11 of a weight,
// or 2^-25 of the largest one where that is more. An output is a weighted mean
// of values up to `peak`, so it moves by no more than (2^-11 + top * 2^-25) *
// peak. Weights round up and down alike, so with many keys the errors cancel:
// the RMS over all outputs is held to 2^-11 * peak / sqrt(keys), which shows a
// key left out or a wrong scale where the bound for one output may not.
void compare_attention(cudaStream_t stream, bool fp8) {
    using namespace lamina::nemochonk;
    constexpr int cap = 262144, batch = 32, top = 2048;
    constexpr size_t bytes = batch * 4096 * sizeof(float);
    lamina::core::DeviceBuffer cache, scratch, work, pos, input, flat, out, zero;
    std::vector<int> positions(cap);
    for (int i = 0; i < cap; ++i) positions[i] = i;
    std::mt19937 rng(573);
    std::vector<float> data(4096 * 512);
    for (auto& f : data) f = float(int(rng() % 4096) - 2048) / 1024.f;
    if (!cache.alloc(size_t(cap) * (fp8 ? kFp8RowBytes : 1280)) || !scratch.alloc(attention_scratch_bytes(cap)) ||
        !work.alloc(sizeof(Work)) || !input.alloc(data.size() * sizeof(float)) || !flat.alloc(bytes) ||
        !pos.alloc(positions.size() * sizeof(int)) || !out.alloc(bytes) || !zero.alloc(batch * 4 * sizeof(float)))
        std::exit(1);
    check(cudaMemcpyAsync(input.get(), data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(pos.get(), positions.data(), positions.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(zero.get(), 0, batch * 4 * sizeof(float), stream));
    // Queries 1/16 as large weigh all keys nearly alike; the others mostly pick one.
    std::vector<float> small(data.begin(), data.begin() + batch * 4096);
    for (float& f : small) f /= 16.f;
    check(cudaMemcpyAsync(flat.get(), small.data(), bytes, cudaMemcpyHostToDevice, stream));
    auto x = input.as<float>();
    for (int i = 0; i < cap; i += 2048)
        attention_store(pos.as<int>() + i, x + i, x + 524288 + i, x + 1048576 + i, cache.as<uint16_t>(), 2048, stream,
                        fp8);
    std::vector<float> ref(batch * 4096), got(ref.size());
    for (int ctx : {40, top, 2059, 32767, 32769, 65539, 149001, cap}) {
        const int bucket = ctx == 149001 ? cap : ctx;
        for (int mode = 0; mode < 4; ++mode) {
            // Zero head weights force equal scores, including the top-k boundary.
            const bool ties = mode & 1;
            const float* weights = ties ? zero.as<float>() : x + 1500000;
            const float* queries = mode & 2 ? flat.as<float>() : x;
            auto run = [&](int r, int count) {
                attention(pos.as<int>() + ctx - batch + r, cap, bucket, queries + r * 4096, x + 256 * r,
                          x + 524288 + 256 * r, x + 1320000 + 512 * r, x + 1048576 + 128 * r, weights + r * 4,
                          cache.as<uint16_t>(), scratch.get(), out.as<float>() + 4096 * r, stream, count, fp8,
                          work.as<Work>());
            };
            for (int r = 0; r < batch; r += 4) run(r, 4);
            check(cudaMemcpyAsync(ref.data(), out.get(), bytes, cudaMemcpyDeviceToHost, stream));
            for (int n : {batch, 1, 2, 3}) {
                const int first = batch - n;
                check(cudaMemsetAsync(out.get(), 0xff, bytes, stream));
                run(first, n);
                check(cudaMemcpyAsync(got.data(), out.get(), bytes, cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                const bool half = fp8 && n >= 32;
                constexpr float peak = 2.f * 17 / 16;   // the data's largest value, rounded to FP8
                const float bound = half ? (0x1p-11f + top * 0x1p-25f) * peak : 0.f;
                double sum = 0;
                for (size_t i = first * 4096; i < got.size(); ++i) {
                    const float off = std::fabs(got[i] - ref[i]);
                    if (!std::isfinite(got[i]) ||
                        (half ? !(off <= bound) : std::memcmp(&got[i], &ref[i], sizeof(float)) != 0)) {
                        std::fprintf(stderr,
                                     "Attention fp8=%d ctx=%d ties=%d flat=%d rows=%d i=%zu expected %a got %a\n", fp8,
                                     ctx, ties, mode >> 1, n, i, ref[i], got[i]);
                        std::exit(1);
                    }
                    sum += double(off) * off;
                }
                const double rms = std::sqrt(sum / (n * 4096.)), most = 0x1p-11 * peak / std::sqrt(std::min(ctx, top));
                if (half && rms > most) {
                    std::fprintf(stderr, "Attention fp8=1 ctx=%d ties=%d flat=%d rows=%d RMS %g above %g\n", ctx, ties,
                                 mode >> 1, n, rms, most);
                    std::exit(1);
                }
            }
        }
    }
}

// Remote rows may be interspersed with local results in an arbitrary
// top-k order. The fused decode gather must not change the FMA order.
void compare_decode(cudaStream_t stream) {
    using namespace lamina::nemochonk;
    constexpr int slots = kMaxVerify * kTopK;
    constexpr size_t bytes = slots * kExpertLatent * sizeof(float);
    std::mt19937 gen(920);
    std::vector<float> ordered(slots * kExpertLatent), remote(ordered.size()), weights(slots);
    for (float& v : ordered) v = float(int(gen() % 10000) - 5000) / 1337.f;
    for (float& v : weights) v = float(gen() % 10000) / 10000.f;
    DecodeRows rows;
    int cursor = 0;
    for (int i = slots - 1; i >= 0; --i) {
        if (i % 3 == 0) continue;
        std::copy_n(ordered.data() + i * kExpertLatent, kExpertLatent, remote.data() + cursor * kExpertLatent);
        rows.remote[i] = ++cursor;
    }
    lamina::core::DeviceBuffer local, dremote, dw, ref, out;
    if (!local.alloc(bytes) || !dremote.alloc(bytes) || !dw.alloc(slots * sizeof(float)) || !ref.alloc(bytes / kTopK) ||
        !out.alloc(bytes / kTopK))
        std::exit(1);
    check(cudaMemcpyAsync(local.get(), ordered.data(), bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dremote.get(), remote.data(), bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dw.get(), weights.data(), slots * sizeof(float), cudaMemcpyHostToDevice, stream));
    mix_partials(dw.as<float>(), local.as<float>(), ref.as<float>(), kMaxVerify, stream);
    for (int slot = 0; slot < slots; ++slot) {
        if (rows.remote[slot])
            check(cudaMemsetAsync(local.as<float>() + slot * kExpertLatent, 0, kExpertLatent * sizeof(float), stream));
    }
    mix_decode(dw.as<float>(), local.as<float>(), dremote.as<float>(), rows, out.as<float>(), kMaxVerify, stream);
    std::vector<float> expected(kMaxVerify * kExpertLatent), actual(expected.size());
    check(cudaMemcpyAsync(expected.data(), ref.get(), bytes / kTopK, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(actual.data(), out.get(), bytes / kTopK, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (std::memcmp(expected.data(), actual.data(), bytes / kTopK)) {
        std::fprintf(stderr, "Fused decode mismatch\n");
        std::exit(1);
    }
}

template <typename Record>
void benchmark_layer_graphs(cudaStream_t stream, const char* label, int rows, int layers, Record record) {
    cudaGraphExec_t exec[2]{};
    for (int i = 0; i < 2; ++i) {
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < layers; ++l) record(l, i != 0);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec[i], graph, 0));
        check(cudaGraphDestroy(graph));
        for (int j = 0; j < 8; ++j) check(cudaGraphLaunch(exec[i], stream));
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    float times[2][5]{};
    constexpr int repeats = 50;
    for (int trial = 0; trial < 5; ++trial) {
        for (int order = 0; order < 2; ++order) {
            const int i = (trial + order) % 2;
            check(cudaEventRecord(start, stream));
            for (int j = 0; j < repeats; ++j) check(cudaGraphLaunch(exec[i], stream));
            check(cudaEventRecord(stop, stream));
            check(cudaEventSynchronize(stop));
            check(cudaEventElapsedTime(&times[i][trial], start, stop));
        }
    }
    for (auto& t : times) std::sort(t, t + 5);
    constexpr float us_per_ms = 1000.f;
    std::printf("%s, %d rows: %.2f -> %.2f us/layer (CUDA graph)\n", label, rows,
                times[0][2] * us_per_ms / (repeats * layers), times[1][2] * us_per_ms / (repeats * layers));
    for (auto e : exec) check(cudaGraphExecDestroy(e));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}

// Use the projection shapes and weight layouts of the IQ3 and MXFP4 Nano models.
void compare_gdp_projections(cudaStream_t stream, bool q8_weights, bool benchmark) {
    using namespace lamina::nemochonk;
    constexpr int max_rows = 8;
    constexpr int outputs[] = {3072, 9216, 4608, 1536, 72, 24};
    const int types[] = {GgmlType::IQ3_S,   GgmlType::IQ3_S,   GgmlType::IQ3_XXS,
                         GgmlType::IQ3_XXS, GgmlType::IQ3_XXS, GgmlType::IQ3_XXS};
    constexpr int max_layers = 4;
    const int layers = benchmark ? max_layers : 1;
    lamina::core::DeviceBuffer work, state, snapshots, x, params, weights[kNemoSoaJobs];
    constexpr size_t conv_values = 9216 * 4;
    if (!work.alloc(sizeof(Work)) || !state.alloc(sizeof(DeltaState)) ||
        !snapshots.alloc(sizeof(Recurrent) * kMaxVerify) || !x.alloc(max_rows * kWidth * sizeof(float)) ||
        !params.alloc(conv_values * sizeof(float)))
        std::exit(1);
    auto* w = work.as<Work>();
    auto* s = state.as<DeltaState>();
    auto* hist = snapshots.as<Recurrent>();
    float* results[] = {w->delta.q, w->delta.k, w->delta.v, w->delta.gate, w->delta.beta, w->delta.decay};
    const int count = q8_weights ? 4 : kNemoSoaJobs;
    NemoSoaJob jobs[max_layers][kNemoSoaJobs]{};
    std::mt19937 rng(85);
    for (int j = 0; j < kNemoSoaJobs; ++j) {
        const int type = q8_weights ? GgmlType::Q8_0 : types[j];
        const size_t row = iq_row_bytes(type, kWidth);
        const size_t size = row * outputs[j];
        const size_t stride = row * (j < count ? (outputs[j] + 31) / 32 * 32 : outputs[j]);
        std::vector<uint8_t> raw(size);
        for (auto& b : raw) b = uint8_t(rng());
        const size_t block = q8_weights ? lamina::kQ8_0Bytes : iq_row_bytes(type, 256);
        for (size_t off = 0; off < size; off += block) raw[off + 1] = 0x14;
        lamina::core::DeviceBuffer input;
        if (!input.alloc(size) || !weights[j].alloc(stride * layers)) std::exit(1);
        check(cudaMemcpyAsync(input.get(), raw.data(), size, cudaMemcpyHostToDevice, stream));
        for (int l = 0; l < layers; ++l) {
            auto* dst = weights[j].as<uint8_t>() + stride * l;
            if (j < count) nemo_repack_iq_soa(type, input.get(), dst, kWidth, int(stride / row), stream, outputs[j]);
            else check(cudaMemcpyAsync(dst, input.get(), size, cudaMemcpyDeviceToDevice, stream));
            jobs[l][j] = {dst, results[j], type, outputs[j]};
        }
        check(cudaStreamSynchronize(stream));
    }
    std::vector<float> values(conv_values);
    for (float& v : values) v = -float(1 + rng() % 100) / 100.f;
    check(cudaMemcpy(params.get(), values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (float& v : values) v = float(int(rng() % 2000) - 1000) / 2000.f;
    check(cudaMemcpy(x.get(), values.data(), max_rows * kWidth * sizeof(float), cudaMemcpyHostToDevice));
    DeltaWeights d{};
    d.conv_q = d.conv_k = d.conv_v = params.as<float>();
    d.ssm_a = d.dt_bias = d.o_norm = params.as<float>();
    const auto project = [&](int l, int rows, bool fused) {
        native_quantize_q8_1(x.as<float>(), w->q8_1, kWidth, rows, stream);
        for (int j = fused ? count : 0; j < kNemoSoaJobs; ++j) {
            const auto& job = jobs[l][j];
            if (j < count) nemo_iq_mmvq_soa(job.type, job.weights, w->q8_1, job.out, kWidth, job.outputs, rows, stream);
            else native_mmvq(job.type, job.weights, w->q8_1, job.out, kWidth, job.outputs, rows, stream);
        }
        if (fused) nemo_iq_mmvq_soa_jobs(jobs[l], count, w->q8_1, kWidth, rows, stream);
    };
    for (int rows : {1, 3, 4, max_rows}) {
        auto run = [&](bool fused) {
            const bool save = rows <= kMaxVerify;
            std::vector<float> result;
            auto read = [&](const void* src, size_t bytes) {
                const size_t off = result.size();
                result.resize(off + bytes / sizeof(float));
                check(cudaMemcpyAsync(result.data() + off, src, bytes, cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
            };
            check(cudaMemsetAsync(s, 0, sizeof(DeltaState), stream));
            if (fused && save) {
                cudaGraph_t graph;
                cudaGraphExec_t exec;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                project(0, rows, true);
                check(cudaStreamEndCapture(stream, &graph));
                check(cudaGraphInstantiate(&exec, graph, 0));
                check(cudaGraphLaunch(exec, stream));
                check(cudaStreamSynchronize(stream));
                check(cudaGraphExecDestroy(exec));
                check(cudaGraphDestroy(graph));
            } else {
                project(0, rows, fused);
            }
            for (int j = 0; j < kNemoSoaJobs; ++j) read(results[j], rows * outputs[j] * sizeof(float));
            delta_product(d, w, s, rows, -10.f, 1.e-6f, stream, {save ? hist : nullptr, 0});
            read(w->delta.y, rows * 1536 * sizeof(float));
            read(s, sizeof(DeltaState));
            if (save)
                for (int r = 0; r < rows; ++r) read(&hist[r].layers[0], sizeof(DeltaState));
            return result;
        };
        const auto ref = run(false);
        const auto actual = run(true);
        if (std::memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)) ||
            !std::all_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v); })) {
            std::fprintf(stderr, "GDP projection, output or state mismatch (%s, %d rows)\n",
                         q8_weights ? "Q8_0" : "mixed IQ", rows);
            std::exit(1);
        }
        if (benchmark)
            benchmark_layer_graphs(stream, q8_weights ? "GDP Q8_0 projections" : "GDP mixed IQ projections", rows,
                                   layers, [&](int l, bool fused) { project(l, rows, fused); });
    }
}

void compare_gdp_recurrence(cudaStream_t stream, bool benchmark) {
    using namespace lamina::nemochonk;
    constexpr int saved_layer = kGdpLayers - 1;
    const int layers = benchmark ? 8 : 1;
    constexpr int widths[] = {3072, 9216, 4608, 1536, 72, 24};
    constexpr int input_count = 3072 + 9216 + 4608 + 1536 + 72 + 24;
    constexpr int taps = 4 * (3072 + 9216 + 4608);
    lamina::core::DeviceBuffer work, state, snapshots, input, params;
    if (!work.alloc(sizeof(Work)) || !state.alloc(layers * sizeof(DeltaState)) ||
        !snapshots.alloc((kMaxVerify - 1) * sizeof(Recurrent)) ||
        !input.alloc(kMaxVerify * input_count * sizeof(float)) ||
        !params.alloc((taps + 24 + 24 + 1536) * sizeof(float)))
        std::exit(1);
    auto* w = work.as<Work>();
    auto* s = state.as<DeltaState>();
    auto* hist = snapshots.as<Recurrent>();
    float* fields[] = {w->delta.q, w->delta.k, w->delta.v, w->delta.gate, w->delta.beta, w->delta.decay};
    std::mt19937 rng(475);
    auto values = [&](size_t count) {
        std::vector<float> v(count);
        for (float& f : v) f = (int(rng() % 2001) - 1000) * 0.00025f;
        return v;
    };
    const auto x = values(kMaxVerify * input_count);
    const auto initial = values(layers * sizeof(DeltaState) / sizeof(float));
    auto p = values(taps + 24 + 24 + 1536);
    for (int i = 0; i < 24; ++i) p[taps + i] = -0.1f - std::abs(p[taps + i]);
    check(cudaMemcpy(input.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(params.get(), p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
    const auto* coeff = params.as<float>();
    DeltaWeights d{};
    d.conv_q = coeff;
    d.conv_k = d.conv_q + 4 * 3072;
    d.conv_v = d.conv_k + 4 * 9216;
    d.ssm_a = coeff + taps;
    d.dt_bias = d.ssm_a + 24;
    d.o_norm = d.dt_bias + 24;
    auto record = [&](int rows, int layer, bool save, bool register_history) {
        int off = 0;
        for (int j = 0; j < 6; ++j) {
            const int count = rows * widths[j];
            check(cudaMemcpyAsync(fields[j], input.as<float>() + off, count * sizeof(float), cudaMemcpyDeviceToDevice,
                                  stream));
            off += kMaxVerify * widths[j];
        }
        delta_product(d, w, s + layer, rows, -0.1f, 1.e-6f, stream, {save ? hist : nullptr, saved_layer - layer},
                      register_history);
    };
    for (int rows = 1; rows <= kMaxVerify; ++rows) {
        for (bool save : {false, true}) {
            auto run = [&](bool register_history) {
                check(
                    cudaMemcpyAsync(s, initial.data(), initial.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
                for (int r = 0; r < kMaxVerify - 1; ++r)
                    check(cudaMemsetAsync(&hist[r].layers[saved_layer], 0x3e, sizeof(DeltaState), stream));
                record(rows, 0, save, register_history);
                std::vector<float> result;
                auto download = [&](const void* ptr, size_t count) {
                    const size_t offset = result.size();
                    result.resize(offset + count);
                    check(cudaMemcpyAsync(result.data() + offset, ptr, count * sizeof(float), cudaMemcpyDeviceToHost,
                                          stream));
                    check(cudaStreamSynchronize(stream));
                };
                download(w->delta.y, rows * 1536);
                download(s, sizeof(DeltaState) / sizeof(float));
                for (int r = 0; r < kMaxVerify - 1; ++r)
                    download(&hist[r].layers[saved_layer], sizeof(DeltaState) / sizeof(float));
                return result;
            };
            const auto ref = run(false);
            const auto actual = run(true);
            if (std::memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)) ||
                !std::all_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v); })) {
                std::fprintf(stderr, "GDP recurrence mismatch (%d tokens, verification %d)\n", rows, save);
                std::exit(1);
            }
            if (benchmark)
                benchmark_layer_graphs(stream, save ? "GDP recurrence with snapshots" : "GDP recurrence", rows, layers,
                                       [&](int l, bool register_history) { record(rows, l, save, register_history); });
        }
    }
}

void compare_dsa_projections(cudaStream_t stream, bool q8_weights, bool benchmark) {
    using namespace lamina::nemochonk;
    constexpr int max_rows = 8, max_layers = 4, cap = 4096;
    constexpr float eps = 1.e-5f;
    constexpr int outputs[] = {4096, 256, 256, 128, 4, 512};
    constexpr int mixed_types[] = {GgmlType::IQ2_S, GgmlType::IQ2_S, GgmlType::IQ3_XXS,
                                   GgmlType::BF16,  GgmlType::F32,   GgmlType::BF16};
    const int layers = benchmark ? max_layers : 1;
    lamina::core::DeviceBuffer work, norm, seed, cache, scratch, positions;
    lamina::core::DeviceBuffer weights[kNemoSoaJobs];
    if (!work.alloc(sizeof(Work)) || !norm.alloc((kWidth + 128) * sizeof(float)) ||
        !seed.alloc(cap * 256 * sizeof(float)) || !cache.alloc(cap * 1280) ||
        !scratch.alloc(attention_scratch_bytes(cap)) || !positions.alloc(cap * sizeof(int)))
        std::exit(1);
    auto* w = work.as<Work>();
    auto& a = w->mqa;
    float* result[] = {a.q, a.k, a.v, a.tmp, a.iw, a.iq};
    std::mt19937 rng(693);
    const auto random_float = [&] { return float(int(rng() % 2001) - 1000) / 2000.f; };
    std::vector<float> x(cap * 256);
    for (float& f : x) f = random_float();
    check(cudaMemcpy(seed.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(w->x, x.data(), max_rows * kWidth * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> affine(kWidth + 128);
    for (float& f : affine) f = 1.f + random_float() * 0.25f;
    check(cudaMemcpy(norm.get(), affine.data(), affine.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<int> pos(cap);
    for (int i = 0; i < cap; ++i) pos[i] = i;
    check(cudaMemcpy(positions.get(), pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice));

    NemoSoaJob jobs[max_layers][kNemoSoaJobs]{};
    bool soa[kNemoSoaJobs]{};
    for (int j = 0; j < kNemoSoaJobs; ++j) {
        const int type = q8_weights ? GgmlType::Q8_0 : mixed_types[j];
        const size_t row = type == GgmlType::F32 ? kWidth * sizeof(float) : iq_row_bytes(type, kWidth);
        const size_t bytes = row * outputs[j];
        soa[j] = j < 3 || (q8_weights && j != 4);
        std::vector<uint8_t> raw(bytes);
        if (type == GgmlType::F32) {
            for (size_t i = 0; i < bytes; i += sizeof(float)) {
                const float f = random_float();
                std::memcpy(raw.data() + i, &f, sizeof(f));
            }
        } else if (type == GgmlType::BF16) {
            for (size_t i = 0; i < bytes; i += sizeof(uint16_t)) {
                const float f = random_float();
                uint32_t bits;
                std::memcpy(&bits, &f, sizeof(bits));
                const uint16_t b = uint16_t(bits >> 16);
                std::memcpy(raw.data() + i, &b, sizeof(b));
            }
        } else {
            for (auto& b : raw) b = uint8_t(rng());
            const size_t block = q8_weights ? lamina::kQ8_0Bytes : iq_row_bytes(type, 256);
            for (size_t off = 0; off < bytes; off += block) raw[off + 1] = 0x14;
        }
        lamina::core::DeviceBuffer input;
        if (!input.alloc(bytes) || !weights[j].alloc(bytes * layers)) std::exit(1);
        check(cudaMemcpyAsync(input.get(), raw.data(), bytes, cudaMemcpyHostToDevice, stream));
        for (int l = 0; l < layers; ++l) {
            auto* dst = weights[j].as<uint8_t>() + bytes * l;
            if (soa[j]) nemo_repack_iq_soa(type, input.get(), dst, kWidth, outputs[j], stream);
            else check(cudaMemcpyAsync(dst, input.get(), bytes, cudaMemcpyDeviceToDevice, stream));
            jobs[l][j] = {dst, result[j], type, outputs[j]};
        }
        check(cudaStreamSynchronize(stream));
    }

    auto project = [&](int l, int rows, bool sparse, bool fuse) {
        auto single = [&](int j, const float* input) {
            const auto& job = jobs[l][j];
            if (soa[j]) nemo_iq_mmvq_soa(job.type, job.weights, w->q8_1, job.out, kWidth, job.outputs, rows, stream);
            else if (job.type == GgmlType::BF16)
                bf16_gemv_rows(input, static_cast<const uint16_t*>(job.weights), job.out, kWidth, job.outputs, rows,
                               stream);
            else if (job.type == GgmlType::F32)
                f32_gemv_rows(input, static_cast<const float*>(job.weights), job.out, kWidth, job.outputs, rows,
                              stream);
            else native_mmvq(job.type, job.weights, w->q8_1, job.out, kWidth, job.outputs, rows, stream);
        };
        native_quantize_q8_1(w->x, w->q8_1, kWidth, rows, stream);
        NemoSoaJob batch[kNemoSoaJobs];
        int count = 0;
        for (int j = 0; j < (sparse ? 5 : 4); ++j) {
            if (fuse && soa[j]) batch[count++] = jobs[l][j];
            else single(j, w->x);
        }
        if (count) nemo_iq_mmvq_soa_jobs(batch, count, w->q8_1, kWidth, rows, stream);
        layernorm_affine_rows(a.tmp, norm.as<float>() + kWidth, nullptr, rows, 128, eps, a.ik, stream);
        if (sparse) {
            layernorm_affine_rows(w->x, norm.as<float>(), nullptr, rows, kWidth, eps, a.tmp, stream);
            if (q8_weights) native_quantize_q8_1(a.tmp, w->q8_1, kWidth, rows, stream);
            single(5, a.tmp);
        }
    };

    for (int rows : {1, 3, 4, max_rows}) {
        for (int bucket : {2048, cap}) {
            const bool sparse = bucket > 2048;
            for (bool fp8 : {false, true}) {
                const size_t row_bytes = fp8 ? kFp8RowBytes : 1280;
                auto run = [&](bool fuse) {
                    // Restore the same prefix and use the same attention schedule in both runs.
                    check(cudaMemsetAsync(cache.get(), 0, cap * row_bytes, stream));
                    attention_store(positions.as<int>(), seed.as<float>(), seed.as<float>(), seed.as<float>(),
                                    cache.as<uint16_t>(), bucket - rows, stream, fp8);
                    project(0, rows, sparse, fuse);
                    attention(positions.as<int>() + bucket - rows, cap, bucket, a.q, a.k, a.v, a.iq, a.ik, a.iw,
                              cache.as<uint16_t>(), scratch.get(), a.y, stream, rows, fp8, w);
                    std::vector<float> y(rows * 4096);
                    std::vector<uint8_t> kv(bucket * row_bytes);
                    check(cudaMemcpyAsync(y.data(), a.y, y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    check(cudaMemcpyAsync(kv.data(), cache.get(), kv.size(), cudaMemcpyDeviceToHost, stream));
                    check(cudaStreamSynchronize(stream));
                    return std::make_pair(std::move(y), std::move(kv));
                };
                const auto [ref, ref_kv] = run(false);
                const auto [actual, actual_kv] = run(true);
                if (std::memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)) || ref_kv != actual_kv ||
                    !std::all_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v); })) {
                    std::fprintf(stderr, "DSA projection parity failed (%s, rows %d, bucket %d, FP8 %d)\n",
                                 q8_weights ? "Q8_0" : "mixed IQ", rows, bucket, fp8);
                    std::exit(1);
                }
            }
            if (benchmark) {
                const char* label = q8_weights ? (sparse ? "DSA Q8_0 sparse" : "DSA Q8_0 dense")
                                               : (sparse ? "DSA mixed IQ sparse" : "DSA mixed IQ dense");
                benchmark_layer_graphs(stream, label, rows, layers,
                                       [&](int l, bool fuse) { project(l, rows, sparse, fuse); });
            }
        }
    }
}

// A partial final stripe must see raw history from the preceding stripe.
// Compare the result and all recurrent state with short sequential calls.
void compare_history(cudaStream_t stream) {
    using namespace lamina::nemochonk;
    constexpr int count = 33;
    std::mt19937 rng(112);
    lamina::core::DeviceBuffer work, state, weights;
    constexpr int nw = 4 * 9216;
    if (!work.alloc(sizeof(Work)) || !state.alloc(sizeof(DeltaState)) || !weights.alloc(nw * 4)) std::exit(1);
    auto* w = work.as<Work>();
    auto* d = state.as<DeltaState>();
    std::vector<float> values(nw);
    for (float& x : values) x = -float(1 + rng() % 100) / 100.f;
    check(cudaMemcpy(weights.get(), values.data(), nw * 4, cudaMemcpyHostToDevice));
    DeltaWeights params{};
    params.conv_q = params.conv_k = params.conv_v = weights.as<float>();
    params.ssm_a = params.dt_bias = params.o_norm = weights.as<float>();
    auto run = [&](int chunk) {
        std::mt19937 gen(144);
        std::vector<float> y(count * 1536 + sizeof(DeltaState) / 4);
        check(cudaMemsetAsync(d, 0, sizeof(DeltaState), stream));
        for (int off = 0; off < count; off += chunk) {
            const int n = std::min(chunk, count - off);
            auto fill = [&](float* dst, int width, int seed) {
                gen.seed(seed);
                gen.discard(size_t(off) * width);
                std::vector<float> x(n * width);
                for (float& v : x) v = float(int(gen() % 2000) - 1000) / 2000.f;
                check(cudaMemcpyAsync(dst, x.data(), x.size() * 4, cudaMemcpyHostToDevice, stream));
                check(cudaStreamSynchronize(stream));
            };
            fill(w->delta.q, 3072, 1);
            fill(w->delta.k, 9216, 2);
            fill(w->delta.v, 4608, 3);
            fill(w->delta.gate, 1536, 4);
            fill(w->delta.beta, 72, 5);
            fill(w->delta.decay, 24, 6);
            delta_product(params, w, d, n, -10.f, 1.e-6f, stream, {});
            check(cudaMemcpyAsync(y.data() + off * 1536, w->delta.y, n * 1536 * 4, cudaMemcpyDeviceToHost, stream));
        }
        check(cudaMemcpyAsync(y.data() + count * 1536, d, sizeof(DeltaState), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return y;
    };
    const auto expected = run(16);
    const auto actual = run(count);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
            std::fprintf(stderr, "Recurrent history mismatch at %zu\n", i);
            std::exit(1);
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
// Check both projections and all tail lengths against the actual AVX2
// kernel. This is stricter than comparing greedy outputs after a move.
void compare_cold(int k, int n, cudaStream_t stream) {
    if (!cpu::cpu_avx2_ok()) return;
    constexpr int type = GgmlType::IQ3_XXS;
    constexpr int rows = 36;
    const size_t stride = iq_row_bytes(type, k), matrix = n * stride;
    const size_t act = k / 256 * lamina::kQ8KBytes;
    std::mt19937 rng(873);
    std::vector<uint8_t> w(2 * matrix), q(rows * act);
    for (auto& b : w) b = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += iq_row_bytes(type, 256)) w[i + 1] = 0x91 + rng() % 24;
    std::vector<float> x(k), ref(rows * n), out(rows * n);
    lamina::core::DeviceBuffer dw, dq, dy, dt;
    NemoColdTile tiles[8];
    if (!dw.alloc(w.size()) || !dq.alloc(q.size()) || !dy.alloc(out.size() * sizeof(float)) || !dt.alloc(sizeof(tiles)))
        std::exit(1);
    int r = 0;
    for (int i = 0; i < 8; ++i) {
        const size_t offset = (i % 2) * matrix;
        tiles[i] = {dw.as<uint8_t>() + offset, r, i + 1};
        for (int j = 0; j <= i; ++j, ++r) {
            for (float& f : x) f = r == 0 ? 0.f : float(int(rng() % 2000) - 1000) / 300.f;
            cpu::q8k_quant_avx2(x.data(), q.data() + r * act, k);
            const void* a = q.data() + r * act;
            float* y = ref.data() + r * n;
            cpu::iq256_rows(type, w.data() + offset, stride, k, &a, 1, &y, 0, n);
        }
    }
    check(cudaMemcpyAsync(dw.get(), w.data(), w.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dq.get(), q.data(), q.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dt.get(), tiles, sizeof(tiles), cudaMemcpyHostToDevice, stream));
    nemo_cold_iq3_xxs(dt.as<NemoColdTile>(), 8, dq.get(), k == 768, dy.as<float>(), stream);
    check(cudaMemcpyAsync(out.data(), dy.get(), out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i]) || std::memcmp(&ref[i], &out[i], sizeof(float))) {
            std::fprintf(stderr, "Q8_K K %d index %zu expected %a got %a\n", k, i, ref[i], out[i]);
            std::exit(1);
        }
    }
}
#endif
}   // namespace

int main(int argc, char** argv) {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const bool bench_dsa = argc == 2 && std::strcmp(argv[1], "--bench-dsa-projections") == 0;
    if (bench_dsa || (argc == 2 && std::strcmp(argv[1], "--test-dsa-projections") == 0)) {
        compare_dsa_projections(stream, false, bench_dsa);
        compare_dsa_projections(stream, true, bench_dsa);
        std::puts("DSA attention outputs and KV cache match bitwise");
        check(cudaStreamDestroy(stream));
        return 0;
    }
    const bool bench_recurrence = argc == 2 && std::strcmp(argv[1], "--bench-gdp-recurrence") == 0;
    if (bench_recurrence || (argc == 2 && std::strcmp(argv[1], "--test-gdp-recurrence") == 0)) {
        compare_gdp_recurrence(stream, bench_recurrence);
        std::puts("GDP recurrence outputs, live state and verification snapshots match bitwise");
        check(cudaStreamDestroy(stream));
        return 0;
    }
    const bool benchmark = argc == 2 && std::strcmp(argv[1], "--bench-gdp-projections") == 0;
    if (benchmark || (argc == 2 && std::strcmp(argv[1], "--test-gdp-projections") == 0)) {
        compare_gdp_projections(stream, false, benchmark);
        compare_gdp_projections(stream, true, benchmark);
        std::puts("GDP projections, mixer outputs, recurrent state and verification snapshots match bitwise");
        check(cudaStreamDestroy(stream));
        return 0;
    }
    for (int type : {GgmlType::IQ3_XXS, GgmlType::IQ2_S, GgmlType::IQ3_S}) compare(type, 3072, 513, 8, false, stream);
    for (int k : {768, 3072}) compare(GgmlType::Q8_0, k, 513, 8, false, stream);
    for (int rows : {8, 72, kNemoPromptRows}) {
        compare(GgmlType::IQ3_XXS, 768, 4096, 8, true, stream, rows);
        compare(GgmlType::IQ3_XXS, 4096, 768, 8, true, stream, rows);
    }
    for (int cols : {1, 2, 4, 8}) {
        compare(GgmlType::IQ3_XXS, 768, 4096, cols, true, stream);
        compare(GgmlType::IQ3_XXS, 4096, 768, cols, true, stream);
    }
#if defined(__x86_64__) || defined(_M_X64)
    compare_cold(768, 4096, stream);
    compare_cold(4096, 768, stream);
#endif
    for (int type : {GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_S})
        for (int width : {1536, 3072, 4096, 12288}) compare_mma(type, width, stream);
    compare_drain();
    compare_pool();
    compare_decode(stream);
    compare_history(stream);
    compare_attention(stream, true);
    compare_attention(stream, false);
    check(cudaStreamDestroy(stream));
    std::puts("NemoChonk integer MMA, packed dense, resident and staged expert projections, sparse attention passed");
}
