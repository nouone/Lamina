// tests/kernels/dequant_f16_test.cpp - the prompt path's device dequantizer (`dequant_f16`) against the artifact's
// validated CPU dequantizers (`lamina/artifact/dequant.hpp`), on one real tensor of every type the model uses.
//
//     dequant_f16_test SHARD1.gguf [SHARD2.gguf]
//
// For each type the CPU side reads: the first 4 rows of the first tensor of that type, each FP16 value within half an
// FP16 step of the CPU value (the products are the reference's, reordered at most, then rounded once).
#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/kernels/dequant_f16.hpp"
#include "lamina/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

bool cpu_block(int type, const uint8_t* b, float* out) {
    using namespace lamina;
    switch (type) {
        case 2: dequantize_q4_0(b, out); return true;
        case 6: dequantize_q5_0(b, out); return true;
        case 8: dequantize_q8_0(b, out); return true;
        case 11: dequantize_q3_K(b, out); return true;
        case 12: dequantize_q4_K(b, out); return true;
        case 13: dequantize_q5_K(b, out); return true;
        case 14: dequantize_q6_K(b, out); return true;
        case 20: dequantize_iq4_nl(b, out); return true;
        case 23: dequantize_iq4_xs(b, out); return true;
        case 42: dequantize_q2_0(b, out); return true;
        default: return false;
    }
}

constexpr int kMaxBlockElems = 256;

// Half an FP16 step at `v`: 2^-11 of it among the normal values, half the subnormals' step (2^-24) below 2^-14.
double half_step(double v) {
    const double a = std::fabs(v);
    return a < std::ldexp(1.0, -14) ? std::ldexp(1.0, -25) : std::ldexp(a, -11);
}

}   // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dequant_f16_test SHARD.gguf [SHARD2.gguf]\n");
        return 2;
    }
    std::map<int, bool> done;
    int fails = 0, checked = 0;
    for (int a = 1; a < argc; ++a) {
        lamina::GgufFile gguf(argv[a]);
        for (const auto& t : gguf.tensors()) {
            const int type = (int) t.type;
            int be = 0, bb = 0;
            if (done.count(type) || t.shape.size() != 2 || !lamina::block_geometry(t.type, be, bb) ||
                be > kMaxBlockElems)
                continue;
            const uint8_t* host = (const uint8_t*) gguf.tensor_data(t);
            float probe[kMaxBlockElems];
            if (!cpu_block(type, host, probe)) continue;
            const int64_t cols = (int64_t) t.shape[0];
            const int64_t rows = (std::min<int64_t>) (4, (int64_t) t.shape[1]);
            const int64_t row_bytes = cols / be * bb;
            void* d_blocks = nullptr;
            uint16_t* d_h = nullptr;
            cudaMalloc(&d_blocks, (size_t) (rows * row_bytes));
            cudaMalloc(&d_h, (size_t) (rows * cols) * 2);
            cudaMemcpy(d_blocks, host, (size_t) (rows * row_bytes), cudaMemcpyHostToDevice);
            lamina::kernels::dequant_f16(type, d_blocks, 0, rows, cols, d_h, nullptr);
            std::vector<uint16_t> gh((size_t) (rows * cols));
            cudaMemcpy(gh.data(), d_h, gh.size() * 2, cudaMemcpyDeviceToHost);
            cudaFree(d_blocks);
            cudaFree(d_h);
            std::vector<float> ref((size_t) (rows * cols));
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t b = 0; b < cols / be; ++b)
                    cpu_block(type, host + r * row_bytes + b * bb, ref.data() + r * cols + b * be);
            int64_t bad = 0;
            double worst = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double e = std::fabs((double) lamina::kernels::f32_from_f16(gh[i]) - ref[i]);
                const double step = half_step(ref[i]);
                if (e > step * (1 + 1e-6)) ++bad;
                worst = std::max(worst, e / step);
            }
            ++checked;
            done[type] = true;
            if (bad) ++fails;
            std::printf("type %2d  %-40s %lld x %lld: f16 %s (%lld off, worst %.3f of half a step)\n", type,
                        t.name.c_str(), (long long) rows, (long long) cols, bad ? "FAIL" : "ok", (long long) bad,
                        worst);
        }
    }
    std::printf("dequant_f16_test: %d types checked, %s\n", checked, fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
