// include/lamina/kernels/gr_read_row.cuh - the end of a kernel that leaves one hyper-connection stream's row in
// registers: the row's norm for the next read, and that read's inject of it (gr_read_row.hpp).  A product of its own
// for the inject reads the whole normalized image again for hc numbers a token; summed where the image is made, it
// reads its weights alone, which stay in the L2.
#pragma once

#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/gr_read_row.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace lamina::kernels {

constexpr int kGrRowThreads = 256;   ///< a row's block: its sums' order, the row scale's bits

/// Shared memory of gr_read_row.
struct GrReadShared {
    float sum[32];
    float inject[kGrRowThreads / 32][kGrStreams];
};

/// Row `row` (t * hc + s) of N values: thread i's v[k] is value i + 256 k, `ss` the sum of its squares.
template <int N>
__device__ __forceinline__ void gr_read_row(const float (&v)[N / kGrRowThreads], float ss, int64_t row,
                                            const GrReadRow& o, GrReadShared& sh) {
    static_assert(N % kGrRowThreads == 0, "a row in whole strides");
    constexpr int PER = N / kGrRowThreads, H = kGrStreams;
    const int s = (int) (row % H);
    const float rs = rsqrtf(block_sum_wide(ss, sh.sum) / (float) N + o.eps);
    if (threadIdx.x == 0) o.rs[row] = rs;
    const uint16_t* wi = o.w_inject;
    float part[H] = {};
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int d = threadIdx.x + kGrRowThreads * k;
        const uint16_t q = bf16_from_f32(v[k] * rs * o.w_norm[s * N + d]);
        o.xn16[row * N + d] = q;
        if (wi != nullptr) {
            const float x = f32_from_bf16(q);
#pragma unroll
            for (int c = 0; c < H; ++c) part[c] = fmaf(x, f32_from_bf16(wi[(c * H + s) * N + d]), part[c]);
        }
    }
    if (wi == nullptr) return;
#pragma unroll
    for (int c = 0; c < H; ++c) {
        part[c] = warp_sum(part[c]);
        if ((threadIdx.x & 31) == 0) sh.inject[threadIdx.x >> 5][c] = part[c];
    }
    __syncthreads();
    if (threadIdx.x < H) {
        float y = 0.0f;
#pragma unroll
        for (int w = 0; w < kGrRowThreads / 32; ++w) y += sh.inject[w][threadIdx.x];
        o.parts[row * H + threadIdx.x] = y;
    }
}

/// Token t's inject for stream s of the parts gr_read_row left.
__device__ __forceinline__ float gr_inject(const float* parts, int64_t t, int s) {
    const float* p = parts + t * kGrInjectParts + s;
    return p[0] + p[kGrStreams] + p[2 * kGrStreams] + p[3 * kGrStreams];
}

}   // namespace lamina::kernels
