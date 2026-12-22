// include/lamina/kernels/fa_q8.cuh - attention cells in q8_0 rows (q8_rows.hpp) for the tensor cores' FP16 tiles
// (fa_tile64.cuh's layout, kv_at): a cell's row holds its HD values in int8, then its HD / 32 blocks' FP16 scales
// (llama.cpp's q8_0 rounding: the scale amax / 127, each value round(x / scale)), so that 16 values, a block's half,
// are one 16-byte piece.  A tile's pieces go through cp.async into a raw stage; the thread that copied a piece turns it
// into the FP16 tile (no barrier between: it reads only what it copied) by byte permutes and FP16 arithmetic (pairs).
#pragma once

#include "lamina/kernels/fa_tile64.cuh"
#include "lamina/kernels/q8_rows.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace lamina::kernels::fa_q8 {

using q8_rows::kBlock;

/// a cell's bytes: HD values, then their blocks' scales
template <int HD> __host__ __device__ constexpr int row_bytes() { return (int) q8_rows::row_bytes(HD); }
/// a thread's 16-byte pieces of a tile of BC cells over THREADS threads
template <int HD, int BC, int THREADS> __host__ __device__ constexpr int pieces() {
    static_assert(BC * HD / 16 % THREADS == 0, "fa_q8: a tile's pieces over the block");
    return BC * HD / 16 / THREADS;
}

/// Four signed values (a word's bytes, the first lowest) times the FP16 scale d as two FP16 pairs: each byte biased
/// into the mantissa of 1024 (1024 + v + 128), less 1152, times d.  The int8 times an FP16 is exact before its one
/// rounding, so the values are float(v) * float(d) rounded to FP16 bit for bit, without int-to-float conversions
/// (a quarter of the ALU's rate).
__device__ __forceinline__ uint2 pairs(uint32_t w, __half2 d) {
    constexpr uint32_t kHigh1024 = 0x64646464u;   // (FP16 1024's high byte in each place)
    constexpr unsigned short kBias = 0x6480;      // FP16 1152: 1024 and the bias of 128
    const uint32_t u = w ^ 0x80808080u;           // each v + 128, unsigned
    const uint32_t a = __byte_perm(u, kHigh1024, 0x5150), b = __byte_perm(u, kHigh1024, 0x5352);
    const __half2 bias = __half2half2(__ushort_as_half(kBias));
    const __half2 lo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a), bias), d);
    const __half2 hi = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), d);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

/// Value i (of hd) of a row into q8_0 `row`: a warp's 32 lanes hold one block's values, lane i & 31 value i; the
/// block's scale written by its first lane
__device__ __forceinline__ void put(uint8_t* row, int hd, int i, float v) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    row[i] = (uint8_t) (int8_t) roundf(v * id);
    if (i % kBlock == 0) reinterpret_cast<__half*>(row + hd)[i / kBlock] = __float2half(d);
}

/// This thread's pieces of a tile's cells [0, n) (cell c's row at rows + c row_bytes) into `raw` [BC][HD] through
/// cp.async, their blocks' scales into d (a pair each); zeros past n
template <int HD, int BC, int THREADS>
__device__ __forceinline__ void load(uint8_t* raw, const uint8_t* rows, int n,
                                     __half2 (&d)[pieces<HD, BC, THREADS>()]) {
    constexpr int J = HD / 16;   // a cell's pieces
#pragma unroll
    for (int k = 0; k < pieces<HD, BC, THREADS>(); ++k) {
        const int i = (int) threadIdx.x + THREADS * k, c = i / J, j = i % J;
        uint8_t* dst = raw + c * HD + j * 16;
        if (c < n) {
            const uint8_t* row = rows + (size_t) c * row_bytes<HD>();
            cp_async16(dst, row + j * 16);
            d[k] = __half2half2(reinterpret_cast<const __half*>(row + HD)[j / 2]);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            d[k] = __half2half2(__ushort_as_half(0));
        }
    }
}

/// This thread's pieces of `raw` (load's, landed) into the FP16 tile `dst`, each value times its block's scale
template <int HD, int BC, int THREADS>
__device__ __forceinline__ void store(__half* dst, const uint8_t* raw, const __half2 (&d)[pieces<HD, BC, THREADS>()]) {
    constexpr int J = HD / 16;
#pragma unroll
    for (int k = 0; k < pieces<HD, BC, THREADS>(); ++k) {
        const int i = (int) threadIdx.x + THREADS * k, c = i / J, j = i % J;
        const uint4 r = *reinterpret_cast<const uint4*>(raw + c * HD + j * 16);
        const uint2 a = pairs(r.x, d[k]), b = pairs(r.y, d[k]), e = pairs(r.z, d[k]), f = pairs(r.w, d[k]);
        *reinterpret_cast<uint4*>(dst + fa64::kv_at<HD>(c, 2 * j)) = make_uint4(a.x, a.y, b.x, b.y);
        *reinterpret_cast<uint4*>(dst + fa64::kv_at<HD>(c, 2 * j + 1)) = make_uint4(e.x, e.y, f.x, f.y);
    }
}

}   // namespace lamina::kernels::fa_q8
