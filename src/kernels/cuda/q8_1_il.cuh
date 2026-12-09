// src/kernels/cuda/q8_1_il.cuh - the interleaved copy of 2..8 q8_1 activation columns (native_mmvq.hpp) as the
// multi-column dot products read it, for native_mmvq.cu and iq_kernels.cu.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/q8_1_block.hpp"
#include "lamina/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {
namespace {

// ---- writers: a kernel's output rows as q8_1 beside their floats (native_mmvq.hpp's Q81Out), native_quantize_q8_1's
// bytes and native_quantize_q8_1_il's copy: the block's absolute maximum by max (exact in any order), its scale
// __fdividef(amax, 127) - div.approx, what '/' is in the fast-math quantizer - kept finite, the codes by q8_1_quant,
// the sum by the codes.

// code word p (codes 4p .. 4p + 3) and, from p == 0, the scale and sum of block b of column c
__device__ __forceinline__ void q8_1_out_word(const Q81Out& o, int c, int b, int p, uint32_t w, half2 ds) {
    BlockQ8_1* const blk = static_cast<BlockQ8_1*>(o.q) + (std::size_t) c * o.nb + b;
    *reinterpret_cast<uint32_t*>(blk->qs + 4 * p) = w;
    if (o.il.bm != nullptr) {
        o.il.bm[(std::size_t) (8 * b + p) * o.cp + c] = (int) w;
        o.il.pm[(std::size_t) (p * o.nb + b) * o.cp + c] = (int) w;
    }
    if (p != 0) return;
    blk->ds = ds;
    if (o.il.d != nullptr) o.il.d[(std::size_t) b * o.cp + c] = __low2float(ds);
}
__device__ __forceinline__ uint32_t q8_1_pack(int8_t c0, int8_t c1, int8_t c2, int8_t c3) {
    return (uint32_t) (uint8_t) c0 | (uint32_t) (uint8_t) c1 << 8 | (uint32_t) (uint8_t) c2 << 16 |
           (uint32_t) (uint8_t) c3 << 24;
}

/// The warp's 32 values (lane l: value l) as block b of column c of `o`.  Every lane of the warp calls it.
__device__ __forceinline__ void q8_1_out_lanes(const Q81Out& o, int c, int b, float x, int lane) {
    float amax = fabsf(x);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
    const float d = q8_1_finite(__fdividef(amax, 127.0f));
    const int8_t q = q8_1_quant(x, d, amax);
    const half2 ds = q8_1_warp_ds(d, q);
    const int u = (int) (uint8_t) q;   // four lanes' codes as one word, on the first of them
    const int8_t q1 = (int8_t) __shfl_down_sync(0xffffffffu, u, 1), q2 = (int8_t) __shfl_down_sync(0xffffffffu, u, 2),
                 q3 = (int8_t) __shfl_down_sync(0xffffffffu, u, 3);
    if ((lane & 3) == 0) q8_1_out_word(o, c, b, lane >> 2, q8_1_pack(q, q1, q2, q3), ds);
}

// NC columns of the block-major (PM false) or position-major copy: u(b, p, o) = int p of q8_1 block b of every column,
// scales(b, o) = their scales
template <int NC, bool PM> struct Q81Il {
    static constexpr int CP = native_q8_1_il_cp(NC);
    const int* __restrict__ q;
    const float* __restrict__ d;
    int nb;   // blocks a column
    __device__ __forceinline__ void u(int b, int p, int (&o)[NC]) const {
        const int* s = q + std::size_t(PM ? p * nb + b : b * 8 + p) * CP;
        if constexpr (CP == 2) {
            const int2 a = *reinterpret_cast<const int2*>(s);
            o[0] = a.x;
            o[1] = a.y;
        } else {
            const int4 a = *reinterpret_cast<const int4*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const int4 e = *reinterpret_cast<const int4*>(s + 4);
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    }
    __device__ __forceinline__ void scales(int b, float (&o)[NC]) const {
        const float* s = d + std::size_t(b) * CP;
        if constexpr (CP == 2) {
            const float2 a = *reinterpret_cast<const float2*>(s);
            o[0] = a.x;
            o[1] = a.y;
        } else {
            const float4 a = *reinterpret_cast<const float4*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const float4 e = *reinterpret_cast<const float4*>(s + 4);
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    }
};

// One column's plain q8_1 blocks (36 bytes: the half2 scale and sum, then 32 codes) behind Q81Il's interface
struct Q81One {
    const uint8_t* __restrict__ x;
    __device__ __forceinline__ void u(int b, int p, int (&o)[1]) const {
        o[0] = reinterpret_cast<const int*>(x + std::size_t(b) * kQ8_1Bytes + 4)[p];
    }
    __device__ __forceinline__ void scales(int b, float (&o)[1]) const {
        o[0] = __low2float(*reinterpret_cast<const half2*>(x + std::size_t(b) * kQ8_1Bytes));
    }
};

// The activations a kernel for NC columns reads: one column's q8_1 blocks, 2+ columns' interleaved copy (nb blocks a
// column)
template <int NC, bool PM> __device__ __forceinline__ auto q8_1_cols(const void* xq, const float* xd, int nb) {
    if constexpr (NC == 1) return Q81One{static_cast<const uint8_t*>(xq)};
    else return Q81Il<NC, PM>{static_cast<const int*>(xq), xd, nb};
}

// The copy's parts inside the buffer native_q8_1_il_bytes sizes: bm, pm (int32) and d (float).
struct Q81IlParts {
    const int* bm;
    const int* pm;
    const float* d;
};
inline Q81IlParts q8_1_il_parts(const void* x_il, int n_in, int ncols) {
    const std::size_t words = std::size_t(n_in / 32) * 8 * std::size_t(native_q8_1_il_cp(ncols));
    const int* bm = static_cast<const int*>(x_il);
    return {bm, bm + words, reinterpret_cast<const float*>(bm + 2 * words)};
}

}   // namespace
}   // namespace lamina::kernels
