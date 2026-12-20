// include/lamina/kernels/fa_tile64.cuh - flash attention on the tensor cores for a block of 64 query rows, its tiles
// and a tile's step: the image encoder's attention (src/vision/cuda_encoder.cu), which keeps its queries' loads, its
// tiles' loads and its outputs; the K and V tiles' layout and loader are the qwen35 path's prompt attention's too
// (src/qwen35/q36_attn.cuh).  Block 256: warp w takes the rows of m-tile w & 3 and half w >> 2 of a tile's 32 cells
// in the scores, of the values in the outputs.  K and V tiles in shared memory: cell c's 16-byte chunk j at j ^ (c & 7)
// of the cell's S halves; the probabilities: row r's chunk j at j ^ ((r >> 1) & 3) (ldmatrix's eight rows on distinct
// banks).  Precise: expf.
#pragma once

#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace lamina::kernels::fa64 {

constexpr int kBc = 32;     // cells a tile
constexpr int kRows = 64;   // query rows a block

/// a K or V tile's cell c, 16-byte chunk j, in halves (S halves a cell)
template <int S> __device__ __forceinline__ int kv_at(int c, int j) { return c * S + ((j ^ (c & 7)) << 3); }
/// the probabilities' row r, 16-byte chunk j, in halves
__device__ __forceinline__ int p_at(int r, int j) { return r * kBc + ((j ^ ((r >> 1) & 3)) << 3); }

/// K and V in two stages each (S halves a cell), the probabilities, the m-tiles' two warps' maxima and sums
template <int S> struct __align__(16) Smem {
    static_assert(S % 64 == 0, "fa64: a cell's 16-byte chunks swizzle in eights (kv_at)");
    __half k[2][kBc * S];
    __half v[2][kBc * S];
    __half p[kRows * kBc];
    float red[2][2][kRows];   // [max | sum][the m-tile's warp: cells 0-15 | 16-31][row]
};

/// cells [0, n) of a head's K or V (D halves a cell, one after the other) into a tile through cp.async, zeros past
/// them (which the mask keeps out)
template <int D, int S> __device__ __forceinline__ void load_tile(__half* dst, const __half* src, int n) {
    static_assert(S % 64 == 0 && D % 8 == 0 && D <= S, "fa64::load_tile: a cell's 16-byte chunks within its stride");
    for (int i = (int) threadIdx.x; i < kBc * (D / 8); i += (int) blockDim.x) {
        const int c = i / (D / 8), j = i % (D / 8);
        __half* d = dst + kv_at<S>(c, j);
        if (c < n) cp_async16(d, src + (size_t) c * D + j * 8);
        else *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
    }
}

/// One tile, cells base .. base + 31 of stage `st`, for this thread's rows rA (= (w & 3) * 16 + lane / 4) and rB = rA
/// + 8: the scores (the queries as A fragments qa, KS steps of 16 values; K through ldmatrix), times `scale` where
/// keepA(cell) / keepB(cell) holds and -inf where not; the online max and sum (mA, lA, mB, lB; the four lanes of a row,
/// then the m-tile's other warp through sm.red), the probabilities into sm.p as halves, and the outputs o rescaled and
/// added P V: this warp's value pairs n2 < n_pairs (of NP) from 16-byte chunk c_first + 2 n2.  A barrier before it (the
/// stage written), none after: the caller's, before the stage or the probabilities are written again.
template <int S, int KS, int NP, class KeepA, class KeepB>
__device__ __forceinline__ void step(Smem<S>& sm, int st, int base, const unsigned (&qa)[KS][4], float scale,
                                     KeepA keepA, KeepB keepB, float& mA, float& mB, float& lA, float& lB,
                                     float (&o)[2 * NP][4], int c_first, int n_pairs) {
    const int w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31, tig = lane & 3;
    const int mt = w & 3, hf = w >> 2;
    const int rA = mt * 16 + (lane >> 2), rB = rA + 8;
    const int li = lane >> 3, lr = lane & 7;   // ldmatrix: this lane's matrix and row in it
    // scores: n-tiles 0 and 1 of this warp's 16 cells
    float s[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
    const __half* kt = sm.k[st];
    const int nc0 = hf * 16;
#pragma unroll
    for (int k = 0; k < KS; ++k) {
        unsigned b[4];
        ldsm4(b, kt + kv_at<S>(nc0 + ((li >> 1) << 3) + lr, 2 * k + (li & 1)));
        mma16816(s[0], qa[k], b[0], b[1]);
        mma16816(s[1], qa[k], b[2], b[3]);
    }
    // the mask, the tile's row maxima (the four lanes of a row, then the m-tile's other warp)
    float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int cell = base + nc0 + 8 * n + 2 * tig + e;
            s[n][e] = keepA(cell) ? s[n][e] * scale : -INFINITY;
            s[n][2 + e] = keepB(cell) ? s[n][2 + e] * scale : -INFINITY;
            xA = fmaxf(xA, s[n][e]);
            xB = fmaxf(xB, s[n][2 + e]);
        }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
    if (tig == 0) {
        sm.red[0][hf][rA] = xA;
        sm.red[0][hf][rB] = xB;
    }
    __syncthreads();
    const float nA = fmaxf(mA, fmaxf(sm.red[0][0][rA], sm.red[0][1][rA]));
    const float nB = fmaxf(mB, fmaxf(sm.red[0][0][rB], sm.red[0][1][rB]));
    const float aA = nA == -INFINITY ? 1.f : expf(mA - nA), aB = nB == -INFINITY ? 1.f : expf(mB - nB);
    // the probabilities (FP16 into shared memory) and their row sums
    float sA = 0.f, sB = 0.f;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const float p0A = s[n][0] == -INFINITY ? 0.f : expf(s[n][0] - nA);
        const float p1A = s[n][1] == -INFINITY ? 0.f : expf(s[n][1] - nA);
        const float p0B = s[n][2] == -INFINITY ? 0.f : expf(s[n][2] - nB);
        const float p1B = s[n][3] == -INFINITY ? 0.f : expf(s[n][3] - nB);
        sA += p0A + p1A;
        sB += p0B + p1B;
        const int c = nc0 + 8 * n + 2 * tig;   // the pair's first cell in the tile
        *reinterpret_cast<unsigned*>(sm.p + p_at(rA, c >> 3) + (c & 7)) = h2(p0A, p1A);
        *reinterpret_cast<unsigned*>(sm.p + p_at(rB, c >> 3) + (c & 7)) = h2(p0B, p1B);
    }
    sA += __shfl_xor_sync(0xffffffffu, sA, 1);
    sA += __shfl_xor_sync(0xffffffffu, sA, 2);
    sB += __shfl_xor_sync(0xffffffffu, sB, 1);
    sB += __shfl_xor_sync(0xffffffffu, sB, 2);
    if (tig == 0) {
        sm.red[1][hf][rA] = sA;
        sm.red[1][hf][rB] = sB;
    }
    __syncthreads();
    lA = lA * aA + sm.red[1][0][rA] + sm.red[1][1][rA];
    lB = lB * aB + sm.red[1][0][rB] + sm.red[1][1][rB];
    mA = nA;
    mB = nB;
    // values: this warp's pairs of 8-value tiles of its m-tile's rows
#pragma unroll
    for (int n = 0; n < 2 * NP; ++n) {
        o[n][0] *= aA;
        o[n][1] *= aA;
        o[n][2] *= aB;
        o[n][3] *= aB;
    }
    const __half* vt = sm.v[st];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        unsigned a[4];
        const int row = mt * 16 + ((li & 1) << 3) + lr;
        ldsm4(a, sm.p + p_at(row, 2 * k + (li >> 1)));
#pragma unroll
        for (int n2 = 0; n2 < NP; ++n2) {
            if (n2 < n_pairs) {
                unsigned b[4];
                ldsm4t(b, vt + kv_at<S>(16 * k + ((li & 1) << 3) + lr, c_first + 2 * n2 + (li >> 1)));
                mma16816(o[2 * n2], a, b[0], b[1]);
                mma16816(o[2 * n2 + 1], a, b[2], b[3]);
            }
        }
    }
}

}   // namespace lamina::kernels::fa64
