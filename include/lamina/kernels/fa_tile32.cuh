// include/lamina/kernels/fa_tile32.cuh - a tile's step of flash attention on the tensor cores for a block of 32 query
// rows: Hy4-flash's latent attention in prompt chunks and in decode (src/hy4/hy4_prompt.cuh) and Inkling 2's decode
// rows (src/inkling2/inkling2_kernels.cuh), which keep their queries' staging, their tiles' loads, the logits' bias and
// mask, and their outputs.  Block 256: warp w takes the rows of m-tile w & 1 and quarter w >> 1 of a tile's 32 cells
// in the scores, of the values in the outputs.  The queries' and cells' rows in shared memory P halves apart, padded so
// that ldmatrix's eight rows fall on distinct banks; the probabilities at kPPad halves a row.  Both files are
// fast-math: __expf is their expf.
#pragma once

#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>

#include <cmath>

namespace lamina::kernels::fa32 {

constexpr int kRows = 32;    // query rows a block
constexpr int kCells = 32;   // cells a tile
constexpr int kPPad = 40;    // a probability row, halves (80 bytes)

/// One tile of cells base .. base + 31 for this thread's rows rA (= (w & 1) * 16 + lane / 4) and rB = rA + 8: the
/// scores of the queries q against the cells k (rows of KS steps of 16 halves; unrolled by U), turned into logits by
/// logit(cell, sA, sB) (scaled and biased, -inf where the row sees no cell); the online max and sum (mA, lA, mB, lB:
/// the four lanes of a row, then the four quarters through red [max | sum][quarter][row]), from -inf with GUARD (a
/// running max of -inf rescales to 0), the probabilities into p as halves, and the outputs o rescaled and added P V:
/// this warp's NV pairs of 8-value tiles of the values v (rows P halves apart: the cells' own, or a tile of their
/// own).  A barrier before it (the tile written), none after: the caller's, before the tile or p is written again.
template <int P, int KS, int U, int NV, bool GUARD, class Logit>
__device__ __forceinline__ void step(const __half* q, const __half* k, const __half* v, __half* p,
                                     float (&red)[2][4][kRows], int base, Logit logit, float& mA, float& mB, float& lA,
                                     float& lB, float (&o)[2 * NV][4]) {
    static_assert(KS % 2 == 0 && P % 8 == 0 && P >= KS * 16,
                  "fa32::step: the scores' steps two at a time, over rows of 16-byte chunks that hold them");
    const int w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int li = lane >> 3, lr = lane & 7, tig = lane & 3;
    const int mt = w & 1, nt = w >> 1;
    const int rA = mt * 16 + (lane >> 2), rB = rA + 8;
    const __half* qrow = q + (mt * 16 + ((li & 1) << 3) + lr) * P + (li >> 1) * 8;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    const __half* krow = k + (nt * 8 + lr) * P + li * 8;
#pragma unroll U
    for (int kk = 0; kk < KS; kk += 2) {
        unsigned a0[4], a1[4], b[4];
        ldsm4(a0, qrow + kk * 16);
        ldsm4(a1, qrow + kk * 16 + 16);
        ldsm4(b, krow + kk * 16);
        mma16816(s, a0, b[0], b[1]);
        mma16816(s, a1, b[2], b[3]);
    }
    float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        logit(base + nt * 8 + 2 * tig + e, s[e], s[2 + e]);
        xA = fmaxf(xA, s[e]);
        xB = fmaxf(xB, s[2 + e]);
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
    if (tig == 0) {
        red[0][nt][rA] = xA;
        red[0][nt][rB] = xB;
    }
    __syncthreads();
    const float nA = fmaxf(mA, fmaxf(fmaxf(red[0][0][rA], red[0][1][rA]), fmaxf(red[0][2][rA], red[0][3][rA])));
    const float nB = fmaxf(mB, fmaxf(fmaxf(red[0][0][rB], red[0][1][rB]), fmaxf(red[0][2][rB], red[0][3][rB])));
    float aA, aB;
    if constexpr (GUARD) {
        aA = mA == -INFINITY ? 0.f : __expf(mA - nA);
        aB = mB == -INFINITY ? 0.f : __expf(mB - nB);
    } else {
        aA = __expf(mA - nA);
        aB = __expf(mB - nB);
    }
    const float p0A = s[0] == -INFINITY ? 0.f : __expf(s[0] - nA), p1A = s[1] == -INFINITY ? 0.f : __expf(s[1] - nA);
    const float p0B = s[2] == -INFINITY ? 0.f : __expf(s[2] - nB), p1B = s[3] == -INFINITY ? 0.f : __expf(s[3] - nB);
    const int pc = nt * 8 + 2 * tig;
    *reinterpret_cast<unsigned*>(p + rA * kPPad + pc) = h2(p0A, p1A);
    *reinterpret_cast<unsigned*>(p + rB * kPPad + pc) = h2(p0B, p1B);
    float sA = p0A + p1A, sB = p0B + p1B;
    sA += __shfl_xor_sync(0xffffffffu, sA, 1);
    sA += __shfl_xor_sync(0xffffffffu, sA, 2);
    sB += __shfl_xor_sync(0xffffffffu, sB, 1);
    sB += __shfl_xor_sync(0xffffffffu, sB, 2);
    if (tig == 0) {
        red[1][nt][rA] = sA;
        red[1][nt][rB] = sB;
    }
    __syncthreads();
    lA = lA * aA + ((red[1][0][rA] + red[1][1][rA]) + (red[1][2][rA] + red[1][3][rA]));
    lB = lB * aB + ((red[1][0][rB] + red[1][1][rB]) + (red[1][2][rB] + red[1][3][rB]));
    mA = nA;
    mB = nB;
#pragma unroll
    for (int j = 0; j < 2 * NV; ++j) {
        o[j][0] *= aA;
        o[j][1] *= aA;
        o[j][2] *= aB;
        o[j][3] *= aB;
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        unsigned a[4];
        ldsm4(a, p + (mt * 16 + ((li & 1) << 3) + lr) * kPPad + (2 * kt + (li >> 1)) * 8);
        const __half* vrow = v + (16 * kt + ((li & 1) << 3) + lr) * P + nt * (NV * 16) + (li >> 1) * 8;
#pragma unroll
        for (int n2 = 0; n2 < NV; ++n2) {
            unsigned b[4];
            ldsm4t(b, vrow + n2 * 16);
            mma16816(o[2 * n2], a, b[0], b[1]);
            mma16816(o[2 * n2 + 1], a, b[2], b[3]);
        }
    }
}

}   // namespace lamina::kernels::fa32
