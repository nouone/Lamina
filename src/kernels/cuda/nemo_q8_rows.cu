// See nemo_q8_rows.hpp. Every lane reads whole 32-byte groups of one weight row, and all the input rows
// share that read. Changed from Alesha's kernels: float inputs with Lamina's Q8_1 rounding, and several
// projections in one launch.
#include "lamina/kernels/nemo_q8_rows.hpp"

#include "lamina/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace lamina::kernels {
namespace {

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("nemo_q8_rows: ") + what);
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemo_q8_rows ") + what + ": " + cudaGetErrorString(e));
}

struct Group {
    uint4 a, b;
};
static_assert(sizeof(Group) == 32);

struct JobTable {
    const Group* q[kNemoQ8Jobs];
    const __half* d[kNemoQ8Jobs];
    float* y[kNemoQ8Jobs];
    int n_out[kNemoQ8Jobs];
    int first[kNemoQ8Jobs];
};

// A pass reads each weight once, so the reads do not need L1.
__device__ __forceinline__ uint4 load_stream(const uint4* p) {
    uint4 a;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(p));
    return a;
}

__device__ __forceinline__ int dot16(uint4 a, uint4 b, int s) {
    s = __dp4a(int(a.x), int(b.x), s);
    s = __dp4a(int(a.y), int(b.y), s);
    s = __dp4a(int(a.z), int(b.z), s);
    return __dp4a(int(a.w), int(b.w), s);
}

__global__ void repack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ q, uint16_t* __restrict__ d,
                              size_t groups) {
    const size_t g = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (g >= groups) return;
    const int lane = threadIdx.x % 32;
    const uint8_t* block = src + g * 34;   // half d, int8 qs[32]
    q[g * 32 + lane] = block[2 + lane];
    if (lane == 0) d[g] = *reinterpret_cast<const uint16_t*>(block);
}

template <bool Relu2>
__global__ void pack_kernel(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: a warp is whole or idle
    float v = x[i];
    if constexpr (Relu2) {
        const float a = v > 0.0f ? 16.0f * tanhf(v * 0.0625f) : 0.0f;
        v = a * a;
    }
    __shared__ BlockQ8_1 tmp[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const Q81Code c = q8_1_warp_block(v, [&] { return tmp + warp; }, lane, lane == 0);
    q[i] = c.q;
    if (lane == 0) d[i >> 5] = __low2float(c.ds);
}

// `Lanes` lanes sum one output row.
template <int Rows, int Lanes, int Threads>
__global__ void __launch_bounds__(Threads) mul_kernel(const __grid_constant__ JobTable t, int count,
                                                      const Group* __restrict__ xq, const float* __restrict__ xd,
                                                      int nb) {
    int job = count - 1;
    while (int(blockIdx.x) < t.first[job]) --job;
    const int n_out = t.n_out[job];
    const int row = (int(blockIdx.x) - t.first[job]) * (Threads / Lanes) + threadIdx.x / Lanes;
    const int lane = threadIdx.x % Lanes;
    if (row >= n_out) return;
    const Group* q = t.q[job] + size_t(row) * nb;
    const __half* d = t.d[job] + size_t(row) * nb;
    float acc[Rows] = {};
    for (int b = lane; b < nb; b += Lanes) {
        const uint4 wa = load_stream(&q[b].a), wb = load_stream(&q[b].b);
        const float dw = __half2float(d[b]);
#pragma unroll
        for (int m = 0; m < Rows; ++m) {
            const int at = m * nb + b;
            const Group x = xq[at];
            acc[m] = fmaf(float(dot16(wb, x.b, dot16(wa, x.a, 0))), dw * xd[at], acc[m]);
        }
    }
    const unsigned mask = (~0u >> (32 - Lanes)) << (threadIdx.x & (32 - Lanes));
#pragma unroll
    for (int m = 0; m < Rows; ++m) {
        float v = acc[m];
#pragma unroll
        for (int r = Lanes / 2; r; r /= 2) v += __shfl_xor_sync(mask, v, r, Lanes);
        if (lane == 0) t.y[job][size_t(m) * n_out + row] = v;
    }
}

template <int Rows, int Lanes, int Threads>
void launch(JobTable& t, int count, const Group* xq, const float* xd, int nb, cudaStream_t s) {
    constexpr int per = Threads / Lanes;
    int blocks = 0;
    for (int i = 0; i < count; ++i) {
        t.first[i] = blocks;
        blocks += (t.n_out[i] + per - 1) / per;
    }
    mul_kernel<Rows, Lanes, Threads><<<blocks, Threads, 0, s>>>(t, count, xq, xd, nb);
}

template <int Rows> void select(JobTable& t, int count, const Group* xq, const float* xd, int nb, cudaStream_t s) {
    // Long rows (n_in 12288) keep more CTAs busy with fewer lanes to a row.
    if (nb > 192) launch<Rows, 8, 128>(t, count, xq, xd, nb, s);
    else launch<Rows, 32, 64>(t, count, xq, xd, nb, s);
}

__device__ __forceinline__ void mma32(int (&d)[4], int a, int b, int c, int e, int f, int g) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(f), "r"(g));
}

// The tensor-core product for prompt chunks: MT outputs by 8192 / MT tokens to a CTA. The CTAs that share weights
// are neighbours in the grid, so they run together and find the weights in L2.
template <int MT>
__global__ void __launch_bounds__(256) tc_kernel(const uint4* __restrict__ W, const __half* __restrict__ Wd, int nb,
                                                 const uint32_t* __restrict__ Xq, const float* __restrict__ Xd,
                                                 float* __restrict__ Y, int M, int N) {
    constexpr int NT = 8192 / MT, WX = NT / 32;
    const int bm = blockIdx.y * MT, bn = blockIdx.x * NT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = (warp / WX) * 32, wx = (warp % WX) * 32;
    const int g = lane >> 2, t = lane & 3;
    __shared__ uint32_t sA[2][MT][9];
    __shared__ float sAd[2][MT];
    __shared__ uint32_t sB[2][NT][9];
    __shared__ float sBd[2][NT];
    float acc[2][4][4] = {};
    uint2 scales = make_uint2(0, 0);

    // A group's reads start before the current group's products and are stored after them.
    constexpr int CT = NT == 64 ? 4 : 2;   // threads to a token
    const int ra = tid >> 1, ha = tid & 1;
    const int cb = tid / CT, hb = tid % CT;
    const bool ok_a = ra < MT && bm + ra < M, ok_b = bn + cb < N;
    uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
    float db = 0.0f;
    auto fetch = [&](int kb) {
        if (ok_a) {
            qa = W[(size_t(bm + ra) * nb + kb) * 2 + ha];
            if ((kb & 7) == 0 && kb + ha * 4 < nb)
                scales = *reinterpret_cast<const uint2*>(Wd + size_t(bm + ra) * nb + kb + ha * 4);
        }
        if (ok_b) {
            const uint32_t* p = Xq + (size_t(kb) * N + bn + cb) * 8 + hb * (8 / CT);
            if constexpr (CT == 4) {
                const uint2 v = *reinterpret_cast<const uint2*>(p);
                qb.x = v.x;
                qb.y = v.y;
            } else {
                qb = *reinterpret_cast<const uint4*>(p);
            }
            if (hb == 0) db = Xd[size_t(kb) * N + bn + cb];
        }
    };
    auto stage = [&](int s, int kb) {
        if (ra < MT) {
            uint32_t* o = sA[s][ra] + ha * 4;
            o[0] = qa.x;
            o[1] = qa.y;
            o[2] = qa.z;
            o[3] = qa.w;
            if (((kb >> 2) & 1) == ha) {
                const unsigned v = (kb & 2) ? scales.y : scales.x;
                sAd[s][ra] = __half2float(__ushort_as_half((unsigned short) (v >> ((kb & 1) * 16))));
            }
        }
        uint32_t* o = sB[s][cb] + hb * (8 / CT);
        o[0] = qb.x;
        o[1] = qb.y;
        if constexpr (CT == 2) {
            o[2] = qb.z;
            o[3] = qb.w;
        }
        if (hb == 0) sBd[s][cb] = db;
    };
    fetch(0);
    stage(0, 0);
    __syncthreads();
    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        if (kb + 1 < nb) fetch(kb + 1);
        uint32_t a[2][4];
        float ad0[2], ad1[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wy + mi * 16 + g, r1 = r0 + 8;
            a[mi][0] = sA[cur][r0][t];
            a[mi][1] = sA[cur][r1][t];
            a[mi][2] = sA[cur][r0][t + 4];
            a[mi][3] = sA[cur][r1][t + 4];
            ad0[mi] = sAd[cur][r0];
            ad1[mi] = sAd[cur][r1];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int bc = wx + ni * 8 + g;
            const uint32_t b0 = sB[cur][bc][t], b1 = sB[cur][bc][t + 4];
            const float bd0 = sBd[cur][wx + ni * 8 + 2 * t], bd1 = sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int d[4];
                mma32(d, int(a[mi][0]), int(a[mi][1]), int(a[mi][2]), int(a[mi][3]), int(b0), int(b1));
                acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
            }
        }
        if (kb + 1 < nb) stage(cur ^ 1, kb + 1);
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wy + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + wx + ni * 8 + 2 * t, c1 = c0 + 1;
            if (r0 < M && c0 < N) Y[size_t(c0) * M + r0] = acc[mi][ni][0];
            if (r0 < M && c1 < N) Y[size_t(c1) * M + r0] = acc[mi][ni][1];
            if (r1 < M && c0 < N) Y[size_t(c0) * M + r1] = acc[mi][ni][2];
            if (r1 < M && c1 < N) Y[size_t(c1) * M + r1] = acc[mi][ni][3];
        }
    }
}

}   // namespace

void nemo_q8_rows_repack(const void* src, void* dst, int n_in, int n_out, void* stream) {
    require(n_in > 0 && n_in % 32 == 0 && n_out > 0, "invalid repack shape");
    const size_t groups = size_t(n_in / 32) * n_out;
    auto* q = static_cast<uint8_t*>(dst);
    repack_kernel<<<unsigned((groups + 7) / 8), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src), q, reinterpret_cast<uint16_t*>(q + groups * 32), groups);
    check("repack");
}

void nemo_q8_rows_pack(const float* x, void* act, int n_in, int rows, bool relu2, void* stream) {
    require(n_in > 0 && n_in % 32 == 0 && rows > 0 && rows <= kNemoQ8Rows, "invalid activation shape");
    const int n = n_in * rows;
    auto* q = static_cast<int8_t*>(act);
    auto* d = reinterpret_cast<float*>(q + n);
    const auto s = static_cast<cudaStream_t>(stream);
    if (relu2) pack_kernel<true><<<(n + 255) / 256, 256, 0, s>>>(x, q, d, n);
    else pack_kernel<false><<<(n + 255) / 256, 256, 0, s>>>(x, q, d, n);
    check("pack");
}

void nemo_q8_rows_mul(const NemoQ8Job* jobs, int count, const void* act, int n_in, int rows, void* stream) {
    require(count > 0 && count <= kNemoQ8Jobs && n_in > 0 && n_in % 32 == 0, "invalid product shape");
    JobTable t{};
    for (int i = 0; i < count; ++i) {
        require(jobs[i].n_out > 0, "invalid output count");
        const auto* w = static_cast<const uint8_t*>(jobs[i].weights);
        t.q[i] = reinterpret_cast<const Group*>(w);
        t.d[i] = reinterpret_cast<const __half*>(w + size_t(n_in) * jobs[i].n_out);
        t.y[i] = jobs[i].out;
        t.n_out[i] = jobs[i].n_out;
    }
    const auto* xq = static_cast<const Group*>(act);
    const auto* xd = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + size_t(n_in) * rows);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (rows) {
        case 1: select<1>(t, count, xq, xd, n_in / 32, s); break;
        case 2: select<2>(t, count, xq, xd, n_in / 32, s); break;
        case 3: select<3>(t, count, xq, xd, n_in / 32, s); break;
        case 4: select<4>(t, count, xq, xd, n_in / 32, s); break;
        default: require(false, "1 to 4 rows");
    }
    check("product");
}

void nemo_q8_rows_tc(const void* weights, const void* packed, float* y, int n_in, int n_out, int rows, void* stream) {
    // The kernel reads four scales at a time.
    require(n_in > 0 && n_in % 128 == 0 && n_out > 0 && rows > 0, "invalid tensor-core shape");
    const int nb = n_in / 32;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* d = reinterpret_cast<const __half*>(w + size_t(n_in) * n_out);
    const auto* q = static_cast<const uint32_t*>(packed);
    const auto* qd = reinterpret_cast<const float*>(q + size_t(nb) * rows * 8);
    const auto s = static_cast<cudaStream_t>(stream);
    if (rows <= 64)
        tc_kernel<128><<<dim3(1, (n_out + 127) / 128), 256, 0, s>>>(reinterpret_cast<const uint4*>(w), d, nb, q, qd, y,
                                                                    n_out, rows);
    else
        tc_kernel<64><<<dim3((rows + 127) / 128, (n_out + 63) / 64), 256, 0, s>>>(reinterpret_cast<const uint4*>(w), d,
                                                                                  nb, q, qd, y, n_out, rows);
    check("tensor-core product");
}

}   // namespace lamina::kernels
