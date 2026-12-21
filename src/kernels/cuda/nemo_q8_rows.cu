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
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("nemo_q8_rows ") + what + ": " + cudaGetErrorString(e));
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
__global__ void __launch_bounds__(Threads)
mul_kernel(const __grid_constant__ JobTable t, int count, const Group* __restrict__ xq, const float* __restrict__ xd,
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

template <int Rows>
void select(JobTable& t, int count, const Group* xq, const float* xd, int nb, cudaStream_t s) {
    // Long rows (n_in 12288) keep more CTAs busy with fewer lanes to a row.
    if (nb > 192) launch<Rows, 8, 128>(t, count, xq, xd, nb, s);
    else launch<Rows, 32, 64>(t, count, xq, xd, nb, s);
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

}   // namespace lamina::kernels
