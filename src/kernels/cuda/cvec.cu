// src/kernels/cuda/cvec.cu - see include/lamina/kernels/cvec.hpp.
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/cvec.hpp"
#include "lamina/kernels/gr_read_row.cuh"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace lamina::kernels {
namespace {

constexpr int THREADS = kGrRowThreads;

// one block per (token, stream) row, its values in registers between the write, the dot, the update and the norm; a
// template of the compiled shape (core/geometry.hpp), whose n_embd is a row
template <int SH> __global__ void __launch_bounds__(THREADS) cvec_kernel(CvecRows r, const float* __restrict__ cv) {
    constexpr int N = (int) lamina::core::kCompiledShapes[SH].n_embd, PER = N / THREADS;
    static_assert(N % THREADS == 0, "a row in whole strides");
    __shared__ GrReadShared sh;
    const int64_t row = blockIdx.x;   // t * hc + c
    const int64_t t = row / r.hc;
    const int c = (int) (row % r.hc);
    float* h = r.R + row * N;
    const float* a = cv;
    const float* u = cv + N;
    float x[PER];
    float dot = 0.0f;
    float sc = 0.0f;
    if (r.bo != nullptr) {
        const float inj = r.inj_parts ? gr_inject(r.inj, t, c) : r.inj[row];
        sc = 2.0f * sigmoid_rn(inj / (float) r.hc);
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int d = threadIdx.x + THREADS * k;
        float v = h[d];
        if (r.bo != nullptr) {
            const float b =
                r.partial ? r.bo[t * N + d] + __half2float(__ushort_as_half(r.partial[t * N + d])) : r.bo[t * N + d];
            v = fmaf(b, sc, v);
        }
        x[k] = v;
        dot += v * u[d];
    }
    dot = block_sum_wide(dot, sh.sum);
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int d = threadIdx.x + THREADS * k;
        const float v = fmaf(-dot, u[d], x[k] + a[d]);
        h[d] = v;
        x[k] = v;
        ss += v * v;
    }
    if (r.read.w_norm != nullptr) gr_read_row<N>(x, ss, row, r.read, sh);
}

}   // namespace

bool cvec_supported(int64_t n_embd) { return lamina::core::shape_of_width(n_embd) >= 0; }

void cvec_apply(const CvecRows& rows, const float* cv, void* stream) {
    if (rows.T < 1) return;
    const GrReadRow& read = rows.read;
    if (!cvec_supported(rows.n_embd) || rows.hc != kGrStreams || rows.R == nullptr || cv == nullptr ||
        (rows.bo != nullptr && rows.inj == nullptr) ||
        (read.w_norm != nullptr && (read.rs == nullptr || read.xn16 == nullptr)) ||
        (read.w_inject != nullptr && read.parts == nullptr))
        refuse("cvec_apply: unsupported geometry or missing buffers");
    lamina::core::with_shape(lamina::core::shape_of_width(rows.n_embd), [&](auto sh) {
        cvec_kernel<sh><<<(unsigned) (rows.T * rows.hc), THREADS, 0, (cudaStream_t) stream>>>(rows, cv);
    });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) cuda_failed("cvec_apply: %s", cudaGetErrorString(e));
}

}   // namespace lamina::kernels
