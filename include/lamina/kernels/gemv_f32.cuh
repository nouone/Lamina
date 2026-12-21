// include/lamina/kernels/gemv_f32.cuh - the product of an F32 matrix and float rows, a warp an output (the MoE paths'
// routers, the card products' F32 matrices).  Each file's copy (an unnamed namespace).
#pragma once

#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

namespace lamina::kernels {
namespace {

constexpr int kGemvF32Block = 256;   // k_gemv_f32's block for callers without one of their own

/// y[t][i] = W[i] . x[t] for an F32 W [n_out][n_in] (n_in a multiple of 4, the rows 16-byte aligned), a warp a row
/// (grid (ceil(n_out / warps), T)), times `mul`
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out, float mul) {
    const int o = blockIdx.x * (int) (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (o >= n_out) return;
    const float acc = warp_dot_f32(W + (size_t) o * n_in, x + (size_t) blockIdx.y * n_in, n_in);
    if ((threadIdx.x & 31) == 0) y[(size_t) blockIdx.y * n_out + o] = acc * mul;
}

}   // namespace
}   // namespace lamina::kernels
