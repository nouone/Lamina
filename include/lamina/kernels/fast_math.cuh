// include/lamina/kernels/fast_math.cuh - the instructions --use_fast_math makes of a float division, a reciprocal, a
// product and an exponential, written out: llama.cpp builds ggml-cuda with that flag, and a kernel that keeps
// ggml-cuda's arithmetic computes the same bits through these from a file of either mode.  Each flushes subnormal
// inputs and results to zero (.ftz), as the flag does.
#pragma once

#include <cuda_runtime.h>

namespace lamina::kernels {

/// `a / b`: div.approx.ftz
__device__ __forceinline__ float fdiv_fm(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

/// `1.0f / a`: rcp.approx.ftz
__device__ __forceinline__ float frcp_fm(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

/// `a * b`: mul.ftz
__device__ __forceinline__ float fmul_fm(float a, float b) {
    float r;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

/// `expf(a)` and `__expf(a)`: 2^(a log2 e) as mul.ftz and ex2.approx.ftz
__device__ __forceinline__ float fexp_fm(float a) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmul_fm(a, 1.44269504f)));
    return r;
}

}   // namespace lamina::kernels
