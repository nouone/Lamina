// src/kernels/cpu/swiglu.hpp - the CPU expert rows' SwiGLU, internal to src/kernels/cpu.
#pragma once

#include <cmath>

namespace lamina::kernels::cpu {
// internal linkage: each object (the pool, native_expert, tq_cpu, iq_avx2, iq_avx512, built for their own ISAs) keeps
// its own copy, where one inline copy the linker kept for all could be the AVX-512 object's, run on an AVX2 CPU
namespace {

/// silu(g) * u (--expert-math exact's is native_swiglu_exact)
inline float swiglu(float g, float u) { return (g / (1.f + std::exp(-g))) * u; }

}   // namespace
}   // namespace lamina::kernels::cpu
