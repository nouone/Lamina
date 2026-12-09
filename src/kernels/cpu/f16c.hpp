// src/kernels/cpu/f16c.hpp - an fp16 value to a float through F16C, for the files compiled for AVX2 or AVX-512.
#pragma once

#include <immintrin.h>

#include <cstdint>

namespace lamina::kernels::cpu {
// internal linkage: each object keeps its own copy, compiled for its ISA (include/lamina/kernels/f16_bits.hpp)
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

}   // namespace
}   // namespace lamina::kernels::cpu
