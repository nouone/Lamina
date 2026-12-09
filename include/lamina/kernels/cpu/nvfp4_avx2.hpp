// include/lamina/kernels/cpu/nvfp4_avx2.hpp - AVX-2 multi-token dot products for NVFP4 expert rows, bit-exact
// against ggml-cpu's AVX2 vec_dot for every token.  See src/kernels/cpu/nvfp4_avx2.cpp.
#pragma once

#include <cstdint>

namespace lamina::kernels::cpu {

/// res[t] = row . a[t] for an NVFP4 row of n values against nt Q8_0 activations (ggml_vec_dot_nvfp4_q8_0's AVX2 bits)
void nvfp4_dots(const uint8_t* row, int n, const void* const* act, int nt, float* res);

}   // namespace lamina::kernels::cpu
