// include/lamina/kernels/cpu/mxfp4_avx512.hpp - AVX-512 multi-token dot products of GGUF MXFP4 rows with Q8_0
// activations (ggml's block_mxfp4 and block_q8_0).
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::kernels::cpu {

/// out[t][r] = w_r . act[t] for rows [r0, r1) and any number of tokens, bit for bit ggml's AVX2 ggml_vec_dot_mxfp4_q8_0.
/// `n` is a multiple of 64, up to 4096. Call only where cpu_avx512_ok().
void mxfp4_rows512(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                   int r1);

}   // namespace lamina::kernels::cpu
