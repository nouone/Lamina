// include/lamina/kernels/ple.hpp - the PLE block's GPU half (`build_ple`, qwen4exp.cpp L1206-1293).
//
// One token, sixteen gathered rows of 160 -> a residual-stack update:
//
//     key       = grouped_norm(ple_key   @ emb)          hc_dim, per-stream RMS then a [n_embd,hc] gamma
//     query     = grouped_norm(hidden,   ple_norm_query)
//     value     = ple_value @ emb                        n_embd
//     s[c]      = sum_d(key[c]*query[c]) / sqrt(n_embd)
//     gate[c]   = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))     signed square root, then sigmoid
//     gated[c]  = value * gate[c]                        value broadcast over the hc streams
//     normalized= grouped_norm(gated, ple_norm_conv)     <-- THE CONV INPUT
//     conv      = sum_k kW[k][c] * padded[hist + t - (kern-1-k)*dil][c]
//     out       = hidden + gated + silu(conv)
//
// **`normalized` IS THE CONV INPUT, NOT THE GATED VALUES.**  The source pads `normalized` - the grouped_norm of
// the gated values, not the gated values themselves - and ggml's graph builds it that way; a reading that pads
// the gated values ("the padded gated values") is plausible and wrong.  This header takes the HISTORY OF
// NORMALIZED ROWS, which is what the state actually is.
//
// WHERE THE WEIGHTS LIVE, and the two different layouts in play.  `ple_conv1d.weight` has manifest shape
// [4, 10240] with ne0 = 4 fast, so ggml's flat index is `k + 4*c`; a (4, 10240) row-major array's flat index
// is `k*10240 + c`.  They are transposes, and the source's own view
// (`ggml_view_2d(tWc, 1, hc_dim, nb[1], k*nb[0])`) confirms which is meant.  `ple_key` and `ple_value` are
// [2560, n] with ne0 = 2560 fast, which IS the row-major orientation.
#pragma once

#include "lamina/core/geometry.hpp"

#include <cstdint>

namespace lamina::kernels {

/// Weights of the single PLE layer (`ple.layers = [1]`).  `blk.1.*` in the pack.
///
///   key                      `ple_key.weight` [n_embd, hc_dim]: its GGUF blocks (key_native_*) or BF16 (key_bf16)
///   value_bf16               `ple_value.weight` BF16 as raw bits, [n_embd, n_embd]
///   norm_key/query/conv      F32 [hc_dim], NO (1+w) folding - the same as `ssm_norm`
///   conv1d_f16               `ple_conv1d.weight` F16, GGML-NATIVE `kW[k + kern*c]`
struct PleWeights {
    const uint16_t* value_bf16 = nullptr;   // n_embd * n_embd
    const float* norm_key = nullptr;        // hc_dim
    const float* norm_query = nullptr;      // hc_dim
    const float* norm_conv = nullptr;       // hc_dim
    const uint16_t* conv1d_f16 = nullptr;   // PLE_CONV_KERNEL * hc_dim, flat index k + 4*c

    /// The key projection's GGUF blocks [n_embd, hc_dim] (an MMVQ format), retained through graph execution.
    const void* key_native_data = nullptr;
    int key_native_type = -1;
    /// The IQ model files keep `ple_key` in BF16 ([n_embd, hc_dim], `w[o*n_embd+i]`); when set it replaces the
    /// GGUF blocks above.
    const uint16_t* key_bf16 = nullptr;
};

/// Advance the row-fastest normalized history by one token: hist[r,c] = old_hist[r+1,c], then append
/// normalized[c] at row NG_HIST-1. One thread owns each channel, making the in-place shift well-defined.
/// hist and normalized must be nonnull, disjoint device regions of NG_HIST*hc_dim and hc_dim floats, hc_dim being
/// compiled shape `shape`'s hc x n_embd (core::kCompiledShapes; Flash-Next's NG_HC_DIM by default).
/// Async on stream, allocation-free and capture-safe. Throws on null or overlapping regions or another shape.
void ple_history_advance(float* hist, const float* normalized, void* stream, int shape = lamina::core::kShapeFlashNext);

}   // namespace lamina::kernels
