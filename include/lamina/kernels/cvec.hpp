// include/lamina/kernels/cvec.hpp - a control vector on the residual stream (core/control_vector.hpp loads it):
// llama.cpp's control vectors, applied where its qwen4exp graph calls build_cvec, after a layer's FFN write, with the
// projection mode of the cvec-hooks fork (github.com/Cudila/llama.cpp, branch cvec-hooks) beside its additive one.
//
// Each of the hc hyper-connection streams h of every token becomes
//
//     h + a - (h . u) u
//
// with the layer's two vectors [a, u]: the additive mode's vector in `a` (u zero), or the projection
// h - s (h . v) v of a unit direction v at strength s as u = sqrt(s) v (a zero).  Before it, the layer's pending FFN
// write R += (bo + partial) * 2 sigmoid(inj / hc), with the arithmetic of the read that would otherwise fold it in;
// after it, optionally, the next read's norm and inject, bitwise the prompt path's gr_write_norm_rs's.
#pragma once

#include "lamina/kernels/gr_read_row.hpp"

#include <cstdint>

namespace lamina::kernels {

struct CvecRows {
    float* R = nullptr;   ///< T tokens' stacks, token-major: hc streams of n_embd each
    int64_t T = 0;
    int64_t n_embd = 0, hc = 0;
    /// The layer's FFN write, applied first; null `bo`: R holds the layer's output already.
    const float* bo = nullptr;           ///< T rows of n_embd
    const uint16_t* partial = nullptr;   ///< FP16, T rows of n_embd added to bo (the second GPU's sums), or null
    const float* inj = nullptr;          ///< T rows of hc, or of kGrInjectParts with `inj_parts`
    bool inj_parts = false;              ///< `inj` holds the parts a prompt's norm kernels left (GrReadRow::parts)
    GrReadRow read;                      ///< the next read's norm and inject (null `w_norm`: none)
};

/// The kernel's geometry: a compiled shape's n_embd, 2560 or 2048 (the hyper-connection kernels' own).
bool cvec_supported(int64_t n_embd);

/// A layer's vectors `cv` ([a, u], 2 x n_embd floats on this device) on `rows`.  An unsupported geometry or a missing
/// buffer is refused (std::invalid_argument), a failed launch throws std::runtime_error (launch.hpp).
void cvec_apply(const CvecRows& rows, const float* cv, void* stream);

}   // namespace lamina::kernels
