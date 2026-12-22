// include/lamina/kernels/gr_read_row.hpp - what a hyper-connection read takes of the kernels that write or steer the
// rows before it (the prompt path's gr_norm_rs and gr_write_norm_rs, a control vector's pass): each row's RMS norm, and
// the read's inject projection of the normalized rows (kernels/gr_read_row.cuh has the arithmetic).
#pragma once

#include <cstdint>

namespace lamina::kernels {

constexpr int kGrStreams = 4;   ///< the streams (hc) of every compiled shape
/// The floats a token's inject takes as parts[t][s][k]: output k's sum over stream s's columns, a stream's block
/// leaving its own; the write adds a token's hc parts in the streams' order.
constexpr int kGrInjectParts = kGrStreams * kGrStreams;

struct GrReadRow {
    const float* w_norm = nullptr;   ///< hc rows of n_embd; null: no read follows
    float eps = 0.0f;
    float* rs = nullptr;                  ///< [T][hc], the row scales rsqrt(mean of the row's squares + eps)
    uint16_t* xn16 = nullptr;             ///< [T][hc][n_embd], bf16(value * rs * w_norm)
    const uint16_t* w_inject = nullptr;   ///< BF16 [hc][hc * n_embd]; null: no inject
    float* parts = nullptr;               ///< T rows of kGrInjectParts
};

}   // namespace lamina::kernels
