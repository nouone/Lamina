#pragma once

#include <cstddef>

// Dense Q8_0 products stored row by row, for the short batches NemoChonk decodes (1 to 4 rows).
//
// Ported from Alesha's NemoChonk engine (https://github.com/alesha-pro/Strata, MIT License):
// engine/src/nemochonk/nc_q8_smallk_sm86.cuh.
//
// Weights: int8 [n_out][n_in], then half scales [n_out][n_in / 32]: 34 bytes per 32 weights, as in GGUF.
// Activations: int8 [rows][n_in], then float scales [rows][n_in / 32]: 36 bytes per 32 values, as in Q8_1.
namespace lamina::kernels {

inline constexpr int kNemoQ8Rows = 4;
inline constexpr int kNemoQ8Jobs = 6;

struct NemoQ8Job {
    const void* weights;
    float* out;   // [rows][n_out]
    int n_out;
};

/// GGUF Q8_0 rows (n_in a multiple of 32) to the layout above. src and dst must not overlap.
void nemo_q8_rows_repack(const void* src, void* dst, int n_in, int n_out, void* stream);
/// Q8_1's rounding, after clamped_relu2 if `relu2`.
void nemo_q8_rows_pack(const float* x, void* act, int n_in, int rows, bool relu2, void* stream);
/// 1..kNemoQ8Jobs projections of the same activations in one launch.
void nemo_q8_rows_mul(const NemoQ8Job* jobs, int count, const void* act, int n_in, int rows, void* stream);
/// The INT8 tensor-core product for prompt chunks (n_in a multiple of 128). `packed` is nemo_tc_pack_act's.
void nemo_q8_rows_tc(const void* weights, const void* packed, float* y, int n_in, int n_out, int rows, void* stream);

}   // namespace lamina::kernels
