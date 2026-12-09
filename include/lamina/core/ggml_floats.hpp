// include/lamina/core/ggml_floats.hpp - a tensor's values as floats: F32, F16 and BF16 exactly, a quantized type
// through ggml's dequantizer (llama.cpp's reading of it) where ggml's blocks are this engine's (block_geometry).  What
// reads a tensor that way asks here: the pack's float forms, the draft layer's tensors, Inkling 2's floats, and the
// file checks of them; and what makes Q8_0 rows of a tensor or of floats (q8_0_rows.hpp's rounding, ggml's).
#pragma once

#include "lamina/core/gguf_loader.hpp"

#include <cstddef>
#include <cstdint>

namespace lamina::core {

/// Whether read_floats reads `type`.
bool floats_readable(uint32_t type);

/// `n` values (whole blocks) of a `type` tensor at `src` as floats into `out`; false for a type floats_readable
/// refuses.
bool read_floats(uint32_t type, const uint8_t* src, size_t n, float* out);

/// `rows` rows of `cols` values of a `type` tensor at `src` (whole blocks of its type and of Q8_0 a row) as Q8_0 rows
/// at `dst`, a row at a time on the calling thread; false for a type floats_readable refuses or rows of part blocks.
bool q8_0_rows(uint32_t type, const uint8_t* src, int64_t rows, int64_t cols, uint8_t* dst);

/// `rows` x `cols` floats as a Q8_0 matrix in `arena` (the rows over a few threads; kWeightPad zero bytes after it)
Mat q8_0_mat(WeightArena& arena, const float* w, int64_t rows, int64_t cols);

}   // namespace lamina::core
