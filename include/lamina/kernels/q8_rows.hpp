// include/lamina/kernels/q8_rows.hpp - an attention cell in a q8_0 row (lamina/kernels/fa_q8.cuh): its values in int8,
// then a FP16 scale a block of kBlock values (llama.cpp's q8_0 rounding).  The row's size for host code too.
#pragma once

#include "lamina/kernels/hd.hpp"

#include <cstdint>

namespace lamina::kernels::q8_rows {

inline constexpr int kBlock = 32;   // values a scale

/// a cell's bytes for `hd` values
LAMINA_HD constexpr int64_t row_bytes(int64_t hd) { return hd + hd / kBlock * (int64_t) sizeof(uint16_t); }

}   // namespace lamina::kernels::q8_rows
