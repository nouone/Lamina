// include/lamina/kernels/q8_1_block.hpp - the q8_1 activation block as ggml has it, for host code and device code
// alike: host code sizes and steps through buffers of the blocks, the kernels write them (q8_1_finite.hpp).
#pragma once

#include "lamina/artifact/ggml_type.hpp"

#include <cuda_fp16.h>

#include <cstdint>

namespace lamina::kernels {

/// The q8_1 block as ggml has it (block_q8_1): the scale and the sum (the scale times the codes' sum) as halves, then
/// the codes
struct BlockQ8_1 {
    half2 ds;
    int8_t qs[kQ8Values];
};
static_assert(sizeof(BlockQ8_1) == kQ8_1Bytes && alignof(BlockQ8_1) == 4, "the q8_1 block");

}   // namespace lamina::kernels
