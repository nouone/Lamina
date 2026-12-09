// include/lamina/kernels/order_key.cuh - a float's order as an unsigned, for the integer reductions and atomics
// (redux.sync, atomicMax): the sign bit set on a positive float, every bit flipped on a negative one, so the keys
// order as the floats do (0 below every float but a NaN; -0 below +0); and back.
#pragma once

#include <cuda_runtime.h>

namespace lamina::kernels {

__device__ __forceinline__ unsigned order_key(float f) {
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float order_key_float(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

}   // namespace lamina::kernels
