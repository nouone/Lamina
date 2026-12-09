// src/kernels/cuda/quantize_act.cu - quantize an activation the way ggml converts src1.
//
// `ggml_mul_mat` converts the ACTIVATION (src1) to the weight's `vec_dot_type` before the dot product, and a GPU kernel
// that reads ggml's blocks takes its activation in that form (quantize_act.hpp): Q8_0 for Q2_0, Q8_K for the K-quants
// and IQ4_XS (`quantize_q8_K` below).
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace lamina::kernels {
namespace {

constexpr int QK8_0 = 32;

// THE fp16 CONVERSION LIVES IN `lamina/kernels/f16_bits.hpp`, and this file used to carry its own copy.
//
// The private copy was wrong in a way no fixture here could see: it tested `if (exp >= 31)` to
// detect an out-of-range exponent, which conflates an f32 INF/NAN (raw exponent 255) with a FINITE value too
// large for fp16.  Every finite overflow - 1e30, 65536, 1e45 - came back as a NaN instead of saturating to
// inf, and this file's fixture is O(1) throughout, so it passed.  A numpy-generated oracle caught it on its
// first run.  Three copies of a converter whose failure mode is silent wrong bits was two copies too many.

/// The Q2_0 blob experts' quantizer (quantize_act.hpp): ggml's 34-byte Q8_0 blocks { fp16 d ; int8 qs[32] } and a
/// parallel fp32 scale array carrying the scale unrounded, which the kernels multiply by instead of the block's fp16
/// `d` (2^-11 apart, relatively).  Its rounding is the CPU Q2_0 kernels' (cpu/expert.hpp's act_quant: multiply by the
/// reciprocal, round half away from zero), not ggml's Q8_0 quantizer's (a division, `rint`).
// A warp a block, lane i on value i: the block's |max| is a max over the same values (0 for none above it, as the
// serial scan from 0 through fmaxf), so every byte is the per-thread loop's.
__global__ void quantize_q8_0_scaled_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                            float* __restrict__ scales, long long n_blocks) {
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int i = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    const float xi = x[b * QK8_0 + i];
    uint8_t* out = blocks + b * kQ8_0Bytes;

    float amax = fmaxf(0.0f, fabsf(xi));
    amax = warp_max(amax);
    // VERBATIM from `cpu/expert.cpp:144-145`, including the `amax > 0` guard, so the fp32 value written here
    // is bit-identical to the `s` the CPU path used.
    const float s = amax > 0.f ? amax / 127.f : 0.f;
    const float inv = s > 0.f ? 1.f / s : 0.f;
    if (i == 0) {
        scales[b] = s;
        const uint16_t d16bits = f16_from_f32(s);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    // VERBATIM from `cpu/expert.cpp:159-162`: reciprocal multiply, then `t + copysign(0.5, t)` truncated
    // toward zero, which is `lround`'s rule - round half away from zero.
    const float t = xi * inv;
    const float r = t + (t >= 0.f ? 0.5f : -0.5f);
    int v = (int) r;
    v = v < -127 ? -127 : (v > 127 ? 127 : v);
    out[2 + i] = (uint8_t) (int8_t) v;
}

// ===================== Q8_K =====================
//
// `block_q8_K` = { float d ; int8_t qs[256] ; int16_t bsums[16] } = 292 bytes, no padding
// (`static_assert` in ggml-common.h).  QK_K = 256.

constexpr int QK_K = 256;

/// ggml's `nearest_int` (ggml-quants.c L621), transcribed rather than replaced.
///
/// The magic number is 1.5 * 2^23: adding it forces the mantissa's integer part into the low bits, and the
/// mask/subtract recover it.  The reason it is transcribed and not written as `rintf` is that the two differ
/// on exact ties - and that is the whole point of the constant, so a "cleaner" rewrite would silently change
/// which way ties go.
__device__ __forceinline__ int nearest_int_dev(float fval) {
    const float val = fval + 12582912.0f;
    int i;
    memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

__global__ void quantize_q8_K_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks, long long n_blocks) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float* xb = x + b * QK_K;
    uint8_t* out = blocks + b * kQ8KBytes;
    float* d = (float*) out;
    int8_t* qs = (int8_t*) (out + 4);
    int16_t* bsums = (int16_t*) (out + 4 + QK_K);

    // `max` is the SIGNED value at the largest magnitude position, and the comparison is STRICTLY greater,
    // so a tie keeps the FIRST maximum - which is what `np.argmax` does in the reference transcription too.
    float max = 0.0f, amax = 0.0f;
    for (int j = 0; j < QK_K; ++j) {
        const float ax = fabsf(xb[j]);
        if (ax > amax) {
            amax = ax;
            max = xb[j];
        }
    }
    if (amax == 0.0f) {
        // ggml writes d = 0 and zeroes qs, then `continue`s - which LEAVES bsums UNWRITTEN.  A zeroed block
        // and an untouched one are indistinguishable to the dot product, but not to a byte comparison, so
        // this zeroes bsums as well and the parity test's reference does the same.  Recorded because it is a
        // deliberate divergence from the letter of the source.
        *d = 0.0f;
        for (int j = 0; j < QK_K; ++j) qs[j] = 0;
        for (int j = 0; j < QK_K / 16; ++j) bsums[j] = 0;
        return;
    }
    const float iscale = -127.0f / max;   // -127, NOT -128; see the header
    for (int j = 0; j < QK_K; ++j) {
        // `__fmul_rn`, NOT `iscale * xb[j]`.  ggml computes the product, ROUNDS IT TO F32, and then adds
        // 12582912.0f inside `nearest_int`.  Written as a plain expression, nvcc CONTRACTS the multiply into
        // the add as an FMA - which is a more accurate product but not the same one, and it flips the result
        // wherever the true product sits just off a .5 boundary.  The first version of this kernel differed
        // from the reference in 1 element of 524,288 for exactly this reason, and `__fmul_rn` pins the
        // rounding step the source actually performs.
        const int v = nearest_int_dev(__fmul_rn(iscale, xb[j]));
        qs[j] = (int8_t) min(127, v);   // MIN only - the source has no lower clamp
    }
    for (int j = 0; j < QK_K / 16; ++j) {
        int sum = 0;
        for (int ii = 0; ii < 16; ++ii) sum += qs[j * 16 + ii];
        bsums[j] = (int16_t) sum;
    }
    *d = 1.0f / iscale;
}

}   // namespace

/// See `quantize_q8_0_scaled_kernel`: the 34-byte `block_q8_0` layout plus `scales[n/32]`, the fp32 `s` of the CPU
/// path's rounding, which the Q2_0 kernels multiply by instead of the block's fp16 `d`.  `scales` must not be null.
void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % QK8_0 != 0) {
        refuse("quantize_q8_0_scaled: n %lld is not a multiple of %d", (long long) n, QK8_0);
    }
    if (scales == nullptr) {
        refuse("quantize_q8_0_scaled: scales is null");
    }
    const long long nb = n / QK8_0;
    const int threads = 128;
    const unsigned grid = (unsigned) ((nb + threads / 32 - 1) / (threads / 32));   // a warp a block
    quantize_q8_0_scaled_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, scales, nb);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("quantize_q8_0_scaled launch: %s", cudaGetErrorString(e));
    }
}

void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % QK_K != 0) {
        refuse("quantize_q8_K: n %lld is not a multiple of %d", (long long) n, QK_K);
    }
    const long long nb = n / QK_K;
    const int threads = 64;   // one block per thread, and a block is 256 elements
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
    quantize_q8_K_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("quantize_q8_K launch: %s", cudaGetErrorString(e));
    }
}

}   // namespace lamina::kernels
