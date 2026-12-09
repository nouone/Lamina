// src/kernels/cuda/kv_q8.cu - see include/lamina/kernels/kv_q8.hpp.
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/kv_q8.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace lamina::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("kv_q8: %s: %s", what, cudaGetErrorString(e));
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        refuse("kv_q8: %s: head_dim %lld must be a multiple of %d", what, (long long) s.head_dim, KV_Q8_GROUP);
    }
}

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads, one value each.
__global__ void kv_append_q8_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q, uint16_t* __restrict__ k_scale,
                                    uint16_t* __restrict__ v_scale, const int32_t* __restrict__ table,
                                    const int32_t* __restrict__ step, const float* __restrict__ kcur,
                                    const float* __restrict__ vcur, int kv_heads, int head_dim, int page_size,
                                    int step_stride, int sides) {
    // blockIdx.z = 2 * token + (0 K, 1 V), or the token when one side is appended
    const int tok = sides == 3 ? blockIdx.z >> 1 : blockIdx.z;
    step += (size_t) tok * step_stride;
    kcur += (size_t) tok * kv_heads * head_dim;
    vcur += (size_t) tok * kv_heads * head_dim;
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const bool is_v = sides == 3 ? (blockIdx.z & 1) == 1 : sides == 2;
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? vcur : kcur)[h * head_dim + g * KV_Q8_GROUP + t];
    // max |x| over the 64 values: two warps, then combine through shared memory in a fixed order
    float a = fabsf(x);
    a = warp_max(a);
    __shared__ float wmax[2];
    if ((t & 31) == 0) wmax[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wmax[0], wmax[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);   // quantize against the STORED scale
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) table[pos / page_size];
    const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
    (is_v ? v_q : k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
    if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
}

}   // namespace

void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int n_tok,
                        const QsaShapes& s, void* stream, int sides) {
    validate(s, "kv_append_q8");
    if (n_tok < 1 || sides < 1 || sides > 3) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP),
                    (unsigned) ((sides == 3 ? 2 : 1) * n_tok));
    kv_append_q8_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, step_stride, sides);
    check("kv_append_q8 launch");
}

}   // namespace lamina::kernels
