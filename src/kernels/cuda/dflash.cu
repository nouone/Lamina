// src/kernels/cuda/dflash.cu - see include/lamina/kernels/dflash.hpp.  Compiled without --use_fast_math: the rotation's
// angles reach the context's length, where the fast sine and cosine lose their digits.
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dflash.hpp"
#include "lamina/kernels/launch.hpp"

#include "dequant8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace lamina::kernels {
namespace {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kWarp = 32;
constexpr int kHd = kDFlashHeadDim;
constexpr int kLaneDims = kHd / kWarp;   // a head's values a lane holds: d = lane + 32 j
static_assert(kHd == 4 * kWarp, "a lane holds a head's 4 values: the rotation's pairs (i, i + 64) stay in one lane");

void check_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        cuda_failed("%s launch: %s", what, cudaGetErrorString(e));
}
void need(bool ok, const char* what) {
    if (!ok) refuse("%s", what);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}

// ---- the convolutions
// -------------------------------------------------------------------------------------------------
constexpr int kConvThreads = 256;

__global__ void __launch_bounds__(kConvThreads) conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                                            const float* __restrict__ base, int side, int taps,
                                                            int group, int n, float* __restrict__ out, bool add) {
    const int t = (int) blockIdx.y, h = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (h >= n) return;
    const int ng = n / group, g = h / group;
    const float* d = dyn + (size_t) t * (2 * taps * ng);
    float acc = 0.0f;
    // llama.cpp's sum: the taps' terms added in order; a tap before the block's first row reads its zero padding
    for (int k = 0; k < taps && k <= t; ++k) {
        const int s = k + taps * side;
        const float term = (d[g + ng * s] + base[h + (size_t) n * s]) * x[(size_t) (t - k) * n + h];
        acc = k == 0 ? term : acc + term;
    }
    float* o = out + (size_t) t * n + h;
    *o = add ? acc + *o : acc;
}

// ---- the heads' norm and rotation
// -------------------------------------------------------------------------------------- a warp a head: its values at d
// = lane + 32 j, normed (ggml's rms_norm, then the weight), then NeoX's pairs (i, i + 64)
// - the lane's j = 0 with 2, 1 with 3 - turned by pos theta_scale^i, as ggml's rope computes the angle
__device__ __forceinline__ void norm_rope_head(float (&x)[kLaneDims], const float* __restrict__ gamma, float eps,
                                               int pos, float theta_scale, int lane) {
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) ss += x[j] * x[j];
    const float scale = rsqrtf(warp_sum(ss) / (float) kHd + eps);
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) x[j] = (x[j] * scale) * gamma[lane + kWarp * j];
#pragma unroll
    for (int j = 0; j < kLaneDims / 2; ++j) {
        const int i = lane + kWarp * j;
        const float theta = (float) pos * powf(theta_scale, (float) i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = x[j], x1 = x[j + kLaneDims / 2];
        x[j] = x0 * c - x1 * s;
        x[j + kLaneDims / 2] = x0 * s + x1 * c;
    }
}

constexpr int kHeadWarps = 4;   // heads a block

__global__ void __launch_bounds__(kHeadWarps* kWarp) q_norm_rope_kernel(float* __restrict__ q, int n_heads, int heads,
                                                                        const float* __restrict__ gamma, float eps,
                                                                        const int32_t* __restrict__ pos,
                                                                        float theta_scale) {
    const int lane = (int) threadIdx.x % kWarp, hh = (int) (blockIdx.x * kHeadWarps + threadIdx.x / kWarp);
    if (hh >= n_heads) return;
    float* row = q + (size_t) hh * kHd;
    float x[kLaneDims];
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) x[j] = row[lane + kWarp * j];
    norm_rope_head(x, gamma, eps, *pos + hh / heads, theta_scale, lane);
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) row[lane + kWarp * j] = x[j];
}

// grid (rows * heads_kv / kHeadWarps, layers): a warp a (row, K/V head) of a layer
__global__ void __launch_bounds__(kHeadWarps* kWarp)
kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int rows, int heads_kv, DFlashKv kv,
                float eps, const int32_t* __restrict__ pos, int cap, float theta_scale) {
    const int lane = (int) threadIdx.x % kWarp, hh = (int) (blockIdx.x * kHeadWarps + threadIdx.x / kWarp);
    const int l = (int) blockIdx.y;
    if (hh >= rows * heads_kv) return;
    const int r = hh / heads_kv, h = hh % heads_kv;
    const int p = *pos + r;
    const size_t in = ((size_t) l * rows * heads_kv + hh) * kHd;
    const size_t at = ((size_t) (cap > 0 ? p % cap : r) * heads_kv + h) * kHd;
    float x[kLaneDims];
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) x[j] = k[in + lane + kWarp * j];
    norm_rope_head(x, kv.k_norm[l], eps, p, theta_scale, lane);
    __half* ko = reinterpret_cast<__half*>(kv.k[l]) + at;
    __half* vo = reinterpret_cast<__half*>(kv.v[l]) + at;
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) {
        ko[lane + kWarp * j] = __float2half_rn(x[j]);
        vo[lane + kWarp * j] = __float2half_rn(v[in + lane + kWarp * j]);
    }
}

// ---- the attention
// ---------------------------------------------------------------------------------------------------- The keys a
// kernel block takes: the context's (row 0's window: [kb, n)) then the block's rows, kKeysPerSplit of them a split; a
// block a (split, K/V head), a warp the group's query heads w, w + kAttnWarps, ...  A lane scores its two keys for
// every row at once (the rows' sums independent), so a split's time is one pass over its keys; the warp's query rows
// are staged in shared memory first, rounded to FP16 as llama.cpp's FlashAttention kernels round them.  Each split's
// softmax over its keys (its maximum, sum and weighted values) goes to the scratch, and attn_combine_kernel joins the
// splits of a query.
constexpr int kKeysPerSplit = 64;
constexpr int kAttnWarps = 8;
constexpr int kChunk = 8;               // halves a 16-byte load
constexpr int kChunks = kHd / kChunk;   // a key's loads
constexpr int kSwizzle = 8;             // a quarter warp's 16-byte loads: K's chunks rotated over 8 keys
static_assert(kKeysPerSplit == 2 * kWarp, "a lane scores two keys");
static_assert(kChunks % kSwizzle == 0, "a key's chunks fill the swizzle");
static_assert(kHd * sizeof(__half) == kKeysPerSplit * sizeof(float), "a row's FP16 query takes its weights' space");

struct AttnPart {
    float* m;   // [row][head][split]
    float* l;
    float* o;   // [row][head][split][kHd]
};
int attn_splits(int rows, int window) { return (window - 1 + rows + kKeysPerSplit - 1) / kKeysPerSplit; }
AttnPart attn_part(void* scratch, int rows, int heads, int window) {
    const size_t q = (size_t) rows * heads * attn_splits(rows, window);
    float* f = static_cast<float*>(scratch);
    return {f, f + q, f + 2 * q};
}

template <int ROWS>
__global__ void __launch_bounds__(kAttnWarps* kWarp)
attn_split_kernel(const float* __restrict__ q, const __half* __restrict__ ring_k, const __half* __restrict__ ring_v,
                  const __half* __restrict__ blk_k, const __half* __restrict__ blk_v,
                  const DFlashArgs* __restrict__ args, int heads, int heads_kv, int cap, int window, float scale,
                  AttnPart part) {
    constexpr int rows = ROWS;
    // K by key, a key's chunk c at c ^ (key % kSwizzle): the lanes of a quarter warp read 8 keys' chunk c from 8
    // different banks
    __shared__ uint4 sK[kKeysPerSplit][kChunks];
    __shared__ __half sV[kKeysPerSplit][kHd];
    __shared__ float sW[kAttnWarps][ROWS][kKeysPerSplit];   // a warp's FP16 query rows, then its softmax weights
    const int split = (int) blockIdx.x, h = (int) blockIdx.y, splits = (int) gridDim.x;
    const int group = heads / heads_kv, w = (int) threadIdx.x / kWarp, lane = (int) threadIdx.x % kWarp;
    const int n = args->n, kb = max(args->lo, n - window + 1), nctx = max(0, n - kb), total = nctx + rows;
    const int v0 = split * kKeysPerSplit;
    if (v0 >= total) {   // past every key: nothing of this split counts
        for (int i = (int) threadIdx.x; i < rows * group; i += (int) blockDim.x) {
            const size_t at = ((size_t) (i / group) * heads + h * group + i % group) * splits + split;
            part.m[at] = -INFINITY;
            part.l[at] = 0.0f;
        }
        return;
    }
    // the split's keys and values, zeros past the last key
    for (int i = (int) threadIdx.x; i < kKeysPerSplit * kChunks; i += (int) blockDim.x) {
        const int j = i / kChunks, c = i % kChunks, vk = v0 + j;
        uint4 kk = make_uint4(0, 0, 0, 0), vv = kk;
        if (vk < total) {
            const size_t row = vk < nctx ? (size_t) ((kb + vk) % cap) : (size_t) (vk - nctx);
            const size_t at = (row * heads_kv + h) * kHd + c * kChunk;
            kk = *reinterpret_cast<const uint4*>((vk < nctx ? ring_k : blk_k) + at);
            vv = *reinterpret_cast<const uint4*>((vk < nctx ? ring_v : blk_v) + at);
        }
        sK[j][c ^ (j % kSwizzle)] = kk;
        *reinterpret_cast<uint4*>(&sV[j][c * kChunk]) = vv;
    }
    __syncthreads();
    // row r sees the lane's key e when it is in r's window (a context key) or not after r (a block row)
    bool seen[ROWS][2];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int first = max(args->lo, n + r - window + 1);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int vk = v0 + lane + kWarp * e;
            seen[r][e] = vk < total && (vk < nctx ? kb + vk >= first : vk - nctx <= r);
        }
    }
    for (int qh = h * group + w; qh < (h + 1) * group; qh += kAttnWarps) {
        __syncwarp();   // (the previous head's weights read)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 x = __ldg(reinterpret_cast<const float4*>(q + ((size_t) r * heads + qh) * kHd) + lane);
            __half2* qr = reinterpret_cast<__half2*>(sW[w][r]) + 2 * lane;
            qr[0] = __floats2half2_rn(x.x, x.y);
            qr[1] = __floats2half2_rn(x.z, x.w);
        }
        __syncwarp();
        float s[ROWS][2] = {};
#pragma unroll 2
        for (int c = 0; c < kChunks; ++c) {
            float2 kf[2][kChunk / 2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = lane + kWarp * e;
                const uint4 kk = sK[j][c ^ (j % kSwizzle)];
                const __half2* k2 = reinterpret_cast<const __half2*>(&kk);
#pragma unroll
                for (int i = 0; i < kChunk / 2; ++i) kf[e][i] = __half22float2(k2[i]);
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint4 qq = reinterpret_cast<const uint4*>(sW[w][r])[c];
                const __half2* q2 = reinterpret_cast<const __half2*>(&qq);
                float2 qf[kChunk / 2];
#pragma unroll
                for (int i = 0; i < kChunk / 2; ++i) qf[i] = __half22float2(q2[i]);
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int i = 0; i < kChunk / 2; ++i) s[r][e] += qf[i].x * kf[e][i].x + qf[i].y * kf[e][i].y;
            }
        }
        __syncwarp();   // (every lane's queries read before the weights take their space)
                        // each row's softmax over the split's keys it sees, its weights into sP
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float s0 = seen[r][0] ? s[r][0] * scale : -INFINITY, s1 = seen[r][1] ? s[r][1] * scale : -INFINITY;
            const float m = warp_max(fmaxf(s0, s1));
            const float p0 = seen[r][0] ? expf(s0 - m) : 0.0f, p1 = seen[r][1] ? expf(s1 - m) : 0.0f;
            const float l = warp_sum(p0 + p1);
            sW[w][r][lane] = p0;
            sW[w][r][lane + kWarp] = p1;
            if (lane == 0) {   // (a row that sees none of the split's keys: m -inf, which the combine passes over)
                const size_t at = ((size_t) r * heads + qh) * splits + split;
                part.m[at] = m;
                part.l[at] = l;
            }
        }
        __syncwarp();
        // the weighted values: the lane's 4 dims, every row
        float o[ROWS][4] = {};
        for (int j = 0; j < kKeysPerSplit; j += 4) {
            float2 v[4][2];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const __half2* vr = reinterpret_cast<const __half2*>(&sV[j + t][4 * lane]);
                v[t][0] = __half22float2(vr[0]);
                v[t][1] = __half22float2(vr[1]);
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4 p = *reinterpret_cast<const float4*>(&sW[w][r][j]);
                const float pt[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    o[r][0] += pt[t] * v[t][0].x;
                    o[r][1] += pt[t] * v[t][0].y;
                    o[r][2] += pt[t] * v[t][1].x;
                    o[r][3] += pt[t] * v[t][1].y;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const size_t at = ((size_t) r * heads + qh) * splits + split;
            reinterpret_cast<float4*>(part.o + at * kHd)[lane] = make_float4(o[r][0], o[r][1], o[r][2], o[r][3]);
        }
    }
}

// attn_split_kernel<rows> for 1..kDFlashMaxRows rows
template <int ROWS> struct AttnSplit {
    static void launch(int rows, dim3 grid, int threads, cudaStream_t s, const float* q, const __half* rk,
                       const __half* rv, const __half* bk, const __half* bv, const DFlashArgs* args, int heads,
                       int heads_kv, int cap, int window, float scale, AttnPart part) {
        if (rows == ROWS)
            attn_split_kernel<ROWS>
                <<<grid, threads, 0, s>>>(q, rk, rv, bk, bv, args, heads, heads_kv, cap, window, scale, part);
        else if constexpr (ROWS > 1)
            AttnSplit<ROWS - 1>::launch(rows, grid, threads, s, q, rk, rv, bk, bv, args, heads, heads_kv, cap, window,
                                        scale, part);
    }
};

__global__ void __launch_bounds__(kHd) attn_combine_kernel(AttnPart part, int splits, float* __restrict__ out) {
    const size_t qi = blockIdx.x;   // (row, head)
    const int d = (int) threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, part.m[qi * splits + s]);
    float L = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float m = part.m[qi * splits + s];
        if (m == -INFINITY) continue;   // (its values never written)
        const float e = expf(m - M);
        L += part.l[qi * splits + s] * e;
        acc += part.o[(qi * splits + s) * kHd + d] * e;
    }
    out[qi * kHd + d] = acc / L;
}

// ---- each row's likeliest tokens
// -------------------------------------------------------------------------------------- Passes of warps: a warp takes
// kTopSlice values (kTopPer a lane) and keeps their kDFlashTopK largest, so each pass leaves a row 1/32 of its values;
// the first reads the logits (a value's id its index), the last leaves one warp's.
constexpr int kTopPer = 16;
constexpr int kTopSlice = kWarp * kTopPer;
constexpr int kTopWarps = 8;   // a block's
static_assert(kTopPer >= kDFlashTopK, "a pass leaves fewer values than it reads");

__global__ void __launch_bounds__(kTopWarps* kWarp) top_pass_kernel(const float* __restrict__ in_v,
                                                                    const int32_t* __restrict__ in_id, int count,
                                                                    int64_t in_stride, float* __restrict__ out_v,
                                                                    int32_t* __restrict__ out_id, int64_t out_stride) {
    const int row = (int) blockIdx.y, lane = (int) threadIdx.x % kWarp;
    const int wg = (int) (blockIdx.x * kTopWarps + threadIdx.x / kWarp);   // the warp in its row
    if (wg * kTopSlice >= count) return;
    float v[kTopPer];
    int id[kTopPer];
#pragma unroll
    for (int j = 0; j < kTopPer; ++j) {
        const int i = wg * kTopSlice + j * kWarp + lane;
        const bool in = i < count;
        v[j] = in ? in_v[row * in_stride + i] : -INFINITY;
        id[j] = !in ? INT_MAX : in_id != nullptr ? in_id[row * in_stride + i] : i;
    }
    float* ov = out_v + row * out_stride + (int64_t) wg * kDFlashTopK;
    int32_t* oi = out_id + row * out_stride + (int64_t) wg * kDFlashTopK;
    for (int k = 0; k < kDFlashTopK; ++k) {
        float bv = -INFINITY;
        int bi = INT_MAX, bs = -1;
#pragma unroll
        for (int j = 0; j < kTopPer; ++j)
            if (v[j] > bv || (v[j] == bv && id[j] < bi)) {
                bv = v[j];
                bi = id[j];
                bs = j;
            }
        float wv = bv;
        int wi = bi;
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            const float xv = __shfl_xor_sync(kFull, wv, o);
            const int xi = __shfl_xor_sync(kFull, wi, o);
            if (xv > wv || (xv == wv && xi < wi)) {
                wv = xv;
                wi = xi;
            }
        }
        if (lane == 0) {
            ov[k] = wv;
            oi[k] = wi;
        }
        if (bs >= 0 && bi == wi) {   // the winner leaves its lane
#pragma unroll
            for (int j = 0; j < kTopPer; ++j)
                if (j == bs) v[j] = -INFINITY;
        }
    }
}

int top_out(int count) { return (count + kTopSlice - 1) / kTopSlice * kDFlashTopK; }
int top_passes(int n_vocab) {
    int n = 0;
    for (int c = n_vocab; c > kDFlashTopK; c = top_out(c)) ++n;
    return std::max(n, 1);
}

// ---- the selector's walk
// ---------------------------------------------------------------------------------------------- One block of
// kDFlashRank threads: a step's conditioned predecessor (pred[prev] * gate) in shared memory, then a warp two
// candidates (a lane eight of the rank: dequant8's piece of a 32-value group), the pick and its probability.
constexpr int kWalkThreads = kDFlashRank;
constexpr int kRowPieces = kDFlashRank / 8;   // a table row's dequant8 pieces
static_assert(kRowPieces == kWarp && kDFlashTopK == 2 * (kWalkThreads / kWarp), "a lane a piece, a warp two rows");

template <int TYPE>
__device__ __forceinline__ void row_piece(const uint8_t* table, int token, int lane, float (&v)[8]) {
    constexpr int64_t kRowBytes = (int64_t) kDFlashRank / Dq8Block<TYPE>::values * Dq8Block<TYPE>::bytes;
    dequant8<TYPE>(table + (int64_t) token * kRowBytes, lane / 4, lane % 4, v);
}

template <int TYPE>
__global__ void __launch_bounds__(kWalkThreads)
walk_kernel(const uint8_t* __restrict__ pred, const uint8_t* __restrict__ succ, const float* __restrict__ gate,
            const int32_t* __restrict__ cand, const float* __restrict__ cand_logit, const DFlashArgs* __restrict__ args,
            int steps, int n_vocab, float logit_scale, int32_t* drafts, float* probs) {
    __shared__ float c[kDFlashRank];
    __shared__ float score[kDFlashTopK];
    __shared__ int prev;
    const int w = (int) threadIdx.x / kWarp, lane = (int) threadIdx.x % kWarp;
    if (threadIdx.x == 0) prev = args->anchor;
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        if (w == 0) {   // (a token outside the vocabulary - a row of non-finite logits' - conditions nothing)
            float v[8] = {};
            if (prev >= 0 && prev < n_vocab) row_piece<TYPE>(pred, prev, lane, v);
#pragma unroll
            for (int k = 0; k < 8; ++k) c[8 * lane + k] = v[k] * gate[(size_t) s * kDFlashRank + 8 * lane + k];
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int j = 2 * w + e;
            const int tok = cand[s * kDFlashTopK + j];
            const bool known = tok >= 0 && tok < n_vocab;
            float part = 0.0f;
            if (known) {
                float v[8];
                row_piece<TYPE>(succ, tok, lane, v);
#pragma unroll
                for (int k = 0; k < 8; ++k) part += v[k] * c[8 * lane + k];
            }
            const float dot = warp_sum(part);
            if (lane == 0) score[j] = known ? dot + logit_scale * cand_logit[s * kDFlashTopK + j] : -INFINITY;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int j = 1; j < kDFlashTopK; ++j)
                if (score[j] > score[best]) best = j;
            float sum = 0.0f;
            for (int j = 0; j < kDFlashTopK; ++j) sum += expf(score[j] - score[best]);
            prev = cand[s * kDFlashTopK + best];
            drafts[s] = prev;
            probs[s] = 1.0f / sum;
        }
        __syncthreads();
    }
}

template <class F> bool with_table_type(int type, F&& f) {
    switch (type) {
        case GgmlType::Q4_0: f(std::integral_constant<int, GgmlType::Q4_0>{}); return true;
        case GgmlType::Q5_0: f(std::integral_constant<int, GgmlType::Q5_0>{}); return true;
        case GgmlType::Q8_0: f(std::integral_constant<int, GgmlType::Q8_0>{}); return true;
        case GgmlType::IQ4_NL: f(std::integral_constant<int, GgmlType::IQ4_NL>{}); return true;
        case GgmlType::Q3_K: f(std::integral_constant<int, GgmlType::Q3_K>{}); return true;
        case GgmlType::Q4_K: f(std::integral_constant<int, GgmlType::Q4_K>{}); return true;
        case GgmlType::Q5_K: f(std::integral_constant<int, GgmlType::Q5_K>{}); return true;
        case GgmlType::Q6_K: f(std::integral_constant<int, GgmlType::Q6_K>{}); return true;
        case GgmlType::IQ4_XS: f(std::integral_constant<int, GgmlType::IQ4_XS>{}); return true;
        default: return false;
    }
}

// ---- the prompt's rows
// ------------------------------------------------------------------------------------------------
constexpr int kCopyThreads = 256;

__global__ void __launch_bounds__(kCopyThreads) rows_from_f16_kernel(const __half* __restrict__ src,
                                                                     const DFlashArgs* __restrict__ args, int64_t count,
                                                                     float* __restrict__ dst, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __half2float(src[(int64_t) args->row0 * width + i]);
}

}   // namespace

void dflash_conv(const float* x, const float* dyn, const float* base, int side, int taps, int group, int rows, int n,
                 float* out, bool add, void* stream) {
    need(x && dyn && base && out && stream && x != out, "dflash_conv: null or shared buffers");
    need(rows > 0 && rows <= kMaxGridYZ && n > 0 && group > 0 && n % group == 0 && taps > 0 && (side == 0 || side == 1),
         "dflash_conv: a shape it does not take");
    const dim3 grid((unsigned) ((n + kConvThreads - 1) / kConvThreads), (unsigned) rows);
    conv_kernel<<<grid, kConvThreads, 0, (cudaStream_t) stream>>>(x, dyn, base, side, taps, group, n, out, add);
    check_launch("dflash_conv");
}

void dflash_q_norm_rope(float* q, int rows, int heads, const float* gamma, float eps, const int32_t* pos,
                        float theta_scale, void* stream) {
    need(q && gamma && pos && stream && rows > 0 && heads > 0, "dflash_q_norm_rope: null buffers or no rows");
    const int n = rows * heads;
    q_norm_rope_kernel<<<(unsigned) ((n + kHeadWarps - 1) / kHeadWarps), kHeadWarps * kWarp, 0,
                         (cudaStream_t) stream>>>(q, n, heads, gamma, eps, pos, theta_scale);
    check_launch("dflash_q_norm_rope");
}

void dflash_kv_store(const float* k, const float* v, int layers, int rows, int heads_kv, const DFlashKv& kv, float eps,
                     const int32_t* pos, int cap, float theta_scale, void* stream) {
    need(k && v && pos && stream && layers > 0 && layers <= kDFlashMaxLayers && rows > 0 && heads_kv > 0 && cap >= 0,
         "dflash_kv_store: null buffers or a shape it does not take");
    for (int l = 0; l < layers; ++l) need(kv.k_norm[l] && kv.k[l] && kv.v[l], "dflash_kv_store: a layer's buffers");
    const dim3 grid((unsigned) ((rows * heads_kv + kHeadWarps - 1) / kHeadWarps), (unsigned) layers);
    kv_store_kernel<<<grid, kHeadWarps * kWarp, 0, (cudaStream_t) stream>>>(k, v, rows, heads_kv, kv, eps, pos, cap,
                                                                            theta_scale);
    check_launch("dflash_kv_store");
}

size_t dflash_attention_scratch_bytes(int rows, int heads, int window) {
    return (size_t) rows * heads * attn_splits(rows, window) * (2 + kHd) * sizeof(float);
}

void dflash_attention(const float* q, const uint16_t* ring_k, const uint16_t* ring_v, const uint16_t* blk_k,
                      const uint16_t* blk_v, const DFlashArgs* args, int rows, int heads, int heads_kv, int cap,
                      int window, float scale, void* scratch, float* out, void* stream) {
    need(q && ring_k && ring_v && blk_k && blk_v && args && scratch && out && stream, "dflash_attention: null buffers");
    need(rows > 0 && rows <= kDFlashMaxRows && heads_kv > 0 && heads % heads_kv == 0 && cap > 0 && window > 0 &&
             window <= cap,
         "dflash_attention: a shape it does not take");
    const AttnPart part = attn_part(scratch, rows, heads, window);
    const int splits = attn_splits(rows, window);
    const cudaStream_t s = (cudaStream_t) stream;
    AttnSplit<kDFlashMaxRows>::launch(rows, dim3((unsigned) splits, (unsigned) heads_kv),
                                      std::min(heads / heads_kv, kAttnWarps) * kWarp, s, q,
                                      reinterpret_cast<const __half*>(ring_k), reinterpret_cast<const __half*>(ring_v),
                                      reinterpret_cast<const __half*>(blk_k), reinterpret_cast<const __half*>(blk_v),
                                      args, heads, heads_kv, cap, window, scale, part);
    check_launch("dflash_attention");
    attn_combine_kernel<<<(unsigned) (rows * heads), kHd, 0, s>>>(part, splits, out);
    check_launch("dflash_attention's combine");
}

size_t dflash_top_k_scratch_bytes(int rows, int n_vocab) {
    const int first = top_out(n_vocab), second = top_out(first);
    return (size_t) rows * (size_t) (first + second) * (sizeof(float) + sizeof(int32_t));
}

void dflash_top_k(const float* logits, int rows, int n_vocab, void* scratch, int32_t* ids, float* vals, void* stream) {
    need(logits && scratch && ids && vals && stream && rows > 0 && rows <= kMaxGridYZ && n_vocab >= kDFlashTopK,
         "dflash_top_k: null buffers or a shape it does not take");
    const cudaStream_t s = (cudaStream_t) stream;
    const int first = top_out(n_vocab), second = top_out(first);
    // ping-pong between two parts of the scratch: [rows][first] then [rows][second], values then ids
    float* fv[2] = {static_cast<float*>(scratch), nullptr};
    fv[1] = fv[0] + (size_t) rows * first;
    int32_t* fi[2] = {reinterpret_cast<int32_t*>(fv[1] + (size_t) rows * second), nullptr};
    fi[1] = fi[0] + (size_t) rows * first;
    const int64_t stride[2] = {first, second};
    const float* in_v = logits;
    const int32_t* in_id = nullptr;
    int64_t in_stride = n_vocab;
    int count = n_vocab;
    const int passes = top_passes(n_vocab);
    for (int p = 0; p < passes; ++p) {
        const bool last = p == passes - 1;
        float* out_v = last ? vals : fv[p % 2];
        int32_t* out_id = last ? ids : fi[p % 2];
        const int64_t out_stride = last ? kDFlashTopK : stride[p % 2];
        need(last || top_out(count) <= stride[p % 2], "dflash_top_k: the scratch's parts");
        const int warps = (count + kTopSlice - 1) / kTopSlice;
        const dim3 grid((unsigned) ((warps + kTopWarps - 1) / kTopWarps), (unsigned) rows);
        top_pass_kernel<<<grid, kTopWarps * kWarp, 0, s>>>(in_v, in_id, count, in_stride, out_v, out_id, out_stride);
        check_launch("dflash_top_k");
        in_v = out_v;
        in_id = out_id;
        in_stride = out_stride;
        count = top_out(count);
    }
}

bool dflash_walk_supported(int type) noexcept {
    return with_table_type(type, [](auto) {});
}

void dflash_walk(int table_type, const void* pred, const void* succ, const float* gate, const int32_t* cand,
                 const float* cand_logit, const DFlashArgs* args, int steps, int n_vocab, float logit_scale,
                 int32_t* drafts, float* probs, void* stream) {
    need(pred && succ && gate && cand && cand_logit && args && drafts && probs && stream && steps > 0 && n_vocab > 0,
         "dflash_walk: null buffers or no steps");
    const cudaStream_t s = (cudaStream_t) stream;
    const bool known = with_table_type(table_type, [&](auto ty) {
        walk_kernel<decltype(ty)::value>
            <<<1, kWalkThreads, 0, s>>>(static_cast<const uint8_t*>(pred), static_cast<const uint8_t*>(succ), gate,
                                        cand, cand_logit, args, steps, n_vocab, logit_scale, drafts, probs);
    });
    need(known, "dflash_walk: a table type it does not read");
    check_launch("dflash_walk");
}

void dflash_rows_from_f16(const uint16_t* src, const DFlashArgs* args, int64_t width, int rows, float* dst,
                          void* stream) {
    need(src && args && dst && stream && width > 0 && rows > 0, "dflash_rows_from_f16: null buffers or no rows");
    const int64_t count = width * rows;
    rows_from_f16_kernel<<<(unsigned) ((count + kCopyThreads - 1) / kCopyThreads), kCopyThreads, 0,
                           (cudaStream_t) stream>>>(reinterpret_cast<const __half*>(src), args, count, dst, width);
    check_launch("dflash_rows_from_f16");
}

}   // namespace lamina::kernels
