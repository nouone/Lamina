// src/prefill/moe_mmq_tab.cuh - llama.cpp's MMQ outer scheduler (ggml-cuda mmq.cuh, MIT) with a per-expert pointer
// table (upstream's, for its STRATA_MMQ_DIRECT), so the prompt path's MMQ reads an expert's gate/up where its blob lies
// (a cache slot, the copy-ahead area, staging) instead of a gathered copy.  Included only by the per-type instance
// TUs (CMake: mmq_tab_instance.cu.in); moe_mmq.cu sees the declarations in moe_mmq_tab.hpp.
//
// Mirrored from ggml 4b326040f9303c302abf1ab9703261be2286b167 (cmake/lamina_deps.cmake's pin; llama.cpp v1.1.1's),
// src/ggml-cuda/mmq.cuh (the line numbers at each part below):
//   mul_mat_q          -> mul_mat_q_tab
//   launch_mul_mat_q   -> launch_mul_mat_q_tab
//   mul_mat_q_switch_J -> mul_mat_q_tab_switch_J
// One instantiation a type and tile width: no fallback rows (mul_mat_q_tab_case refuses rows % 128 != 0), q8_1
// activations, no fused gate/up (it refuses a launch that asks for one), no NVFP4 weight scales.  Everything else is
// the upstream text, and mul_mat_q_process_tile, the tile loaders, vec_dot, write_back and mul_mat_q_stream_k_fixup
// are upstream's own templates from the same mmq.cuh, compiled in the same target with the same flags.  Deliberate
// deviations:
//   1. upstream's `const char * __restrict__ x` parameter becomes 16 such parameters x0..x15 (the table, see
//      LAMINA_MMQ_TAB_PARAMS); at the three offset_x sites the expert's base is the one picked by
//      fastdiv(zt, channel_ratio), and the fastdiv(zt, channel_ratio)*stride_channel_x term leaves offset_x
//      (stride_channel_x is still passed, unused); the fused path's and the scales' parameters are constants;
//   2. the launcher raises the shared-memory limit of mul_mat_q_tab<type, J> only, and leaves out the force_tiling
//      branch (GCN and CDNA alone), so no other kernel is instantiated; AMD's GPUs, not supported yet, would want it
//      back (ggml's own launcher keeps it in a HIP build: cmake/lamina_ggml_tq_overlay.cmake).
// The launch geometry (the tile specs, tiles, the stream-k grid and k split, the fixup) is computed from the same
// mmq_args as upstream's, so every output tile is summed in the same order: the results are bitwise the same as
// gathering the experts `stride_channel_x` apart (mmq_tab_parity checks it per type and J).
// CMake leaves the instances out unless the SHA-256 of mmq.cuh's mirrored region (mul_mat_q_process_tile through
// mul_mat_q_case, which includes struct mmq_args) is the one this copy was verified against; when the ggml pin moves,
// re-sync this file, re-run the test and record the new hash in CMakeLists.txt.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include "mmq.cuh"
#include "moe_mmq_tab.hpp"

namespace lamina::prefill::mmq {

// The table reaches the kernel as 16 separate `const char * __restrict__` parameters, like upstream's `x`, and an
// expert's entry is picked with a select chain: a pointer picked from read-only kernel parameters keeps upstream's
// non-coherent global loads (LDG.CONSTANT) of the weights; a dynamically indexed array parameter would be copied to
// local memory and its pointers read through generic loads (measured ~1.2-2.5x slower products).
#define LAMINA_MMQ_TAB_PARAMS                                                                                          \
    const char* __restrict__ x0, const char* __restrict__ x1, const char* __restrict__ x2,                             \
        const char* __restrict__ x3, const char* __restrict__ x4, const char* __restrict__ x5,                         \
        const char* __restrict__ x6, const char* __restrict__ x7, const char* __restrict__ x8,                         \
        const char* __restrict__ x9, const char* __restrict__ x10, const char* __restrict__ x11,                       \
        const char* __restrict__ x12, const char* __restrict__ x13, const char* __restrict__ x14,                      \
        const char* __restrict__ x15
#define LAMINA_MMQ_TAB_PICK(z)                                                                                         \
    ((z) == 0    ? x0                                                                                                  \
     : (z) == 1  ? x1                                                                                                  \
     : (z) == 2  ? x2                                                                                                  \
     : (z) == 3  ? x3                                                                                                  \
     : (z) == 4  ? x4                                                                                                  \
     : (z) == 5  ? x5                                                                                                  \
     : (z) == 6  ? x6                                                                                                  \
     : (z) == 7  ? x7                                                                                                  \
     : (z) == 8  ? x8                                                                                                  \
     : (z) == 9  ? x9                                                                                                  \
     : (z) == 10 ? x10                                                                                                 \
     : (z) == 11 ? x11                                                                                                 \
     : (z) == 12 ? x12                                                                                                 \
     : (z) == 13 ? x13                                                                                                 \
     : (z) == 14 ? x14                                                                                                 \
                 : x15)
#define LAMINA_MMQ_TAB_ARGS(t)                                                                                         \
    (t).p[0], (t).p[1], (t).p[2], (t).p[3], (t).p[4], (t).p[5], (t).p[6], (t).p[7], (t).p[8], (t).p[9], (t).p[10],     \
        (t).p[11], (t).p[12], (t).p[13], (t).p[14], (t).p[15]

// ---- mirrored: mul_mat_q (lines 1022-1308) ----
// clang-format off
template <ggml_type type, int J>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, false, GGML_PREC_Q8), ggml_cuda_mmq_get_occupancy(type, J, false, GGML_PREC_Q8))
static __global__ void mul_mat_q_tab(
        LAMINA_MMQ_TAB_PARAMS, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, float * __restrict__ dst, float * __restrict__ tmp_fixup,
        const float * __restrict__ y_scale,
        const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 channel_ratio, const uint3 nchannels_y, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const uint3 nsamples_y, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const uint3 ntj) {
    // LAMINA: the one instantiation: no fallback rows, q8_1 activations, no fused gate/up, no NVFP4 weight scales,
    // upstream's tiling choice for NVIDIA's GPUs
    constexpr bool fallback = false;
    constexpr ggml_prec prec_src1 = GGML_PREC_Q8;
    constexpr bool has_fusion = false;
    constexpr bool force_tiling = false;
    const char * x_gate = nullptr;
    const ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU;
    const float glu_limit = 0.0f;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;


#ifdef TURING_MMA_AVAILABLE
    constexpr bool fusion_available = true;
#else
    constexpr bool fusion_available = false;
#endif // TURING_MMA_AVAILABLE
#ifdef BLACKWELL_MMA_AVAILABLE
    constexpr bool native_fp4_available = true;
#else
    constexpr bool native_fp4_available = false;
#endif // BLACKWELL_MMA_AVAILABLE

    // Skip unused template specializations for faster compilation (the host only uses 4-bit src1 with native FP4):
    if (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).type == GGML_TYPE_COUNT ||
            (has_fusion && (!fusion_available || (prec_src1 == GGML_PREC_Q4 && !native_fp4_available)))) {
        NO_DEVICE_CODE;
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);

    const uint32_t nti = (nrows_x + I - 1) / I; // Number of tiles in I direction

    // Initialize the ids for writing back data with just the index.
    // For regular matrix multiplications this is never changed.
    // For MoE the correct indices are loaded from ids_dst.
    extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
        const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

        if (j0 + nwarps*warp_size > J && j >= J) {
            break;
        }

        ids_dst_shared[j] = j;
    }
    __syncthreads();

    // The fused kernel needs the whole K range of a tile in one block, so it always uses tiling.
    if constexpr (has_fusion || force_tiling || !ggml_cuda_mmq_get_stream_k(type, J, fallback, prec_src1)) {
        // The fused kernel writes the GLU of I/2 up rows and I/2 gate rows per tile.
        constexpr int I_dst = has_fusion ? I/2 : I;

        const uint2 tmp2 = fast_div_modulo(blockIdx.z, nchannels_y);
        const int wt = tmp2.x;
        int       zt = tmp2.y;
#if defined(GGML_USE_HIP)
        // Row tiles innermost for MoE, see launch_mul_mat_q.
        const int jt = ids_dst ? blockIdx.y : blockIdx.x;
        const int it = ids_dst ? blockIdx.x : blockIdx.y;
#else
        const int jt = blockIdx.x;
        const int it = blockIdx.y;
#endif // defined(GGML_USE_HIP)

        // Defaults for regular matrix multiplication:
        int col_low        = jt*J;
        int col_high       = min(col_low + J, ncols_dst);
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
        int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

        if (ids_dst) {
            const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
            zt       = tsj.expert;
            col_low  = tsj.col_low;
            col_high = tsj.col_high;

            offset_y       = 0;
            offset_y_scale = 0;
            offset_dst     = 0;

            if (col_low == col_high) {
                return;
            }

            // __syncthreads(); // There is no previous tile that could cause a race condition.
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = ids_dst[col_low + j];
            }
            __syncthreads();
        }

        offset_y       += col_low * (sizeof(block_q8_1_mmq)/sizeof(int));
        offset_y_scale += col_low;
        offset_dst     += it*I_dst;

        const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

        const int tile_x_i_max = nrows_x - it*I_dst - 1;

        const char * xz = LAMINA_MMQ_TAB_PICK(fastdiv(zt, channel_ratio));   // LAMINA: per-expert base
        const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + it*I_dst*stride_row_x;

        // With ids the NVFP4 weight scales are per expert.
        const float * x_scale_tile    = x_scale    && ids_dst ? x_scale    + zt : x_scale;
        const float * gate_scale_tile = gate_scale && ids_dst ? gate_scale + zt : gate_scale;

        constexpr bool fixup = false;
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, has_fusion>
            (xz, x_gate, offset_x, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup, y_scale_tile,
             glu_op, glu_limit, x_scale_tile, gate_scale_tile, stride_row_x, ncols_y, stride_col_dst,
             tile_x_i_max, col_high - col_low, 0, blocks_per_ne00.z);
        return;
    }

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
    int kbc_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;

    kbc      -= fastmodulo(kbc,      blocks_per_ne00) % blocks_per_iter;
    kbc_stop -= fastmodulo(kbc_stop, blocks_per_ne00) % blocks_per_iter;

    // kb0 == k index when doing the matrix multiplication for an output tile.
    int kb0_start = fastmodulo(kbc, blocks_per_ne00);
    int kb0_stop  = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));
    while (kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z)) {
        int tmp = fastdiv(kbc, blocks_per_ne00);
        uint2 tmp2 = fast_div_modulo(tmp, ntj);
        const int jt = tmp2.y;
        tmp = tmp2.x;
        tmp2 = fast_div_modulo(tmp, nchannels_y);
        int zt = tmp2.y;
        tmp = tmp2.x;
        tmp2 = fast_div_modulo(tmp, nsamples_y);
        const int wt = tmp2.y;
        const int it = tmp2.x;

        // Defaults for regular matrix multiplication:
        int col_low        = jt*J;
        int col_high       = min(col_low + J, ncols_dst);
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
        int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

        if (ids_dst) {
            const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
            zt       = tsj.expert;
            col_low  = tsj.col_low;
            col_high = tsj.col_high;

            offset_y       = 0;
            offset_y_scale = 0;
            offset_dst     = 0;

            if (col_low == col_high) {
                kbc += blocks_per_ne00.z;
                kbc -= fastmodulo(kbc, blocks_per_ne00);

                kb0_start = 0;
                kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));

                continue;
            }

            __syncthreads();
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = ids_dst[col_low + j];
            }
            __syncthreads();
        }

        offset_y       += col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
        offset_y_scale += col_low;
        offset_dst     += it*I;

        const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

        const int tile_x_i_max = nrows_x - it*I - 1;

        const char * xz = LAMINA_MMQ_TAB_PICK(fastdiv(zt, channel_ratio));   // LAMINA: per-expert base
        const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + it*I*stride_row_x;

        const float * x_scale_tile = x_scale && ids_dst ? x_scale + zt : x_scale;

        constexpr bool fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false>
            (xz, x_gate, offset_x, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup, y_scale_tile,
             glu_op, glu_limit, x_scale_tile, gate_scale, stride_row_x, ncols_y, stride_col_dst,
             tile_x_i_max, col_high - col_low, kb0_start, kb0_stop);

        kbc += blocks_per_ne00.z;
        kbc -= fastmodulo(kbc, blocks_per_ne00);

        kb0_start = 0;
        kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));
    }

    if (kbc >= kbc_stop) {
        return;
    }

    int tmp = fastdiv(kbc, blocks_per_ne00);
    uint2 tmp2 = fast_div_modulo(tmp, ntj);
    const int jt = tmp2.y;
    tmp = tmp2.x;
    tmp2 = fast_div_modulo(tmp, nchannels_y);
    int zt = tmp2.y;
    tmp = tmp2.x;
    tmp2 = fast_div_modulo(tmp, nsamples_y);
    const int wt = tmp2.y;
    const int it = tmp2.x;

    // Defaults for regular matrix multiplication:
    int col_low        = jt*J;
    int col_high       = min(col_low + J, ncols_dst);
    int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
    int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
    int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

    if (ids_dst) {
        const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
        zt       = tsj.expert;
        col_low  = tsj.col_low;
        col_high = tsj.col_high;

        offset_y       = 0;
        offset_y_scale = 0;
        offset_dst     = 0;

        if (col_low == col_high) {
            return;
        }

        // The memory layout for the fixup buffer is always contiguous, therefore reset ids:
        __syncthreads();
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
            const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

            if (j0 + nwarps*warp_size > J && j >= J) {
                break;
            }

            ids_dst_shared[j] = j;
        }
        __syncthreads();
    }

    offset_y       += col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    offset_y_scale += col_low;
    offset_dst     += it*I;

    const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

    const int tile_x_i_max = nrows_x - it*I - 1;

    const char * xz = LAMINA_MMQ_TAB_PICK(fastdiv(zt, channel_ratio));   // LAMINA: per-expert base
    const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + it*I*stride_row_x;

    const float * x_scale_tile = x_scale && ids_dst ? x_scale + zt : x_scale;

    constexpr bool fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false>
        (xz, x_gate, offset_x, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup, y_scale_tile,
         glu_op, glu_limit, x_scale_tile, gate_scale, stride_row_x, ncols_y, stride_col_dst,
         tile_x_i_max, col_high - col_low, kb0_start, kb0_stop);
}

// ---- mirrored: launch_mul_mat_q (lines 1482-1605) ----
template <ggml_type type, int J>
static void launch_mul_mat_q_tab(ggml_backend_cuda_context & ctx, const mmq_args & args, const mmq_x_tab & tab, cudaStream_t stream) {
    constexpr bool fallback = false;               // LAMINA: the kernel's one instantiation
    constexpr ggml_prec prec_src1 = GGML_PREC_Q8;
    constexpr bool has_fusion = false;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;

    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
    GGML_ASSERT(config.nthreads % warp_size == 0);
    const int nwarps = config.nthreads / warp_size;
    const int nbytes_shared = mmq_get_nbytes_shared(config, cc);

    const dim3 block_dims(warp_size, nwarps, 1);

    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_tab<type, J>), nbytes_shared);

    const int I_dst = has_fusion ? config.I/2 : config.I; // Rows of dst per tile, see mul_mat_q.
    const int nti   = (args.nrows_x + I_dst - 1) / I_dst;
    const int ntzw  = args.nchannels_y * args.nsamples_y;
#if defined(GGML_USE_HIP)
    // For MoE the column tiles are tied to experts, so the column-innermost order does not improve the reuse of x in L2.
    // It also groups blocks with very different runtimes which schedules poorly on AMD GPUs, see #31599.
    // Therefore the row tiles are innermost for MoE. The column-innermost order is kept for dense multiplication.
    const bool rows_innermost = args.ids_dst != nullptr;
#else
    constexpr bool rows_innermost = false;
#endif // defined(GGML_USE_HIP)
    const dim3 block_nums_xy_tiling = rows_innermost ? dim3(nti, args.ntj, ntzw) : dim3(args.ntj, nti, ntzw);

    GGML_ASSERT(args.ids_dst || args.nchannels_y % args.nchannels_x == 0);
    GGML_ASSERT(                args.nsamples_y  % args.nsamples_x  == 0);
    const int channel_ratio = args.ids_dst ? 1 : args.nchannels_y / args.nchannels_x;
    const int sample_ratio  =                    args.nsamples_y  / args.nsamples_x;

    const uint3 blocks_per_ne00_fd = init_fastdiv_values(args.ncols_x / ggml_cuda_type_traits<type>::qk);
    const uint3 ntj_fd             = init_fastdiv_values(args.ntj);
    const uint3 nchannels_y_fd     = init_fastdiv_values(args.nchannels_y);
    const uint3 nsamples_y_fd      = init_fastdiv_values(args.nsamples_y);
    const uint3 channel_ratio_fd   = init_fastdiv_values(channel_ratio);
    const uint3 sample_ratio_fd    = init_fastdiv_values(sample_ratio);

    if (has_fusion || !config.stream_k) {
        GGML_ASSERT((rows_innermost ? args.ntj : nti) <= 65535); // gridDim.y limit
        mul_mat_q_tab<type, J><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>
            (LAMINA_MMQ_TAB_ARGS(tab), args.y, args.ids_dst, args.tile_spec, args.dst, nullptr,
             args.y_scale,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntj_fd);
        return;
    }

    // Stream-K adds scheduling and fixup overhead when regular tiling already provides enough parallel work.
    const int ntiles_dst = args.ntj * nti * ntzw;
    const int tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int tiles_efficiency_percent = 100 * ntiles_dst / (nsm*tiles_nwaves);
    // GCN and CDNA configs run several blocks per CU, so stream-k uses one block per occupancy slot.
    const bool multi_block_cu = GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    const int stream_k_blocks = multi_block_cu ? nsm * config.occupancy : nsm;

    const int k_chunks = (args.ncols_x + config.K_vram - 1) / config.K_vram;
    // LAMINA: upstream's force_tiling branch (GCN and CDNA alone) is left out

    GGML_ASSERT(ntiles_dst * blocks_per_ne00_fd.z < (1 << 30)); // Assert that variable kbc will not overflow.

    const int nwork = ntiles_dst * k_chunks; // Maximum number of CUDA blocks that can do useful work.
    int nblocks_stream_k = GGML_CUDA_CC_IS_NVIDIA(cc) && tiles_efficiency_percent >= 90 ? ntiles_dst : std::min(stream_k_blocks, nwork);
    if (multi_block_cu && ntiles_dst < nsm) {
        // Use a 512-thread budget per CU when the tiles do not fill the device.
        nblocks_stream_k = std::min(nwork, nsm * std::max(1, 512 / config.nthreads));
    }
    const dim3 block_nums_stream_k(nblocks_stream_k, 1, 1);

    const bool fixup_needed = ntiles_dst % block_nums_stream_k.x != 0;

    ggml_cuda_pool & pool = ctx.pool(id);
    ggml_cuda_pool_alloc<float> tmp_fixup(pool);
    if (fixup_needed) {
        tmp_fixup.alloc(block_nums_stream_k.x * config.J*config.I);
    }

    const dim3 block_nums_fixup(block_nums_stream_k.x, config.I/warp_size, 1);

    // GCN wave64 already halves the warp count relative to NVIDIA warp32, so halving nwarps again would halve fixup parallelism.
    const int nwarps_fixup = GGML_CUDA_CC_IS_GCN(cc) ? nwarps : nwarps/2;
    const dim3 block_dims_fixup(block_dims.x, nwarps_fixup, block_dims.z);

    mul_mat_q_tab<type, J><<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>
        (LAMINA_MMQ_TAB_ARGS(tab), args.y, args.ids_dst, args.tile_spec, args.dst, tmp_fixup.ptr,
         args.y_scale,
         blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
         channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
         sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
         ntj_fd);

    if (!fixup_needed) {
        return;
    }

    CUDA_CHECK(cudaGetLastError());
    mul_mat_q_stream_k_fixup<type, J, fallback, prec_src1><<<block_nums_fixup, block_dims_fixup, 0, stream>>>
        (args.ids_dst, args.tile_spec, args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,
         args.nrows_dst, nchannels_y_fd, args.stride_channel_dst, nsamples_y_fd, args.stride_sample_dst,
         ntj_fd);
}

// ---- mirrored: mul_mat_q_switch_J (lines 1607-1662) ----
template <ggml_type type>
static void mul_mat_q_tab_switch_J(ggml_backend_cuda_context & ctx, const mmq_args & args, const mmq_x_tab & tab, cudaStream_t stream) {
    switch (args.J_best) {
        case   8:
            launch_mul_mat_q_tab<type, 8>(ctx, args, tab, stream);
            break;
        case  16:
            launch_mul_mat_q_tab<type, 16>(ctx, args, tab, stream);
            break;
        case  24:
            launch_mul_mat_q_tab<type, 24>(ctx, args, tab, stream);
            break;
        case  32:
            launch_mul_mat_q_tab<type, 32>(ctx, args, tab, stream);
            break;
        case  40:
            launch_mul_mat_q_tab<type, 40>(ctx, args, tab, stream);
            break;
        case  48:
            launch_mul_mat_q_tab<type, 48>(ctx, args, tab, stream);
            break;
        case  56:
            launch_mul_mat_q_tab<type, 56>(ctx, args, tab, stream);
            break;
        case  64:
            launch_mul_mat_q_tab<type, 64>(ctx, args, tab, stream);
            break;
        case  72:
            launch_mul_mat_q_tab<type, 72>(ctx, args, tab, stream);
            break;
        case  80:
            launch_mul_mat_q_tab<type, 80>(ctx, args, tab, stream);
            break;
        case  88:
            launch_mul_mat_q_tab<type, 88>(ctx, args, tab, stream);
            break;
        case  96:
            launch_mul_mat_q_tab<type, 96>(ctx, args, tab, stream);
            break;
        case 104:
            launch_mul_mat_q_tab<type, 104>(ctx, args, tab, stream);
            break;
        case 112:
            launch_mul_mat_q_tab<type, 112>(ctx, args, tab, stream);
            break;
        case 120:
            launch_mul_mat_q_tab<type, 120>(ctx, args, tab, stream);
            break;
        case 128:
            launch_mul_mat_q_tab<type, 128>(ctx, args, tab, stream);
            break;
        default:
            fprintf(stderr, "J_best=%d\n", args.J_best);
            GGML_ABORT("fatal error");
    }
}
// clang-format on

template <ggml_type T>
bool mul_mat_q_tab_case(ggml_backend_cuda_context& ctx, const mmq_args& a, const mmq_x_tab& tab, cudaStream_t s) {
    // upstream would take the fallback configs, or the fused gate/up: not mirrored
    if (ggml_cuda_mmq_needs_fallback(a.nrows_x) || a.fusion.gate != nullptr) return false;
    mul_mat_q_tab_switch_J<T>(ctx, a, tab, s);
    return true;
}

}   // namespace lamina::prefill::mmq
