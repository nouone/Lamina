// src/prefill/mmq_fixup.cu - MMQ's stream-k fixup (ggml-cuda mmq.cuh's mul_mat_q_stream_k_fixup, MIT), instantiated
// here alone for every MMQ type's launcher: the ggml overlay (cmake/lamina_ggml_tq_overlay.cmake) makes it a template
// of what its code reads, the tile's width, the row layout, its threads, the tile's rows and the k loop's blocks a
// step, where ggml's is a template of the type, so each type's TU compiled the same bodies again.
#include "mmq.cuh"

namespace {

// The configs of the GPUs Lamina runs on (compute capability 8.0 and newer: ggml's Ampere and Blackwell tables) give
// every MMQ launch 256 threads, the fixup half of them, and tiles of 128 rows.
constexpr int kThreads = 128;
constexpr int kRows = 128;

template <bool fallback, int blocks_per_iter>
void launch(int J, dim3 grid, dim3 block, cudaStream_t s, const lamina_mmq_fixup_args& a) {
    switch (J) {
#define LAMINA_FIXUP_J(j)                                                                                              \
    case j:                                                                                                            \
        mul_mat_q_stream_k_fixup<j, fallback, kThreads, kRows, blocks_per_iter><<<grid, block, 0, s>>>(                \
            a.ids_dst, a.tile_spec, a.dst, a.tmp_last_tile, a.blocks_per_ne00, a.nrows_x, a.ncols_dst,                 \
            a.stride_col_dst, a.nchannels_y, a.stride_channel_dst, a.nsamples_y, a.stride_sample_dst, a.ntj);          \
        return;
        LAMINA_FIXUP_J(8)
        LAMINA_FIXUP_J(16)
        LAMINA_FIXUP_J(24)
        LAMINA_FIXUP_J(32)
        LAMINA_FIXUP_J(40)
        LAMINA_FIXUP_J(48)
        LAMINA_FIXUP_J(56)
        LAMINA_FIXUP_J(64)
        LAMINA_FIXUP_J(72)
        LAMINA_FIXUP_J(80)
        LAMINA_FIXUP_J(88)
        LAMINA_FIXUP_J(96)
        LAMINA_FIXUP_J(104)
        LAMINA_FIXUP_J(112)
        LAMINA_FIXUP_J(120)
        LAMINA_FIXUP_J(128)
#undef LAMINA_FIXUP_J
    }
    GGML_ABORT("MMQ stream-k fixup: no instance for a tile width of %d", J);
}

template <int blocks_per_iter>
void launch(int J, bool fallback, dim3 grid, dim3 block, cudaStream_t s, const lamina_mmq_fixup_args& a) {
    if (fallback) launch<true, blocks_per_iter>(J, grid, block, s, a);
    else launch<false, blocks_per_iter>(J, grid, block, s, a);
}

}   // namespace

void lamina_mmq_fixup(int J, bool fallback, int nthreads, int I, int blocks_per_iter, dim3 grid, dim3 block,
                      cudaStream_t stream, const lamina_mmq_fixup_args& a) {
    if (nthreads != kThreads || I != kRows) {
        GGML_ABORT("MMQ stream-k fixup: no instance for %d threads and tiles of %d rows", nthreads, I);
    }
    // a step's 256 values (512: the FP4 tensor cores') over blocks of 32-256
    switch (blocks_per_iter) {
        case 1: launch<1>(J, fallback, grid, block, stream, a); return;
        case 2: launch<2>(J, fallback, grid, block, stream, a); return;
        case 4: launch<4>(J, fallback, grid, block, stream, a); return;
        case 8: launch<8>(J, fallback, grid, block, stream, a); return;
        case 16: launch<16>(J, fallback, grid, block, stream, a); return;
    }
    GGML_ABORT("MMQ stream-k fixup: no instance for %d blocks a step", blocks_per_iter);
}
