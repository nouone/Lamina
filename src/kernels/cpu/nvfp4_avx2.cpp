// src/kernels/cpu/nvfp4_avx2.cpp - NVFP4 expert rows (Inkling 2's) for several tokens at once, BIT-EXACT against
// ggml-cpu's own dot product.
//
// ggml-cpu is built for AVX2 here (LAMINA_PORTABLE: GGML_AVX2=ON, GGML_AVX512=OFF), so its vec_dot for NVFP4 is the
// __AVX2__ branch of ggml-cpu/arch/x86/quants.c, ggml_vec_dot_nvfp4_q8_0.  The function below is that branch with
// the loop over tokens moved inside the loop over blocks: the weights' values, their absolute values and the block
// scales are done once a block, and every token then runs ggml's integer chain and float operations in ggml's order -
// so each token's result is ggml's to the bit (native_expert_parity checks it), whatever the number of tokens.
#include "lamina/kernels/cpu/nvfp4_avx2.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "f16c.hpp"
#include "ggml-common.h"

#include <immintrin.h>

namespace lamina::kernels::cpu {
namespace {

constexpr int MAXT = kMmvqMaxCols;   // the verify window's tokens per group

// ---- ggml's helper (ggml-cpu/arch/x86/quants.c, the AVX2 form), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
// ---- NVFP4 x Q8_0 (ggml_vec_dot_nvfp4_q8_0, __AVX2__): a block of 64 values in four sub-blocks of 16, each with a
// UE4M3 scale (ggml_ue4m3_to_fp32: its table's values, half the E4M3 value), against two Q8_0 blocks.  The weights'
// int8 values (kvalues_fp4 by nibble), their absolute values and the scales once a block; each token ggml's products,
// its scales' products and its two fused adds in ggml's order.
// (a table, as ggml-cpu's GGML_CPU_UE4M3_TO_FP32 on x86: ggml_ue4m3_to_fp32's values, m 2^-9 or (1 + m / 8) 2^(e - 7)
// halved - exact in floats; made at compile time: a static initialiser here would run AVX2 code on every CPU,
// tools/check_isa_guard.py)
struct Ue4m3 {
    float v[256] = {};
    constexpr Ue4m3() {
        for (int x = 0; x < 256; ++x) {
            const int e = (x >> 3) & 0xF, m = x & 0x7;
            float raw = e == 0 ? (float) m : 1.0f + (float) m / 8.0f;
            for (int k = 0; k < (e == 0 ? 9 : 7 - e); ++k) raw *= 0.5f;
            for (int k = 0; k < e - 7; ++k) raw *= 2.0f;
            v[x] = x == 0 || x == 0x7F ? 0.0f : raw * 0.5f;
        }
    }
};
constexpr Ue4m3 k_ue4m3{};
inline float ue4m3(uint8_t x) { return k_ue4m3.v[x]; }
void nvfp4_dot(const block_nvfp4* x, int nb, const void* const* act, int nt, float* res) {
    const __m128i values128 = _mm_loadu_si128((const __m128i*) kvalues_fp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);
    __m256 acc[MAXT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m128i q4bits_01 = _mm_loadu_si128((const __m128i*) (x[ib].qs + 0));
        const __m128i q4bits_23 = _mm_loadu_si128((const __m128i*) (x[ib].qs + 16));
        const __m128i q4_01_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_01, m4b));
        const __m128i q4_01_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_01, 4), m4b));
        const __m128i q4_23_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_23, m4b));
        const __m128i q4_23_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_23, 4), m4b));
        const __m256i q4_01 =
            _mm256_set_m128i(_mm_unpackhi_epi64(q4_01_lo, q4_01_hi), _mm_unpacklo_epi64(q4_01_lo, q4_01_hi));
        const __m256i q4_23 =
            _mm256_set_m128i(_mm_unpackhi_epi64(q4_23_lo, q4_23_hi), _mm_unpacklo_epi64(q4_23_lo, q4_23_hi));
        const __m256i a01 = _mm256_sign_epi8(q4_01, q4_01), a23 = _mm256_sign_epi8(q4_23, q4_23);
        const float u0 = ue4m3(x[ib].d[0]), u1 = ue4m3(x[ib].d[1]), u2 = ue4m3(x[ib].d[2]), u3 = ue4m3(x[ib].d[3]);
        for (int t = 0; t < nt; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + 2 * ib;
            const __m256i q8_01 = _mm256_loadu_si256((const __m256i*) y[0].qs);
            const __m256i q8_23 = _mm256_loadu_si256((const __m256i*) y[1].qs);
            const __m256i p_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a01, _mm256_sign_epi8(q8_01, q4_01)), mone);
            const __m256i p_2 = _mm256_madd_epi16(_mm256_maddubs_epi16(a23, _mm256_sign_epi8(q8_23, q4_23)), mone);
            const float dy0 = h2f(y[0].d), dy1 = h2f(y[1].d);
            const float s0 = u0 * dy0, s1 = u1 * dy0, s2 = u2 * dy1, s3 = u3 * dy1;
            const __m256 scales01 = _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0));
            const __m256 scales23 = _mm256_set_m128(_mm_set1_ps(s3), _mm_set1_ps(s2));
            acc[t] = _mm256_fmadd_ps(scales01, _mm256_cvtepi32_ps(p_1), acc[t]);
            acc[t] = _mm256_fmadd_ps(scales23, _mm256_cvtepi32_ps(p_2), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]);
}

}   // namespace

void nvfp4_dots(const uint8_t* row, int n, const void* const* act, int nt, float* res) {
    for (int t0 = 0; t0 < nt; t0 += MAXT)
        nvfp4_dot((const block_nvfp4*) row, n / QK_NVFP4, act + t0, nt - t0 < MAXT ? nt - t0 : MAXT, res + t0);
}

}   // namespace lamina::kernels::cpu
