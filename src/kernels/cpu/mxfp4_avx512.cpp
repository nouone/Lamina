// src/kernels/cpu/mxfp4_avx512.cpp - MXFP4 rows against several tokens at once.
//
// ggml's x86 dot product for MXFP4 is AVX2 and takes one token, so each token decodes the weights again. Here 64
// weights (two blocks) are decoded once for up to eight tokens. The weights go into vpdpbusd's unsigned side with 16
// added, and each token's -16 * sum(x) is the sum it starts from, so the integer sums are ggml's. Lanes 0-7 hold what
// ggml's first accumulator holds and lanes 8-15 its second, so the float sums round as ggml's do too.
#include "lamina/kernels/cpu/mxfp4_avx512.hpp"

#include "f16c.hpp"

#include <immintrin.h>

#include <math.h>
#include <string.h>

namespace lamina::kernels::cpu {
namespace {

// No standard containers or algorithms here: the linker could keep this file's AVX-512 copy of them for every caller.
constexpr int kTokens = 8;                    // to a pass: their sums stay in registers
constexpr int kMaxPairs = 64;                 // n up to 4096
constexpr size_t kWeights = 17, kActs = 34;   // block_mxfp4: e, 16 bytes of nibbles; block_q8_0: d (fp16), 32 int8

struct ActPair {   // two Q8_0 blocks
    __m512i x, start;
    __m512 d;
};

struct Exponents {
    float v[256];
    Exponents() {
        for (int e = 0; e < 256; ++e) v[e] = ldexpf(1.f, e - 128);   // half of E8M0: the values are doubled
    }
};

inline __m512 pair(float a, float b) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(a)), _mm256_set1_ps(b), 1);
}

inline float half(const uint8_t* p) {
    uint16_t h;
    memcpy(&h, p, sizeof(h));
    return h2f(h);
}

/// ggml's hsum_float_8 of the two accumulators' sum
inline float sum(__m512 acc) {
    const __m256 v = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}

template <int N>
void rows(const uint8_t* w, size_t row_bytes, int pairs, const ActPair* acts, float* const* out, int r0, int r1) {
    static const Exponents exponents;
    const __m512i table =
        _mm512_broadcast_i32x4(_mm_setr_epi8(16, 17, 18, 19, 20, 22, 24, 28, 16, 15, 14, 13, 12, 10, 8, 4));
    const __m512i nibble = _mm512_set1_epi8(0x0f);
    const __m512i shift = _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = w + size_t(r) * row_bytes;
        __m512 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm512_setzero_ps();
        for (int p = 0; p < pairs; ++p, b += 2 * kWeights) {
            const __m256i q0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 1)));
            const __m256i q1 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + kWeights + 1)));
            const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            const __m512i v = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srlv_epi64(q, shift), nibble));
            const __m512 e = pair(exponents.v[b[0]], exponents.v[b[kWeights]]);
            const ActPair* a = acts + size_t(p) * N;
            for (int t = 0; t < N; ++t) {
                const __m512i s = _mm512_dpbusd_epi32(a[t].start, v, a[t].x);
                acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(a[t].d, e), _mm512_cvtepi32_ps(s), acc[t]);
            }
        }
        for (int t = 0; t < N; ++t) out[t][r] = sum(acc[t]);
    }
}

}   // namespace

void mxfp4_rows512(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                   int r1) {
    alignas(64) static thread_local ActPair packed[kMaxPairs * kTokens];
    const int pairs = n / 64;
    using Fn = void (*)(const uint8_t*, size_t, int, const ActPair*, float* const*, int, int);
    static constexpr Fn fn[kTokens] = {rows<1>, rows<2>, rows<3>, rows<4>, rows<5>, rows<6>, rows<7>, rows<8>};
    const __m512i sixteen = _mm512_set1_epi8(16);
    for (int first = 0; first < nt; first += kTokens) {
        const int count = nt - first < kTokens ? nt - first : kTokens;
        for (int t = 0; t < count; ++t) {
            const auto* x = static_cast<const uint8_t*>(act[first + t]);
            for (int p = 0; p < pairs; ++p, x += 2 * kActs) {
                ActPair& a = packed[size_t(p) * count + t];
                a.x = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 2))),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + kActs + 2)), 1);
                a.start =
                    _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_dpbusd_epi32(_mm512_setzero_si512(), sixteen, a.x));
                a.d = pair(half(x), half(x + kActs));
            }
        }
        fn[count - 1](w, row_bytes, pairs, packed, out + first, r0, r1);
    }
}

}   // namespace lamina::kernels::cpu
