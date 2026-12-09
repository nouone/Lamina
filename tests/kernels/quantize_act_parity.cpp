// tests/kernels/quantize_act_parity.cpp - the parity test for the activation quantizers' arithmetic: the fp16
// conversion of their scales (f16_bits.hpp) against numpy's float16, and the Q8_K quantizer against a host
// transcription of ggml's `quantize_row_q8_K_ref`.
//
// THE CHECK IS ON THE BYTES, not on dequantized values: a quantizer that rounds a few integers differently stays
// within a rounding step of the reference's values and still disagrees with ggml.  Comparing the blocks catches that
// directly.
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

// A host transcription of ggml's `quantize_row_q8_K_ref` (ggml-quants.c L2768), including `nearest_int`.
//
// NOTE WHICH REFERENCE THIS IS.  A numpy transcription would multiply in
// FLOAT64 (`iscale * blk.astype(np.float64)`), while ggml multiplies in FLOAT32 before `nearest_int`.  The
// oracle is ggml, so this follows ggml.  The two agree except where an f32 product lands exactly on a tie or
// a rounding boundary, which is exactly the regime the "exact ties" case below constructs.
int nearest_int_host(float fval) {
    const float val = fval + 12582912.0f;
    int i;
    std::memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

void reference_q8_K(const float* x, long long n, std::vector<uint8_t>& blocks, std::vector<float>& back,
                    float scale_num) {
    const int QK = 256;
    blocks.assign((size_t) (n / QK) * 292, 0);
    back.assign((size_t) n, 0.0f);
    for (long long b = 0; b < n / QK; ++b) {
        const float* xb = x + b * QK;
        uint8_t* out = &blocks[(size_t) b * 292];
        float max = 0.0f, amax = 0.0f;
        for (int j = 0; j < QK; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }   // STRICTLY greater: ties keep the FIRST maximum
        }
        if (amax == 0.0f) continue;             // d = 0, qs = 0, bsums = 0 (see the kernel note)
        const float iscale = scale_num / max;   // -127 by default; -128 is the rival reading
        int8_t* qs = (int8_t*) (out + 4);
        for (int j = 0; j < QK; ++j) {
            const int v = nearest_int_host(iscale * xb[j]);
            qs[j] = (int8_t) std::min(127, v);
        }
        int16_t* bsums = (int16_t*) (out + 4 + QK);
        for (int j = 0; j < QK / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) sum += qs[j * 16 + ii];
            bsums[j] = (int16_t) sum;
        }
        const float d = 1.0f / iscale;
        std::memcpy(out, &d, 4);
        for (int j = 0; j < QK; ++j) back[(size_t) (b * QK + j)] = (float) qs[j] * d;
    }
}

int run_case_k(const char* name, const std::vector<float>& x) {
    const long long n = (long long) x.size();
    std::vector<uint8_t> r_blocks, g_blocks((size_t) (n / 256) * 292);
    std::vector<float> r_back;
    reference_q8_K(x.data(), n, r_blocks, r_back, -127.0f);

    float* d_x = nullptr;
    uint8_t* d_b = nullptr;
    check(cudaMalloc(&d_x, (size_t) n * sizeof(float)), "malloc x");
    check(cudaMalloc(&d_b, g_blocks.size()), "malloc blocks");
    check(cudaMemcpy(d_x, x.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    lamina::kernels::quantize_q8_K(d_x, d_b, n, nullptr);
    check(cudaMemcpy(g_blocks.data(), d_b, g_blocks.size(), cudaMemcpyDeviceToHost), "back blocks");

    long long byte_bad = 0, first_bad = -1;
    for (size_t i = 0; i < g_blocks.size(); ++i)
        if (g_blocks[i] != r_blocks[i]) {
            if (first_bad < 0) first_bad = (long long) i;
            ++byte_bad;
        }
    std::printf("  %-26s blocks %s (%lld bad bytes)\n", name, byte_bad ? "*** WRONG ***" : "byte-exact", byte_bad);
    if (first_bad >= 0) {
        // Say WHERE and WHAT, because "1 element in 524288" is the signature of a rounding boundary and not
        // of a wrong formula - and the two need completely different responses.
        const size_t blk = (size_t) first_bad / 292, off = (size_t) first_bad % 292;
        const char* where = off < 4 ? "d (the f32 scale)" : (off < 260 ? "qs (the quants)" : "bsums");
        std::printf("      first bad byte: block %zu offset %zu = %s   ref %02x  got %02x\n", blk, off, where,
                    r_blocks[(size_t) first_bad], g_blocks[(size_t) first_bad]);
        if (off >= 4 && off < 260) {
            const int j = (int) off - 4;
            const float xv = x[(size_t) (blk * 256 + j)];
            float mx = 0.0f;
            for (int k = 0; k < 256; ++k) {
                const float ax = std::fabs(x[(size_t) (blk * 256 + k)]);
                if (ax > std::fabs(mx)) mx = x[(size_t) (blk * 256 + k)];
            }
            const float isc = -127.0f / mx;
            const float prod = isc * xv;
            std::printf("      element %d: x %.9g  max %.9g  iscale %.9g  iscale*x %.9g (frac %.6f)\n", j, (double) xv,
                        (double) mx, (double) isc, (double) prod, (double) (prod - std::floor(prod)));
        } else if (off < 4) {
            float rd, gd;
            std::memcpy(&rd, &r_blocks[(size_t) (blk * 292)], 4);
            std::memcpy(&gd, &g_blocks[(size_t) (blk * 292)], 4);
            std::printf("      d: ref %.9g  got %.9g\n", (double) rd, (double) gd);
        }
    }
    cudaFree(d_x);
    cudaFree(d_b);
    return (int) byte_bad;
}

}   // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else {
            std::fprintf(stderr, "usage: quantize_act_parity [--selftest]\n");
            return 2;
        }
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    int bad = 0;

    // ============================== the fp16 conversion itself ==============================
    //
    // REGRESSION CHECK FOR A BUG THAT SHIPPED.  The private encoder in `quantize_act.cu` - and the identical
    // one in `shared_expert.cu` - tested `if (exp >= 31)` to catch an out-of-range exponent, which conflates
    // an f32 INF/NAN (raw exponent 255) with a FINITE value too large for fp16.  Every finite overflow came
    // back as a NaN instead of saturating to inf.  **Neither file's fixture could see it, because every value
    // in both is O(1)** - a quantizer's fixture scales by a max that is never near 65504.  A
    // numpy-generated oracle caught it on the first run.
    //
    // The decoder in this same test had the matching defect in the other direction: it flushed fp16
    // SUBNORMALS to zero, so 0x0001 decoded as 0.0 instead of 2^-24.
    //
    // These are the exact values, asserted against what numpy's float16 says.  They are here rather than
    // only in `qsa_parity` because this is the file that OWNS the Q8_0/Q8_K scales, and a scale that is NaN
    // poisons a whole block silently.
    {
        struct F16Case {
            float in;
            uint16_t want;
            const char* what;
        };
        const F16Case cases[] = {
            {1e30f, 0x7C00u, "1e30 -> +inf (finite overflow)"},
            {-1e30f, 0xFC00u, "-1e30 -> -inf"},
            {65536.0f, 0x7C00u, "65536 -> +inf (just past fp16 max)"},
            // FLT_MAX is 3.4028235e38, so `1e45f` is not even a legal literal; 3e38 is the largest finite
            // f32 that still overflows fp16, which is what this case is for.
            {3.0e38f, 0x7C00u, "3e38 (near FLT_MAX) -> +inf"},
            {65504.0f, 0x7BFFu, "65504 -> the largest finite fp16, NOT inf"},
            // The boundary, checked against numpy: 65520.0 is the exact tie between 65504 and the
            // "next" fp16 (65536 = inf) and rounds to EVEN, i.e. to inf; 65519.996 is below it and stays
            // finite.  The first version of this table asserted inf for 65519.996 - the FIXTURE was wrong and
            // the kernel was right, which is why the expected bits are quoted from numpy rather than reasoned.
            {65519.996f, 0x7BFFu, "65519.996 -> just below the boundary, still finite"},
            {65520.0f, 0x7C00u, "65520.0 -> the exact tie, rounds to even = inf"},
            {65536.0f, 0x7C00u, "65536 -> past fp16 max"},
            {5.9604645e-8f, 0x0001u, "2^-24 -> the smallest subnormal, NOT zero"},
            {1.0f, 0x3C00u, "1.0"},
            {0.0f, 0x0000u, "0.0"},
        };
        int fp16_bad = 0;
        for (const F16Case& fc : cases) {
            const uint16_t got = lamina::kernels::f16_from_f32(fc.in);
            if (got != fc.want) {
                std::printf("    *** %s: want 0x%04X got 0x%04X\n", fc.what, fc.want, got);
                ++fp16_bad;
            }
        }
        // and the reverse direction on the pattern that was flushed
        const float sub = lamina::kernels::f32_from_f16(0x0001u);
        const bool sub_ok = (sub == 5.9604645e-8f);
        std::printf("  %-44s %s (%d of %d wrong)\n", "f32->f16 overflow saturates, not NaN",
                    fp16_bad ? "*** NO ***" : "yes", fp16_bad, (int) (sizeof cases / sizeof cases[0]));
        std::printf("  %-44s %s (0x0001 -> %.9g, want 2^-24)\n", "f16->f32 keeps subnormals",
                    sub_ok ? "yes" : "*** NO ***", (double) sub);
        if (fp16_bad) bad += fp16_bad;
        if (!sub_ok) ++bad;
    }

    // ============================== Q8_K ==============================
    //
    // The K-quants' activation: 2.89 GiB of dense weights - the attention projections and `ssm_out`.  The
    // oracle here is GGML's C reference, and the traps are the two the source comments warn about.
    std::printf("\nQ8_K  (ggml block_q8_K: 292 bytes / 256 elements, {f32 d; i8 qs[256]; i16 bsums[16]})\n");
    int bad_k = 0;
    const long long NK = 256 * 2048;

    std::vector<float> ka((size_t) NK);
    for (auto& v : ka) v = gauss(rng);
    bad_k += run_case_k("random normal", ka);

    std::vector<float> kb((size_t) NK);
    for (auto& v : kb) v = gauss(rng) * 1e-7f;   // tiny: the scale is far from fp16-representable
    bad_k += run_case_k("small magnitude (1e-7)", kb);

    std::vector<float> kc((size_t) NK, 0.0f);
    bad_k += run_case_k("all zero", kc);

    // EXACT TIES.  `nearest_int` is round-half-to-EVEN (the 12582912.0f magic number); `roundf` is
    // half-AWAY-FROM-ZERO.  They differ only when `iscale*x` is exactly k+0.5, which never happens on real
    // data - so this fixture MANUFACTURES it: with max = 127.0 and iscale = -1.0, x = -(k+0.5) gives exactly
    // k+0.5, and the two rules disagree for every EVEN k.
    std::vector<float> kd((size_t) NK, 0.0f);
    for (long long blk = 0; blk < NK / 256; ++blk)
        for (int j = 0; j < 256; ++j) kd[(size_t) (blk * 256 + j)] = -(float) ((j % 100) + 0.5f);
    for (long long blk = 0; blk < NK / 256; ++blk) kd[(size_t) (blk * 256)] = 127.0f;   // fixes max = 127
    bad_k += run_case_k("exact .5 ties (half-to-even)", kd);
    {
        // assert the tie fixture can SEE the difference before trusting the comparison above
        std::vector<uint8_t> rb;
        std::vector<float> rback;
        reference_q8_K(kd.data(), NK, rb, rback, -127.0f);
        long long ties = 0, differ = 0;
        for (long long i = 0; i < NK; ++i) {
            const float t = -kd[(size_t) i];
            if (t - std::floor(t) == 0.5f) {
                ++ties;
                const int even = nearest_int_host(t);
                const int away = (int) std::round(t);
                if (even != away) ++differ;
            }
        }
        std::printf("  %-26s %lld ties, %lld where half-to-even != half-away (%.1f%%)\n", "  tie fixture discriminates",
                    ties, differ, ties ? 100.0 * (double) differ / ties : 0.0);
        if (differ < ties / 3) {
            std::printf("    *** the tie fixture cannot see the rounding rule ***\n");
            ++bad_k;
        }
    }

    // THE -127 TRAP.  ggml uses `-127/max`; the `-128` version sits COMMENTED OUT in the source, and using it
    // is a 0.79% scaling error that leaves a working-looking activation.  Computed with the rival constant
    // and required to differ.
    {
        std::vector<uint8_t> r127, r128;
        std::vector<float> b127, b128;
        reference_q8_K(ka.data(), NK, r127, b127, -127.0f);
        reference_q8_K(ka.data(), NK, r128, b128, -128.0f);
        double diff = 0, m = 0;
        long long qdiffer = 0;
        for (long long i = 0; i < NK; ++i) {
            diff += std::fabs(b127[(size_t) i] - b128[(size_t) i]);
            m += std::fabs(b127[(size_t) i]);
        }
        for (size_t i = 4; i < r127.size(); ++i)
            if (r127[i] != r128[i]) ++qdiffer;
        // The expected size of the effect is exactly (1 - 127/128) = 0.78% of the magnitude, so the floor is
        // 0.5% - below what the rival constant must produce and far above any noise.  The byte count is the
        // blunter evidence and is reported alongside it: about a third of the quants differ.
        std::printf("  %-26s %-4s (%.3f%% of magnitude, %lld bytes differ)\n", "-127 vs -128 scale observable",
                    diff / m > 0.005 ? "yes" : "*** NO ***", 100.0 * diff / m, qdiffer);
        if (!(diff / m > 0.005)) ++bad_k;
    }

    std::printf("\nquantize_act: %d failures over the fp16 cases and 4 Q8_K distributions\n", bad + bad_k);
    if (bad + bad_k) return 1;
    if (selftest) std::printf("quantize_act_parity OK\n");
    return 0;
}
