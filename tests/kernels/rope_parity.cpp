// tests/kernels/rope_parity.cpp - the parity test for NEOX partial RoPE: native_rope_apply, whose rotation
// (mrope.hpp's rope_cs) every rope kernel shares.
//
// TWO CHECKS, deliberately separated so each can be tight:
//
//   1. THE ROTATION (the kernel's own angles, pos * powf(...) through the fast cosf/sinf) against the float64
//      rotation.
//   2. THE PAIRING, structurally: under NEOX a dim-0 input moves dim half and not dim 1.
//
// A single end-to-end comparison would have had to carry one loose tolerance for both, and the interesting failure -
// the NEOX pairing being wrong - is a PERMUTATION that a loose tolerance over all 256 dims would happily accept.
#include "lamina/kernels/native_rope.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kNRot = 64;   // the artifact's rope.dimension_count, the one native_rope_apply rotates
constexpr int kHeadDim = 256;
constexpr int kRows = 24 * 8;   // 24 heads over 8 positions
constexpr int kMaxPos = 32;
constexpr int kHalf = kNRot / 2;
constexpr double kPlainTol = 1e-5;   // the fast cosf/sinf of angles up to 31 rad (measured: 2.9e-6)

// The row's input magnitude, not the element's own value: a*c - b*s cancels, so an element whose result is near zero
// reports a large relative error for a 1-ULP absolute one.  Every output is a combination of two inputs with
// |cos|,|sin| <= 1, so the largest input in the row is the computation's scale.
std::vector<double> row_scales(const std::vector<float>& x) {
    std::vector<double> s((size_t) kRows, 0.0);
    for (int r = 0; r < kRows; ++r) {
        double m = 0;
        for (int d = 0; d < kHeadDim; ++d) m = std::max(m, (double) std::fabs(x[(size_t) r * kHeadDim + d]));
        s[(size_t) r] = m > 1e-30 ? m : 1e-30;
    }
    return s;
}

// worst |ref - got| over the row's scale; `over`: the elements past `tol`
double worst_rel(const std::vector<double>& ref, const std::vector<float>& got, const std::vector<double>& scale,
                 double tol, long long& over) {
    double worst = 0.0;
    over = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double rel = std::fabs(ref[i] - (double) got[i]) / scale[i / (size_t) kHeadDim];
        if (!(rel <= worst)) worst = rel;
        if (!(rel <= tol)) ++over;
    }
    return worst;
}

}   // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else {
            std::fprintf(stderr, "usage: rope_parity [--selftest]\n");
            return 2;
        }
    }
    lamina::kernels::RopeScaling sc;   // unscaled, rope.freq_base 1e7
    sc.freq_base = 1.0e7;
    int bad = 0;

    std::mt19937 rng(11);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> x((size_t) kRows * kHeadDim);
    for (auto& v : x) v = gauss(rng);
    std::vector<int> pos((size_t) kRows);
    for (int r = 0; r < kRows; ++r) pos[(size_t) r] = r % kMaxPos;
    const std::vector<double> scale = row_scales(x);

    float *d_x = nullptr, *d_out = nullptr;
    int* d_pos = nullptr;
    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st), "stream");
    check(cudaMalloc(&d_x, x.size() * sizeof(float)), "malloc x");
    check(cudaMalloc(&d_out, x.size() * sizeof(float)), "malloc out");
    check(cudaMalloc(&d_pos, pos.size() * sizeof(int)), "malloc pos");
    check(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    check(cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice), "copy pos");

    // ---- 1. the rotation from the kernel's own angles, against the float64 rotation
    {
        std::vector<double> ref(x.size());
        for (int r = 0; r < kRows; ++r) {
            const float* xr = &x[(size_t) r * kHeadDim];
            double* orow = &ref[(size_t) r * kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) orow[d] = xr[d];   // the tail passes through
            for (int i = 0; i < kHalf; ++i) {
                const double ang = (double) pos[(size_t) r] * std::pow(sc.freq_base, -2.0 * i / (double) kNRot);
                const double c = std::cos(ang), s = std::sin(ang), a = xr[i], b = xr[kHalf + i];
                orow[i] = a * c - b * s;   // the NEOX pair (i, i + n_rot/2)
                orow[kHalf + i] = a * s + b * c;
            }
        }
        lamina::kernels::native_rope_apply(d_x, d_out, kRows, kHeadDim, kNRot, sc, d_pos, st);
        check(cudaStreamSynchronize(st), "rotation");
        std::vector<float> got(x.size());
        check(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "back");
        long long over = 0;
        const double worst = worst_rel(ref, got, scale, kPlainTol, over);
        std::printf("  rotation against float64          %s (%lld of %zu over %.0e, worst rel %.3e)\n",
                    over ? "*** WRONG ***" : "agrees", over, ref.size(), kPlainTol, worst);
        bad += (int) over;
    }

    // ---- 2. THE PAIRING, asserted structurally rather than as a tolerance.  NEOX pairs (i, i+half); the
    // adjacent-pair convention would pair (2i, 2i+1).  Feed an input that is 1 at dim 0 and 0 elsewhere, and
    // check WHICH dims move: under NEOX only dims 0 and half may change, under the adjacent convention only
    // dims 0 and 1 may.  A tolerance over all 256 dims cannot tell the two apart.
    {
        std::vector<float> e((size_t) kHeadDim, 0.0f);
        e[0] = 1.0f;
        std::vector<float> o((size_t) kHeadDim, 0.0f);
        check(cudaMemcpy(d_x, e.data(), e.size() * sizeof(float), cudaMemcpyHostToDevice), "copy e");
        // position 7, NOT position 0: at pos 0 sin is exactly 0, so dim half legitimately does not move and
        // the check would report the correct kernel as wrong.
        int p7 = 7;
        check(cudaMemcpy(d_pos, &p7, sizeof(int), cudaMemcpyHostToDevice), "copy p7");
        lamina::kernels::native_rope_apply(d_x, d_out, 1, kHeadDim, kNRot, sc, d_pos, st);
        check(cudaStreamSynchronize(st), "pairing");
        check(cudaMemcpy(o.data(), d_out, o.size() * sizeof(float), cudaMemcpyDeviceToHost), "back e");
        const bool adjacent_moved = (o[1] != 0.0f);
        const bool neox_moved = (o[kHalf] != 0.0f);
        std::printf("  pairing: dim 0 set -> NEOX moves dim %d (o[half]=%.6f), adjacent would move dim 1 "
                    "(o[1]=%.6f)   %s\n",
                    kHalf, (double) o[kHalf], (double) o[1],
                    (neox_moved && !adjacent_moved) ? "NEOX confirmed" : "*** WRONG CONVENTION ***");
        if (!(neox_moved && !adjacent_moved)) ++bad;
    }

    for (void* p : {(void*) d_x, (void*) d_out, (void*) d_pos}) cudaFree(p);
    cudaStreamDestroy(st);
    std::printf("\nrope: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("rope_parity OK\n");
    return 0;
}
