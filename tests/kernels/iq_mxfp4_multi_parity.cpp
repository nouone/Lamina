// MXFP4 multi-column MMVQ against the single-column calls and a float reference.
//
//     build-nemo/Release/iq_mxfp4_multi_parity
//
// WHY IT EXISTS.  MXFP4 had no Cols specialization in `iq_mmvq`, so a batch of
// 2..8 columns fell through to `mmvq_kernel`, which called `row_dot` once per
// column and re-read every weight row for each one.  `mmvq_mxfp4_multi_kernel`
// walks a row once and pairs the codes with every column.  Its arithmetic is
// `vec_dot_mxfp4_q8_1`'s, accumulation order included, so each column must be
// the single-column kernel's value to the bit.
//
// WHAT IT COMPARES.  One ncols-column call against ncols single-column calls
// over the same Q8_1 bytes (bitwise, the contract), and both against the
// float product over the dequantized rows (`iq_dequant_f32`, the independent
// path: relative error only, the activation rounding's size).
#include "lamina/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

const int WIDTHS[] = {2, 3, 4, 8};   // the ncols the multi-column branch covers

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

int run_case(int n_in, int n_out, cudaStream_t s) {
    const int type = lamina::GgmlType::MXFP4;
    const size_t row_bytes = lamina::kernels::iq_row_bytes(type, n_in);
    const size_t wbytes = row_bytes * (size_t) n_out;
    const int MAXC = 8;

    std::mt19937 rng(4242u + (unsigned) n_in);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    // block_mxfp4: uint8_t e, then qs[16].  Sane exponents keep the outputs
    // finite (random bytes there would put inf and NaN in and prove nothing).
    for (size_t i = 0; i < w.size(); i += 17) w[i] = (uint8_t) (120 + rng() % 8);

    std::vector<float> x((size_t) MAXC * n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);

    void* dw = nullptr;
    void* xq = nullptr;
    float* dy = nullptr;
    float* dref = nullptr;
    const size_t xq_bytes = (size_t) MAXC * (size_t) (n_in / 32) * 36;
    if (!ck(cudaMalloc(&dw, wbytes), "malloc w") || !ck(cudaMalloc(&xq, xq_bytes), "malloc xq") ||
        !ck(cudaMalloc(&dy, (size_t) MAXC * n_out * 4), "malloc y") ||
        !ck(cudaMalloc(&dref, (size_t) n_out * n_in * 4), "malloc ref"))
        return 1;
    if (!ck(cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice), "copy w")) return 1;

    // Activations are a device buffer; quantize_q8_1_rows reads floats.
    float* dx = nullptr;
    if (!ck(cudaMalloc(&dx, x.size() * 4), "malloc x")) return 1;
    if (!ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x")) return 1;
    lamina::kernels::quantize_q8_1_rows(dx, MAXC, n_in, xq, s);

    std::vector<float> y1((size_t) MAXC * n_out), yn((size_t) MAXC * n_out);
    int bad = 0;
    try {
        for (int c = 0; c < MAXC; ++c)
            lamina::kernels::iq_mmvq(type, dw, (const uint8_t*) xq + (size_t) c * (n_in / 32) * 36,
                                     dy + (size_t) c * n_out, n_in, n_out, 1, s);
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(y1.data(), dy, y1.size() * 4, cudaMemcpyDeviceToHost), "copy y1");

        for (int nc : WIDTHS) {
            lamina::kernels::iq_mmvq(type, dw, xq, dy, n_in, n_out, nc, s);
            ck(cudaStreamSynchronize(s), "sync");
            ck(cudaMemcpy(yn.data(), dy, yn.size() * 4, cudaMemcpyDeviceToHost), "copy yn");
            if (std::memcmp(yn.data(), y1.data(), (size_t) nc * n_out * 4) != 0) {
                // locate the first difference for the report
                int fc = -1, fr = -1;
                for (int c = 0; c < nc && fc < 0; ++c)
                    for (int r = 0; r < n_out; ++r)
                        if (yn[(size_t) c * n_out + r] != y1[(size_t) c * n_out + r]) {
                            fc = c;
                            fr = r;
                            break;
                        }
                std::printf("%d x %d ncols %d: not bitwise equal (col %d row %d: %.9g vs %.9g)\n", n_in, n_out, nc,
                            fc, fr, yn[(size_t) fc * n_out + fr], y1[(size_t) fc * n_out + fr]);
                ++bad;
            }
        }
    } catch (const std::exception& e) {
        std::printf("%d x %d: %s\n", n_in, n_out, e.what());
        cudaFree(dw);
        cudaFree(xq);
        cudaFree(dy);
        cudaFree(dref);
        cudaFree(dx);
        return 1;
    }

    // Independent reference: dequantize the rows to fp32 and dot them with the
    // unquantized activations, in double on the host.
    lamina::kernels::iq_dequant_f32(type, dw, (int64_t) n_out * n_in, dref, s);
    ck(cudaStreamSynchronize(s), "sync deq");
    std::vector<float> ref((size_t) n_out * n_in);
    ck(cudaMemcpy(ref.data(), dref, ref.size() * 4, cudaMemcpyDeviceToHost), "copy ref");

    double num = 0, den = 0;
    for (int c = 0; c < MAXC; ++c)
        for (int r = 0; r < n_out; ++r) {
            double acc = 0;
            for (int k = 0; k < n_in; ++k) acc += (double) ref[(size_t) r * n_in + k] * x[(size_t) c * n_in + k];
            num += std::fabs((double) y1[(size_t) c * n_out + r] - acc);
            den += std::fabs(acc);
        }
    const double rel = num / (den + 1e-30);

    std::printf("MXFP4 %5d x %5d  ncols 1..%d vs singles: %s  float rel %.2e\n", n_in, n_out, MAXC,
                bad ? "FAIL" : "bitwise ok", rel);
    cudaFree(dw);
    cudaFree(xq);
    cudaFree(dy);
    cudaFree(dref);
    cudaFree(dx);
    return (bad || !(rel < 2e-2)) ? 1 : 0;
}
}  // namespace

int main() {
    cudaStream_t s;
    if (!ck(cudaStreamCreate(&s), "stream")) return 1;
    int failures = 0;
    failures += run_case(768, 4096, s);    // up projection
    failures += run_case(4096, 768, s);    // down projection
    if (!ck(cudaStreamDestroy(s), "destroy")) return 1;
    std::printf("iq_mxfp4_multi_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
