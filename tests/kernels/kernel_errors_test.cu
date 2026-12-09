// tests/kernels/kernel_errors_test.cu - the kernels' errors reach their callers and never end the process (lamina's
// server runs the engine on a thread of its own: an engine's error ends that engine): an argument a wrapper refuses as
// std::invalid_argument, before anything is launched; an error a launch's check finds (here a failed runtime call's,
// left pending) as std::runtime_error, which takes it off the thread; and the device works on after both.  A GPU,
// well under a second; no device: skipped (77).
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dequant_f16.hpp"
#include "lamina/kernels/fused_gdn.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/nvfp4_gemm.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/s2_expert_grouped.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

namespace K = lamina::kernels;

constexpr int64_t kFloats = 1024;   // the device buffer's floats: room for every valid call below
constexpr int kBadType = 999;       // no ggml type
int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail) {
    std::printf("  %s %s: %s\n", ok ? "ok  " : "FAIL", what, detail.c_str());
    if (!ok) ++g_fail;
}

/// Whether `call` throws an E (its message in `what`); "returned" or another exception's message otherwise
template <class E> bool throws(const std::function<void()>& call, std::string& what) {
    try {
        call();
    } catch (const E& e) {
        what = e.what();
        return true;
    } catch (const std::exception& e) {
        what = std::string("another exception: ") + e.what();
        return false;
    }
    what = "returned";
    return false;
}

struct Case {
    const char* name;
    std::function<void()> call;
};

}   // namespace

int main() {
    std::printf("kernel_errors_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    float* buf = nullptr;       // floats, zeroed: every valid call's input and output
    int32_t* ids = nullptr;     // zeroed ids: row 0
    uint8_t* bytes = nullptr;   // zeroed blocks
    cudaStream_t s = nullptr;
    if (cudaMalloc((void**) &buf, kFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &ids, kFloats * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &bytes, kFloats * sizeof(float)) != cudaSuccess || cudaStreamCreate(&s) != cudaSuccess ||
        cudaMemset(buf, 0, kFloats * sizeof(float)) != cudaSuccess ||
        cudaMemset(ids, 0, kFloats * sizeof(int32_t)) != cudaSuccess ||
        cudaMemset(bytes, 0, kFloats * sizeof(float)) != cudaSuccess) {
        std::printf("FAIL: the buffers\n");
        return 1;
    }

    std::printf("refused arguments: std::invalid_argument, nothing launched\n");
    K::SamplerParams penalized;
    penalized.penalty_last_n = 64;   // with no history
    const Case refused[] = {
        {"copy_from_mapped, unaligned", [&] { K::copy_from_mapped(buf + 1, buf, 4, s); }},
        {"copy_from_mapped_multi, 9 copies", [&] { K::copy_from_mapped_multi(nullptr, 9, s); }},
        {"doorbell_publish, k 1025", [&] { K::doorbell_publish(buf, ids, buf, 1, 1025, buf, ids, buf, nullptr, s); }},
        {"fetch_blobs, 15-byte blobs", [&] { K::fetch_blobs(nullptr, ids, bytes, 15, 1, s); }},
        {"gather_rows, 3-byte rows", [&] { K::gather_rows(bytes, 3, ids, 1, bytes, s); }},
        {"quantize_q8_K, 100 values", [&] { K::quantize_q8_K(buf, bytes, 100, s); }},
        {"quantize_q8_0_scaled, 31 values", [&] { K::quantize_q8_0_scaled(buf, bytes, buf, 31, s); }},
        {"sample_tokens, a penalty without history",
         [&] { K::sample_tokens(buf, 1, 16, nullptr, 0, penalized, ids, s); }},
        {"iq_mmvq, no such type", [&] { K::iq_mmvq(kBadType, bytes, bytes, buf, 256, 4, 1, s); }},
        {"iq_dequant_f16, 100 values",
         [&] { K::iq_dequant_f16(lamina::GgmlType::IQ4_NL, bytes, 100, (uint16_t*) bytes, s); }},
        {"dequant_f16, no such type", [&] { K::dequant_f16(kBadType, bytes, 0, 1, 256, (uint16_t*) bytes, s); }},
        {"fused_gdn_seq, null pointers",
         [&] {
             K::fused_gdn_seq(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr,
                              1, 1, 1, false, false, s);
         }},
        {"fused_gr_read_multi, no tokens", [&] { K::fused_gr_read_multi(nullptr, 0, buf, s); }},
        {"moe_group_resident, no entries",
         [&] { K::moe_group_resident(ids, 0, 1, bytes, 16, nullptr, ids, ids, ids, ids, s); }},
        {"nvfp4_gemm_halves, 15 columns", [&] { K::nvfp4_gemm_halves(buf, ids, bytes, 1, 15, s); }},
        {"prefill route, 7 experts", [&] { lamina::prefill::route(buf, ids, buf, 1, s, 7, 3); }},
    };
    for (const Case& c : refused) {
        std::string what;
        const bool ok = throws<std::invalid_argument>(c.call, what);
        check(ok && cudaPeekAtLastError() == cudaSuccess, c.name, what);
    }

    std::printf(
        "a launch's check: the error a failed runtime call left, as std::runtime_error, taken off the thread\n");
    const Case launched[] = {
        {"copy_from_mapped", [&] { K::copy_from_mapped(buf, buf + 4, 8, s); }},
        {"quantize_q8_K", [&] { K::quantize_q8_K(buf, bytes, 256, s); }},
        {"gather_rows", [&] { K::gather_rows(bytes, 16, ids, 1, bytes + 16, s); }},
        {"iq_dequant_f16",
         [&] { K::iq_dequant_f16(lamina::GgmlType::IQ4_NL, bytes, 256, (uint16_t*) (bytes + 512), s); }},
    };
    for (const Case& c : launched) {
        (void) cudaSetDevice(-1);   // cudaErrorInvalidDevice, pending on the thread
        std::string what;
        const bool ok = throws<std::runtime_error>(c.call, what);
        check(ok && cudaGetLastError() == cudaSuccess, c.name, what);
    }

    std::printf("the device after them\n");
    K::copy_from_mapped(buf, buf + 4, 8, s);
    const cudaError_t e = cudaStreamSynchronize(s);
    check(e == cudaSuccess && cudaGetLastError() == cudaSuccess, "a copy and a sync", cudaGetErrorString(e));
    cudaStreamDestroy(s);
    cudaFree(bytes);
    cudaFree(ids);
    cudaFree(buf);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
