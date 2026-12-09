// tests/kernels/mapped_copy_test.cu - copy_from_mapped (mapped_copy.hpp) at every count, whole float4s and a tail of
// one to three floats: from mapped host memory to the device, and back into mapped host memory as the split head copies
// its logits (rows past the main GPU's share of a vocabulary of any size, a window of any length); the floats past the
// count left as they were.  A GPU, well under a second; no device: skipped (77).
#include "lamina/kernels/mapped_copy.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr int64_t kMost = 4096 + 7;   // the largest count: several blocks' float4s and a tail
constexpr int64_t kPast = 4;          // floats after the count that must stay as they were
constexpr float kUntouched = -1.0f;

int g_fail = 0;

void check(bool ok, int64_t n) {
    std::printf("  %s %lld floats\n", ok ? "ok  " : "FAIL", (long long) n);
    if (!ok) ++g_fail;
}

}   // namespace

int main() {
    std::printf("mapped_copy_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const size_t bytes = (size_t) (kMost + kPast) * sizeof(float);
    float *in_h = nullptr, *in_m = nullptr, *out_h = nullptr, *out_m = nullptr, *dev = nullptr;
    cudaStream_t s = nullptr;
    if (cudaHostAlloc((void**) &in_h, bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &in_m, in_h, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &out_h, bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &out_m, out_h, 0) != cudaSuccess ||
        cudaMalloc((void**) &dev, bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL: the buffers: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    const int64_t counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 1021, 1024, kMost};
    for (const int64_t n : counts) {
        for (int64_t i = 0; i < kMost + kPast; ++i) {
            in_h[i] = (float) (i + 1);
            out_h[i] = kUntouched;
        }
        const bool ran = cudaMemsetAsync(dev, 0, bytes, s) == cudaSuccess;
        lamina::kernels::copy_from_mapped(dev, in_m, n, s);    // mapped host -> device
        lamina::kernels::copy_from_mapped(out_m, dev, n, s);   // device -> mapped host
        bool ok = ran && cudaStreamSynchronize(s) == cudaSuccess;
        for (int64_t i = 0; ok && i < n; ++i) ok = out_h[i] == in_h[i];
        for (int64_t i = n; ok && i < n + kPast; ++i) ok = out_h[i] == kUntouched;
        check(ok, n);
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
