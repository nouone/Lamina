// tests/core/cuda_owners_test.cpp - cuda_owners.hpp: an allocation over a held one gives that one back first (the VRAM
// free falls by one allocation, not two, and is back after the owner's end); a move hands the object over and leaves
// the source empty; a stream, an event, mapped memory and a graph made again over held ones; with two GPUs, an owner
// of the second GPU's memory ended while the first is current gives it back there, the current device kept and no
// error left; last, once a fault is reported, an owner's end makes no call.  A GPU, well under a second; no device:
// skipped (77).
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_owners.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

namespace {

constexpr size_t kMiB = 1ull << 20;
constexpr size_t kBig = 256 * kMiB;   // well above the VRAM other programs move meanwhile
constexpr double kSlackMiB = 64;      // what they may move

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

double free_mib() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return (double) f / (double) kMiB;
}

bool near(double a, double b) { return a - b < kSlackMiB && b - a < kSlackMiB; }

int g_released = 0;
cudaError_t counted_release(void*) {
    ++g_released;
    return cudaSuccess;
}

}   // namespace

int main() {
    using namespace lamina::core;
    std::printf("cuda_owners_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaSetDevice(0);
    cudaFree(nullptr);   // the context, before the first reading
    const double start = free_mib(), big = (double) kBig / (double) kMiB;
    {
        DeviceBuffer b;
        const bool a1 = b.alloc(kBig);
        const double after1 = start - free_mib();
        const bool a2 = b.alloc(kBig);
        const double after2 = start - free_mib();
        check(a1 && a2 && b.get() != nullptr && near(after1, big) && near(after2, big),
              "an allocation over a held one: the free VRAM fell " + std::to_string((int) after1) + " then " +
                  std::to_string((int) after2) + " MiB");
        void* p = b.get();
        DeviceBuffer moved(std::move(b));
        check(moved.get() == p && b.get() == nullptr, "a move hands the allocation over, the source empty");
        DeviceBuffer assigned;
        check(assigned.alloc(kMiB), "a small one");
        assigned = std::move(moved);
        check(assigned.get() == p && moved.get() == nullptr && near(start - free_mib(), big),
              "a move assignment frees the target's own first");
        assigned.reset();
        check(assigned.get() == nullptr && near(start - free_mib(), 0), "reset gives it back at once");
        check(assigned.alloc(kBig), "another");
    }
    check(near(start - free_mib(), 0), "the owner's end gives it back");
    {
        Stream s;
        Event e;
        const bool made = s.create(cudaStreamNonBlocking) && e.create(cudaEventDisableTiming);
        const cudaStream_t s1 = s;
        const bool again = s.create(cudaStreamNonBlocking) && e.create(cudaEventDisableTiming);
        check(made && again && s.get() != nullptr && cudaEventRecord(e, s) == cudaSuccess &&
                  cudaStreamSynchronize(s) == cudaSuccess && s1 != nullptr,
              "a stream and an event made again over held ones work");
        Mapped<uint32_t> m;
        const bool m1 = m.alloc(4096);
        const bool m2 = m.alloc(4096);
        m.h[0] = 7;
        Mapped<uint32_t> m3(std::move(m));
        check(m1 && m2 && m3.h != nullptr && m3.d != nullptr && m3.h[0] == 7 && m.h == nullptr && m.d == nullptr,
              "mapped memory made again, then moved");
        GraphExec x;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        const bool built = cudaGraphCreate(&g, 0) == cudaSuccess && cudaGraphInstantiate(&ex, g, 0) == cudaSuccess;
        if (g != nullptr) cudaGraphDestroy(g);
        x.reset(ex);
        GraphExec y(std::move(x));
        check(built && y == ex && x == nullptr && cudaGraphLaunch(y, s) == cudaSuccess &&
                  cudaStreamSynchronize(s) == cudaSuccess,
              "a graph held, moved, launched");
    }
    check(cudaGetLastError() == cudaSuccess, "no error left");
    if (devices >= 2) {
        cudaSetDevice(1);
        cudaFree(nullptr);
        const double start1 = free_mib();
        {
            DeviceBuffer b;
            const bool a = b.alloc(kBig);
            cudaSetDevice(0);
            check(a, "an allocation on the second GPU, the first current again");
        }
        int cur = -1;
        cudaGetDevice(&cur);
        cudaSetDevice(1);
        const double left = start1 - free_mib();
        cudaSetDevice(0);
        check(cur == 0 && near(left, 0) && cudaGetLastError() == cudaSuccess,
              "its owner's end gives it back on the second GPU (" + std::to_string((int) left) +
                  " MiB left there), the first current, no error");
    } else {
        std::printf("  (one GPU: the second GPU's case skipped)\n");
    }
    {                                                // a refusal leaves no error for the next launch's check
        constexpr size_t kNone = (size_t) 1 << 50;   // more than any card or host holds
        DeviceBuffer b;
        HostAlloc h;
        Mapped<uint8_t> m;
        const bool d_refused = !b.alloc(kNone) && cudaGetLastError() == cudaSuccess;
        const bool h_refused = !h.alloc(kNone, cudaHostAllocDefault) && cudaGetLastError() == cudaSuccess;
        const bool m_refused = !m.alloc(kNone) && cudaGetLastError() == cudaSuccess;
        check(d_refused && h_refused && m_refused && b.get() == nullptr && h.get() == nullptr && m.h == nullptr,
              "a refused allocation (device, host, mapped) leaves no error behind, nothing held");
    }
    {   // (last: the process counts as faulted from here on)
        using Counted = CudaOwned<void*, counted_release>;
        Counted{}.reset(&g_released);   // any handle but the empty one
        const int before = g_released;
        report_cuda_fault("cuda_owners_test: a fault reported");
        Counted{}.reset(&g_released);
        check(before == 1 && g_released == 1, "after a fault an owner's end makes no call (a lost context)");
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
