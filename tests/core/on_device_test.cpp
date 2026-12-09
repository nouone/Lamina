// tests/core/on_device_test.cpp - OnDevice (cuda_host.hpp) on a thread that never chose a GPU, which has no context
// current though cudaGetDevice answers GPU 0 for it: a scope that names no GPU, and the fault probe a run's failure
// makes (failed_call_code), leave GPU 0 without a context, where a restore of that answer made one (CUDA 12's
// cudaSetDevice makes the context it names); with two GPUs, a scope on the second leaves the thread there, the first
// still without one; scopes nest on a thread that chose one; and a GPU CUDA refuses is told (ok, device_refused), the
// thread staying where it was.  A GPU, well under a second; no device: skipped (77).
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <thread>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// whether `dev`'s primary context is made (the driver's own count, which no runtime call changes)
bool made(int dev) {
    static const decltype(&cuDevicePrimaryCtxGetState) state = [] {
        decltype(&cuDevicePrimaryCtxGetState) f = nullptr;
        return lamina::core::driver_entry("cuDevicePrimaryCtxGetState", f) ? f : nullptr;
    }();
    unsigned flags = 0;
    int active = 0;
    return state != nullptr && state((CUdevice) dev, &flags, &active) == CUDA_SUCCESS && active != 0;
}

int current() {
    int d = -1;
    (void) cudaGetDevice(&d);
    return d;
}

/// `f` on a thread of its own: one that has chosen no GPU
template <class F> void fresh(F&& f) { std::thread(std::forward<F>(f)).join(); }

}   // namespace

int main() {
    using lamina::core::OnDevice;
    std::printf("on_device_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    if (made(0)) {   // (nothing of this process has touched a GPU yet)
        std::printf("GPU 0 has a context before the test: skipped\n");
        return 77;
    }
    fresh([] {
        { const OnDevice keep(-1); }
        check(!made(0), "a scope naming no GPU on a thread that chose none: GPU 0 without a context");
    });
    fresh([] {
        const int rc = lamina::core::failed_call_code();
        check(rc == 1 && !made(0),
              "the fault probe on such a thread: no fault (" + std::to_string(rc) + "), GPU 0 without a context");
    });
    if (devices > 1) {
        fresh([] {
            {
                const OnDevice on(1);
                (void) cudaFree(nullptr);   // (the scope's work)
            }
            check(made(1) && !made(0) && current() == 1,
                  "a scope on GPU 1 on such a thread: the thread kept there (GPU " + std::to_string(current()) +
                      "), GPU 0 without a context");
        });
        fresh([] {
            (void) cudaSetDevice(1);
            int inner = -1, outer = -1;
            {
                const OnDevice a(0);
                {
                    const OnDevice b(1);
                    inner = current();
                }
                outer = current();
            }
            check(inner == 1 && outer == 0 && current() == 1,
                  "scopes nest on a thread on GPU 1: " + std::to_string(inner) + " inside, " + std::to_string(outer) +
                      " between, " + std::to_string(current()) + " after");
        });
    }
    fresh([devices] {   // (last: GPU 0 has a context from here on)
        (void) cudaSetDevice(0);
        const int bad = devices + 3;
        bool ok = true;
        int inside = -1;
        std::string words;
        {
            const OnDevice none(bad);
            ok = none.ok;
            inside = current();
            words = lamina::core::device_refused(bad);
        }
        check(!ok && inside == 0 && current() == 0 && cudaGetLastError() == cudaSuccess &&
                  words.rfind("GPU " + std::to_string(bad) + " could not be made current: ", 0) == 0,
              "a GPU CUDA refuses: the scope says so (" + words + "), GPU 0 current throughout, no error left");
    });
    std::printf(g_fail ? "on_device_test: %d failed\n" : "on_device_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
