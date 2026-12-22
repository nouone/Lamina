// tests/core/warm_up_test.cpp - WarmUp (warm_up.hpp) on the first GPU: the first request is warmed (a device sync
// then waits for the kernel's ms), a sync under a Pause does not wait (the kernel stopped), the kernel runs again for
// the rest after the Pause, a request right after another is not warmed, one after a pause of kPauseMs is; off (0 ms)
// it launches nothing.  A GPU, about two seconds; no device: skipped (77).
#include "lamina/core/warm_up.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kMs = 400;            // the warm-up tested
constexpr double kWaited = 250.0;   // a sync that waited for the kernel takes this long or more ...
constexpr double kQuick = 100.0;    // ... one that did not, this long or less (a loaded machine's margin)

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// a device sync's ms
double sync_ms() {
    const auto t0 = Clock::now();
    (void) cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}   // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    (void) cudaSetDevice(0);
    (void) cudaFree(nullptr);   // (the context made before the timings)

    lamina::core::WarmUp off;
    off.init({0}, 0);
    off.begin();
    check(!off.on() && sync_ms() < kQuick, "0 ms: off, nothing launched");
    {
        const lamina::core::WarmUp::Pause p(&off);   // (a Pause of none, or of an off warm-up: nothing)
        const lamina::core::WarmUp::Pause q(nullptr);
    }

    lamina::core::WarmUp w;
    w.init({0}, kMs);
    check(w.on() && sync_ms() < kQuick, "init: on, its setup launch done at once");
    w.begin();
    double ms = 0;
    {
        const lamina::core::WarmUp::Pause p(&w);
        ms = sync_ms();
    }
    check(ms < kQuick, "the first request warmed: a sync under a Pause did not wait (" + std::to_string(ms) + " ms)");
    ms = sync_ms();
    check(ms >= kWaited, "after the Pause the kernel ran for the rest (" + std::to_string(ms) + " ms)");
    w.end();

    w.begin();
    ms = sync_ms();
    check(ms < kQuick, "a request right after the last: not warmed (" + std::to_string(ms) + " ms)");
    w.end();

    std::this_thread::sleep_for(std::chrono::milliseconds((int) lamina::core::WarmUp::kPauseMs + 100));
    w.begin();
    ms = sync_ms();
    check(ms >= kWaited, "a request after a pause: warmed (" + std::to_string(ms) + " ms)");
    w.end();

    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
