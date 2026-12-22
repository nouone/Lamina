// src/core/device_memory.cpp - see include/lamina/core/device_memory.hpp.
#include "lamina/core/device_memory.hpp"

#include "lamina/platform/memory.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace lamina::core {

// NVIDIA's DGX Spark Porting Guide (section 5.5, "Memory reporting on UMA systems") recommends the same: not to rely on
// cudaMemGetInfo alone but to count the memory the OS can reclaim.  Swap is not counted here (unlike NVIDIA's reference
// snippet): buffers that push the system into swap would be far slower than smaller ones.
cudaError_t device_mem_info(size_t* free_b, size_t* total_b) {
    const cudaError_t e = cudaMemGetInfo(free_b, total_b);
    if (e != cudaSuccess) return e;
#if defined(__linux__)
    // per device: a box can mix an integrated GPU (an APU) with a discrete one, and the answer is the CURRENT device's
    static std::atomic<int> uma_cache[64];   // 0 unknown, 1 integrated (unified memory), 2 discrete
    bool unified_memory = false;
    {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            int c = uma_cache[dev].load(std::memory_order_acquire);
            if (c == 0) {
                c = cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) == cudaSuccess && v ? 1 : 2;
                uma_cache[dev].store(c, std::memory_order_release);
            }
            unified_memory = c == 1;
        }
    }
    uint64_t avail = 0;
    if (unified_memory && lamina::platform::available_ram(avail)) {
        // LAMINA_UMA_HEADROOM_GIB: a whole number of GiB, 0..1024; anything else keeps the default 6 (said once)
        static const long gib = [] {
            const char* h = std::getenv("LAMINA_UMA_HEADROOM_GIB");
            if (h == nullptr) return 6L;
            char* end = nullptr;
            const long v = std::strtol(h, &end, 10);
            if (end != h && *end == '\0' && v >= 0 && v <= 1024) return v;
            std::fprintf(stderr, "lamina: LAMINA_UMA_HEADROOM_GIB=%s is not a whole number of GiB (0-1024): using 6\n",
                         h);
            return 6L;
        }();
        *free_b = uma_free(*free_b, avail, (uint64_t) gib << 30);
    }
#endif
    // a capped card's free memory less what it lacks of its own (under WDDM another process's allocations do not lower
    // a process's free memory)
    const uint64_t cap = vram_cap_bytes();
    if (cap > 0 && *total_b > cap) {
        const size_t lack = *total_b - (size_t) cap;
        *free_b = *free_b > lack ? *free_b - lack : 0;
        *total_b = (size_t) cap;
    }
    return cudaSuccess;
}

}   // namespace lamina::core
