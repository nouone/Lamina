// src/core/weight_arena.cpp - see include/lamina/core/weight_arena.hpp.
#include "lamina/core/weight_arena.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/run_owned.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace lamina::core {
namespace {
/// A weight's start (cudaMalloc's alignment) and its least size (dalloc's): the kernels' vector loads
constexpr uint64_t kWeightAlign = 256;
constexpr double kMiB = 1024.0 * 1024.0;
}   // namespace

WeightArena::~WeightArena() {
    if (cuda_faulted()) return;   // (a lost context gets no call)
    for (const auto& [dev, r] : ranges_) {
        const OnDevice at(dev);
        (void) cudaDeviceSynchronize();   // no kernel reads a weight once its chunks go
    }
}

uint8_t* WeightArena::take(uint64_t bytes) {
    int dev = 0;
    LAMINA_CK(cudaGetDevice(&dev));
    std::unique_ptr<Range>& r = ranges_[dev];
    if (r == nullptr) {   // the device's whole memory in addresses: no weight load outgrows it
        r = std::make_unique<Range>();
        size_t free_b = 0, total_b = 0;
        if (vmm_available() && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) r->on = r->r.reserve(total_b);
        (void) cudaGetLastError();
    }
    if (!r->on) return dalloc<uint8_t>(bytes);
    const uint64_t g = vmm_granularity();
    const uint64_t at = (r->used + kWeightAlign - 1) / kWeightAlign * kWeightAlign;
    const uint64_t end = at + std::max(bytes, kWeightAlign);
    const int64_t need = (int64_t) ((end + g - 1) / g);
    if (need > r->r.chunks() || !r->r.map_range(r->mapped, need, [] { return (VmmChunk) 0; })) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "lamina: GPU %d has no room for the model's weights (%.1f MiB more, %.0f MiB taken)\n",
                     dev, (double) bytes / kMiB, (double) r->used / kMiB);
        throw Fatal{1};
    }
    r->mapped = std::max(r->mapped, need);
    r->used = end;
    return r->r.base() + at;
}

uint8_t* WeightArena::copy(const void* src, uint64_t n, uint64_t tail) {
    uint8_t* d = take(n + tail);
    if (n > 0) LAMINA_CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
    if (tail > 0) LAMINA_CK(cudaMemset(d + n, 0, tail));
    return d;
}

}   // namespace lamina::core
