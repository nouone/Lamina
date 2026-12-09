// tests/core/vmm_test.cpp - VmmRange (vmm.hpp) on its own card: a range reserved on one GPU and mapped with another one
// current holds chunks of its own card, opened to that card (cuMemGetAccess), where a memset lands; released, it maps
// nothing.  Two GPUs with virtual memory management, well under a second; fewer: skipped (77).
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/vmm.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// Whether card `dev` may read and write `p` (cuMemGetAccess)
bool opened_to(const void* p, int dev) {
    static const decltype(&cuMemGetAccess) get = [] {
        decltype(&cuMemGetAccess) f = nullptr;
        return lamina::core::driver_entry("cuMemGetAccess", f) ? f : nullptr;
    }();
    CUmemLocation at{};
    at.type = CU_MEM_LOCATION_TYPE_DEVICE;
    at.id = dev;
    unsigned long long flags = 0;
    return get != nullptr && get(&flags, &at, (CUdeviceptr) p) == CUDA_SUCCESS &&
           flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
}

}   // namespace

int main() {
    using lamina::core::OnDevice;
    using lamina::core::VmmRange;
    std::printf("vmm_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2 || cudaSetDevice(0) != cudaSuccess ||
        !lamina::core::vmm_available()) {
        std::printf("fewer than two GPUs, or no virtual memory management: skipped\n");
        return 77;
    }
    constexpr int kOwner = 1, kOther = 0;
    constexpr int64_t kChunks = 4;
    constexpr int kByte = 0x5A;
    const uint64_t g = lamina::core::vmm_granularity();
    VmmRange r;
    bool reserved = false;
    {
        const OnDevice on(kOwner);
        reserved = on.ok && lamina::core::vmm_available() && r.reserve(kChunks * g);
    }
    if (!reserved) {
        std::printf("GPU %d reserves no range: skipped\n", kOwner);
        return 77;
    }
    const bool mapped = r.map_range(0, kChunks, [] { return (lamina::core::VmmChunk) 0; });   // (GPU 0 current)
    cudaPointerAttributes pa{};
    const bool own = mapped && cudaPointerGetAttributes(&pa, r.base()) == cudaSuccess && pa.device == kOwner;
    (void) cudaGetLastError();
    check(own, "a range of GPU 1 mapped with GPU 0 current holds GPU 1's chunks (they are GPU " +
                   std::to_string(pa.device) + "'s)");
    check(mapped && opened_to(r.base(), kOwner) && !opened_to(r.base(), kOther),
          "its chunks opened to GPU 1, not to the card current at the map");
    std::vector<unsigned char> back(16, 0);
    bool landed = false;
    if (own && opened_to(r.base(), kOwner)) {
        const OnDevice on(kOwner);
        landed = cudaMemset(r.base(), kByte, (size_t) (kChunks * g)) == cudaSuccess &&
                 cudaMemcpy(back.data(), r.base() + (kChunks * g - back.size()), back.size(), cudaMemcpyDeviceToHost) ==
                     cudaSuccess &&
                 back.front() == kByte && back.back() == kByte;
    }
    check(landed, "a memset on GPU 1 lands in the range");
    r.release();
    check(r.base() == nullptr && r.mapped_count() == 0, "released: no addresses, nothing mapped");
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
