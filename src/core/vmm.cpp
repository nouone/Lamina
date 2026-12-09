#include "lamina/core/vmm.hpp"

#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <utility>

namespace lamina::core {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
    decltype(&cuDeviceGetAttribute) attr = nullptr;
};

/// Whether card `dev` supports virtual memory management
bool supports(const Api& a, int dev) {
    int vmm = 0;
    return a.attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) dev) == CUDA_SUCCESS && vmm;
}

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
        if (cudaGetDevice(&a.dev) != cudaSuccess) return;
        if (!driver_entry("cuDeviceGetAttribute", a.attr) ||
            !driver_entry("cuMemGetAllocationGranularity", granularity) ||
            !driver_entry("cuMemAddressReserve", a.reserve) || !driver_entry("cuMemAddressFree", a.free_va) ||
            !driver_entry("cuMemCreate", a.create) || !driver_entry("cuMemRelease", a.release) ||
            !driver_entry("cuMemMap", a.map) || !driver_entry("cuMemUnmap", a.unmap) ||
            !driver_entry("cuMemSetAccess", a.access))
            return;
        if (!supports(a, a.dev)) return;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = a.dev;
        size_t g = 0;
        if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return;
        a.gran = g;
        a.ok = true;
    });
    return a;
}

// The ranges reserved and not released, and the readers of each card's memory (vmm_peer): (owner, reader).  Never
// destroyed, as the Api: ranges are released from static destructors at exit
struct Registry {
    std::mutex mu;
    std::vector<VmmRange*> ranges;
    std::vector<std::pair<int, int>> readers;
};
Registry& registry() {
    static Registry& r = *new Registry;
    return r;
}
bool peer_vmm() {
    static const bool on = [] {
        const char* v = std::getenv("LAMINA_P2P_VMM");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
CUmemAccessDesc rw(int dev) {
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return d;
}

/// The device a chunk is made on and a range is opened to: the current one (the first one's where it cannot be
/// asked), so a range reserved and mapped with another card current is that card's
int current_device(const Api& a) {
    int d = a.dev;
    if (cudaGetDevice(&d) != cudaSuccess) {
        (void) cudaGetLastError();
        d = a.dev;
    }
    return d;
}

}   // namespace

bool vmm_available() {
    constexpr int kCards = 64;   // the cards whose answer is kept (a later one's is asked each time)
    enum : int { kUnasked, kNo, kYes };
    static std::array<std::atomic<int>, kCards> asked{};
    const Api& a = api();
    if (!a.ok) return false;
    const int dev = current_device(a);
    if (dev < 0 || dev >= kCards) return supports(a, dev);
    int k = asked[(size_t) dev].load(std::memory_order_relaxed);
    if (k == kUnasked) {
        k = supports(a, dev) ? kYes : kNo;
        asked[(size_t) dev].store(k, std::memory_order_relaxed);
    }
    return k == kYes;
}

void vmm_peer(int owner, int reader, bool on) {
    if (!api().ok || owner == reader || owner < 0 || reader < 0 || !peer_vmm()) return;
    Registry& g = registry();
    const std::lock_guard<std::mutex> lk(g.mu);
    const auto it = std::find(g.readers.begin(), g.readers.end(), std::make_pair(owner, reader));
    if (!on) {   // (the chunks mapped keep it: a path asks PeerLinks before it reaches across)
        if (it != g.readers.end()) g.readers.erase(it);
        return;
    }
    if (it != g.readers.end()) return;
    g.readers.emplace_back(owner, reader);
    {
        const OnDevice at(owner);
        for (VmmRange* r : g.ranges)
            if (r->dev_ == owner) r->grant_mapped(reader);
    }
    (void) cudaGetLastError();
}
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new(int device) {
    const Api& a = api();
    if (!a.ok) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device >= 0 ? device : current_device(a);
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok && !cuda_faulted()) api().release((CUmemGenericAllocationHandle) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!vmm_available() || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * a.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    dev_ = current_device(a);
    h_.assign((size_t) n, 0);
    Registry& g = registry();
    const std::lock_guard<std::mutex> lk(g.mu);
    g.ranges.push_back(this);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    {
        Registry& g = registry();
        const std::lock_guard<std::mutex> lk(g.mu);
        g.ranges.erase(std::remove(g.ranges.begin(), g.ranges.end(), this), g.ranges.end());
    }
    const Api& a = api();
    if (!cuda_faulted()) {   // (a lost context gets no call: the process's end frees it all)
        for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
        a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    }
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    std::vector<CUmemAccessDesc> d{rw(dev_)};   // its card's, then its readers' (vmm_peer)
    {
        Registry& g = registry();
        const std::lock_guard<std::mutex> lk(g.mu);
        for (const auto& [owner, reader] : g.readers)
            if (owner == dev_) d.push_back(rw(reader));
    }
    const CUdeviceptr at = (CUdeviceptr) (base_ + (uint64_t) lo * a.gran);
    const size_t n = (size_t) ((uint64_t) (hi - lo) * a.gran);
    // (a reader the driver refuses here leaves the chunks to the card alone: copies to it go through host memory)
    return a.access(at, n, d.data(), d.size()) == CUDA_SUCCESS ||
           (d.size() > 1 && a.access(at, n, d.data(), 1) == CUDA_SUCCESS);
}

void VmmRange::grant_mapped(int reader) {
    const Api& a = api();
    const CUmemAccessDesc d = rw(reader);
    for (int64_t i = 0; i < chunks();) {   // a run of mapped chunks at a time
        if (!mapped(i)) {
            ++i;
            continue;
        }
        int64_t j = i;
        while (j < chunks() && mapped(j)) ++j;
        (void) a.access((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) ((uint64_t) (j - i) * a.gran), &d, 1);
        i = j;
    }
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    return h;
}

}   // namespace lamina::core
