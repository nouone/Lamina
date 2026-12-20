// src/platform/vram_budget.cpp - see include/lamina/platform/vram_budget.hpp.
#include "lamina/platform/vram_budget.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>

#include <chrono>
#include <cstring>
#include <thread>

#include <cuda_runtime.h>
#endif

namespace lamina::platform {

#if defined(_WIN32)

VramBudget::~VramBudget() {
    if (stream_ != nullptr) (void) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    if (word_ != nullptr) (void) cudaFree(word_);
    if (adapter_ != nullptr) static_cast<IDXGIAdapter3*>(adapter_)->Release();
}

bool VramBudget::open(int device) {
    if (adapter_ != nullptr) return true;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess || p.luidDeviceNodeMask == 0) {   // (a TCC card: no LUID)
        (void) cudaGetLastError();
        return false;
    }
    LUID luid;
    static_assert(sizeof luid == sizeof p.luid);
    std::memcpy(&luid, p.luid, sizeof luid);
    IDXGIFactory4* f = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&f)))) return false;
    IDXGIAdapter3* a = nullptr;
    const HRESULT hr = f->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a));
    f->Release();
    if (FAILED(hr)) return false;
    adapter_ = a;
    VramReading r;
    cudaStream_t s = nullptr;
    if (!read(r) || r.budget == 0 || cudaMalloc(&word_, sizeof(uint32_t)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {   // (none: no report)
        (void) cudaGetLastError();
        if (word_ != nullptr) (void) cudaFree(word_);
        word_ = nullptr;
        a->Release();
        adapter_ = nullptr;
        return false;
    }
    stream_ = s;
    return true;
}

bool VramBudget::read(VramReading& r) const {
    if (adapter_ == nullptr) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(static_cast<IDXGIAdapter3*>(adapter_)->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
        return false;
    r.budget = info.Budget;
    r.usage = info.CurrentUsage;
    return true;
}

bool VramBudget::read_settled(VramReading& r) const {
    if (adapter_ == nullptr) return false;
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    if (cudaMemsetAsync(word_, 0, sizeof(uint32_t), s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        (void) cudaGetLastError();
        return read(r);
    }
    const bool slow = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() >= kVramSlowWriteMs;
    bool ok = read(r);
    for (int waited = 0; ok && slow && r.usage <= r.budget && waited < kVramSettleMs; waited += kVramSettleStepMs) {
        std::this_thread::sleep_for(std::chrono::milliseconds(kVramSettleStepMs));
        ok = read(r);
    }
    return ok;
}

#else

VramBudget::~VramBudget() = default;

bool VramBudget::open(int) { return false; }

bool VramBudget::read(VramReading&) const { return false; }

bool VramBudget::read_settled(VramReading&) const { return false; }

#endif

}   // namespace lamina::platform
