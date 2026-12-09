// include/lamina/core/cuda_host.hpp - host-side helpers the engine's parts share: a CUDA call that may fail, an error's
// text without the driver, a driver API function without the driver library, whether a thread has a context current,
// a GPU current for one scope, a bump allocator over one buffer, milliseconds on the steady clock.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace lamina::core {

/// A CUDA call that may fail without ending the run (a checkpoint's copy): false then, the error cleared
inline bool soft(cudaError_t e) {
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    return false;
}

/// cudaGetErrorString's text for `e`, never null.  The Windows static runtime takes its texts from the NVIDIA driver
/// and returns null for every error where it could load none: a message made before any GPU has answered uses this.
inline const char* cuda_error_text(cudaError_t e) {
    const char* s = cudaGetErrorString(e);
    return s != nullptr ? s : "the NVIDIA driver could not be loaded";
}

/// The driver ABI the driver's functions are asked for (CUDA 12.0's): the runtime finds them in the driver it runs on
inline constexpr int kDriverEntryVersion = 12000;

/// The driver API function `name` into `f` (a pointer of its type) through the runtime's entry points, no driver
/// library linked; false, the error cleared, where the driver has none.
template <class F> bool driver_entry(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, kDriverEntryVersion, cudaEnableDefault, &q);
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

/// Whether the calling thread has a CUDA context current (the driver's cuCtxGetCurrent; a driver without it: taken as
/// one).  A thread that never chose a GPU has none, though cudaGetDevice answers GPU 0 for it.
inline bool context_current() {
    static const decltype(&cuCtxGetCurrent) get = [] {
        decltype(&cuCtxGetCurrent) f = nullptr;
        return driver_entry("cuCtxGetCurrent", f) ? f : nullptr;
    }();
    CUcontext c = nullptr;
    return get == nullptr || (get(&c) == CUDA_SUCCESS && c != nullptr);
}

/// `dev` current for one scope (-1: the current one stays) and the one current before it again afterwards, so scopes
/// nest; with `on` false nothing at all.  A thread with no context current keeps what the scope chose: going back to
/// the GPU 0 cudaGetDevice answered would make that card's context (CUDA 12's cudaSetDevice makes the one it names), on
/// a card the run may not use.
/// `ok` false where CUDA refused `dev` (its error left set): the scope's calls run on the GPU current before, and a
/// part that makes its objects on `dev` refuses (device_refused).
struct OnDevice {
    int prev = -1;
    bool ok = true;
    explicit OnDevice(int dev, bool on = true) {
        if (!on) return;
        if (int cur = -1; context_current() && cudaGetDevice(&cur) == cudaSuccess) prev = cur;
        if (dev >= 0 && dev != prev) ok = cudaSetDevice(dev) == cudaSuccess;
    }
    ~OnDevice() {
        if (prev >= 0) cudaSetDevice(prev);
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

/// A refused OnDevice's words: "GPU <dev> could not be made current: <CUDA's error>", the error taken
inline std::string device_refused(int dev) {
    return "GPU " + std::to_string(dev) + " could not be made current: " + cuda_error_text(cudaGetLastError());
}

/// 256-byte-aligned pieces carved off one buffer; without one (base null) it only adds up their size.  `cap`: the
/// buffer's bytes (0: not checked), a piece past it clearing `ok`; `pad`: bytes left after each piece.
struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    uint64_t cap = 0;
    uint64_t pad = 0;
    bool ok = true;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + pad + 255) & ~255ull;
        if (base != nullptr && cap != 0 && used > cap) ok = false;
        return p;
    }
};

inline double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}   // namespace lamina::core
