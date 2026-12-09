// tests/kernels/parity.hpp - what the kernel parity programs share: a CUDA call's check, device buffers, the relative
// L1 difference of two results (of the same type or not: a float64 reference against a kernel's float32).
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

/// exits with the CUDA error's text when `e` is one
inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// n elements of device memory
template <typename T> T* dev(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return p;
}

/// n elements of device memory, freed with it; put() uploads a host vector of n, get() downloads them
template <typename T> struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : p(dev<T>(count)), n(count) {}
    explicit DevBuf(const std::vector<T>& h) : DevBuf(h.size()) { put(h); }
    ~DevBuf() { cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void put(const std::vector<T>& h) {
        if (h.size() != n) {
            std::fprintf(stderr, "DevBuf: %zu elements put into %zu\n", h.size(), n);
            std::exit(1);
        }
        check(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "DevBuf put");
    }
    std::vector<T> get() const {
        std::vector<T> h(n);
        check(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "DevBuf get");
        return h;
    }
};

/// sum |a - b| / sum |a|, in double
template <typename A, typename B> double rel_l1(const std::vector<A>& a, const std::vector<B>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}
