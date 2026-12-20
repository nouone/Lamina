// src/prefill/ggml_cuda_host.cu - the host-side symbols of llama.cpp's ggml-cuda that its
// MMQ and quantize code reference, for the MMQ kernels compiled into lamina_mmq without the rest of ggml-cuda.cu.
#include "common.cuh"
#include "graph.cuh"   // ggml_cuda_stream_context, which the context owns
#include "lamina/core/emulate.hpp"
#include "lamina/kernels/launch.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

[[noreturn]] void ggml_cuda_error(const char* stmt, const char* func, const char* file, int line, const char* msg) {
    std::fprintf(stderr, "ggml-cuda (lamina mmq): %s: %s\n  in %s at %s:%d\n", msg, stmt, func, file, line);
    std::abort();
}

#if defined(GGML_CUDA_USE_PDL)
// ggml-cuda launches some kernels with programmatic dependent launch where this says so: never here, so each launch
// waits for the one before it, as the engine's own kernels and the stream order they share expect
bool ggml_cuda_kernel_can_use_pdl(const void*) { return false; }
#endif

// MMQ's code indexes ggml's per-device tables (ggml_cuda_info().devices, CUDA_SET_SHARED_MEMORY_LIMIT's flags) with
// this ordinal, and they hold GGML_CUDA_MAX_DEVICES: a GPU past them is refused, not read out of bounds
int ggml_cuda_get_device() {
    int id = 0;
    CUDA_CHECK(cudaGetDevice(&id));
    if (id >= ggml_cuda_info().device_count) {
        lamina::kernels::refuse("prompt kernels: llama.cpp's MMQ keeps tables for %d GPUs, and this is GPU %d "
                                "(CUDA_VISIBLE_DEVICES can name fewer)",
                                GGML_CUDA_MAX_DEVICES, id);
    }
    return id;
}

const ggml_cuda_device_info& ggml_cuda_info() {
    static ggml_cuda_device_info info = [] {
        ggml_cuda_device_info in = {};
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
        in.physical_device_count = n;   // every GPU the process sees; device_count: those the tables hold
        n = n > GGML_CUDA_MAX_DEVICES ? GGML_CUDA_MAX_DEVICES : n;
        in.device_count = n;
        for (int id = 0; id < n; ++id) {
            cudaDeviceProp prop;
            CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
            auto& d = in.devices[id];
            // #542: the fields MMQ's choices read come from cudaDeviceGetAttribute, which is ABI-stable: a
            // cudaDeviceProp filled by an older libcudart than the headers (a CUDA 13 build that links a CUDA 12
            // libcudart.so) is shifted - sharedMemPerBlockOptin read 1 there, and every i-quant lost MMQ (#420's
            // fits()).  In a matched build both give the same values.
            auto attr = [id](cudaDeviceAttr a) {
                int v = 0;
                CUDA_CHECK(cudaDeviceGetAttribute(&v, a, id));
                return v;
            };
            d.cc = 100 * lamina::cc_major_of(attr(cudaDevAttrComputeCapabilityMajor)) +
                   10 * lamina::cc_minor_of(attr(cudaDevAttrComputeCapabilityMinor));   // LAMINA_EMULATE_CC
            d.smpbo = lamina::smem_optin_of(attr(cudaDevAttrMaxSharedMemoryPerBlockOptin));
            d.integrated = attr(cudaDevAttrIntegrated) != 0;
            d.type = d.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
            d.supports_cooperative_launch = attr(cudaDevAttrCooperativeLaunch) != 0;
            d.nsm = attr(cudaDevAttrMultiProcessorCount);
            d.smpb = (size_t) attr(cudaDevAttrMaxSharedMemoryPerBlock);
            d.warp_size = attr(cudaDevAttrWarpSize);
            d.vmm = false;
            d.vmm_granularity = 0;
            d.prefer_fp32_acc = false;
            d.total_vram = prop.totalGlobalMem;
            d.physical_device = id;
            d.physical_share_count = 1;
            d.virtual_index = 0;
        }
        return in;
    }();
    return info;
}

namespace {
// Buffers are kept and reused: MMQ asks for the same few sizes every launch (its stream-k fixup tiles).
struct CachingPool : ggml_cuda_pool {
    struct Buf {
        void* p;
        size_t size;
        bool used;
    };
    std::vector<Buf> bufs;
    std::mutex mu;
    void* alloc(size_t size, size_t* actual_size) override {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& b : bufs)
            if (!b.used && b.size >= size) {
                b.used = true;
                *actual_size = b.size;
                return b.p;
            }
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, size));
        bufs.push_back({p, size, true});
        *actual_size = size;
        return p;
    }
    void free(void* ptr, size_t) override {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& b : bufs)
            if (b.p == ptr) {
                b.used = false;
                return;
            }
    }
    ~CachingPool() override {
        for (auto& b : bufs) cudaFree(b.p);
    }
};
}   // namespace

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context&, int, int) {
    return std::unique_ptr<ggml_cuda_pool>(new CachingPool());
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device)
    : device(device), name(GGML_CUDA_NAME + std::to_string(device)),
      concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {}

// the engine makes no streams, cuBLAS handles or events through the context: nothing to release but the pools
ggml_backend_cuda_context::~ggml_backend_cuda_context() {}
