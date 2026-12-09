// include/lamina/kernels/mapped_copy.hpp - copies between mapped pinned host memory and device memory made by
// kernels, so a handoff stays on the compute queue: a memcpy node is a copy-engine operation, which WDDM submits
// separately (it measured 67 flushes per token).
#pragma once

#include <cstdint>

namespace lamina::kernels {

/// Copies `n` floats from MAPPED pinned host memory (`src` is its device pointer) into device memory, or from device
/// memory into mapped memory: both pointers 16-byte aligned, `n` any count (a float4 a thread, the last n % 4 floats
/// one a thread).
void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream);

/// The doorbell's payload and its ring in ONE kernel.  Copies `x` (n floats), `ids` and `weights`
/// (k each) into the mapped host regions, fences, and increments the mapped sequence number - replacing three
/// device-to-host memcpy nodes (copy-engine operations in the middle of the layer chain) and the ring kernel.
/// verify_parity's reference for verify_router, which publishes inside its own kernel.
void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream);

/// Copy `n` int32 from mapped pinned host memory into device memory with a kernel (the QSA
/// per-token step and positions), instead of a host-to-device memcpy node in the middle of a layer.
void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream);
/// Up to 8 copies from mapped host memory in one launch: `words` 4-byte words each (16 bytes a load where both
/// ends are 16-byte aligned and the count a multiple of 4).  Graph-capturable.
struct MappedCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    int64_t words = 0;
};
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream);

}   // namespace lamina::kernels
