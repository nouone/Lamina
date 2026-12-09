// include/lamina/core/weight_arena.hpp - a model's weights on each GPU in one range of addresses (the qwen35, Hy4-flash
// and Inkling 2 paths): a cudaMalloc a weight rounds each up to the allocator's pages, and a weight's zeroed tail
// past bytes that fill their pages takes one page more.
#pragma once

#include "lamina/core/vmm.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace lamina::core {

/// A load's weights: each device's in one range of addresses (core/vmm.hpp, the device's whole memory reserved), its
/// chunks mapped as the weights are taken, so the device gives them their bytes rounded up once.  Without virtual
/// memory management (vmm_available), or the addresses for it, each weight is a cudaMalloc of its own (run_owned.hpp's
/// dalloc: the run frees it).  What it maps lives as long as it does: it waits for each device before giving its range
/// back.
class WeightArena {
public:
    WeightArena() = default;
    ~WeightArena();
    WeightArena(const WeightArena&) = delete;
    WeightArena& operator=(const WeightArena&) = delete;

    /// `bytes` on the current device, at cudaMalloc's alignment (256); a device without room for them ends the run
    /// (Fatal, said)
    uint8_t* take(uint64_t bytes);
    /// `n` bytes from the host's `src` on the current device, `tail` zero bytes after them
    uint8_t* copy(const void* src, uint64_t n, uint64_t tail = 0);
    /// `h` on the current device
    const float* floats(const std::vector<float>& h) {
        return reinterpret_cast<const float*>(copy(h.data(), h.size() * sizeof(float)));
    }

private:
    struct Range {
        VmmRange r;
        bool on = false;      // its addresses reserved (else a cudaMalloc a weight)
        uint64_t used = 0;    // the bytes taken
        int64_t mapped = 0;   // the chunks mapped, from the range's start
    };
    std::map<int, std::unique_ptr<Range>> ranges_;   // by device
};

}   // namespace lamina::core
