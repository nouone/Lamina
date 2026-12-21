// include/lamina/core/token_stage.hpp - a forward's position and tokens staged in pinned memory for a card's stream.
#pragma once

#include "lamina/core/run_owned.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace lamina::core {

/// The position and the rows' tokens on their way to a card's device buffer [1 + rows]: two pinned slots in turn,
/// each rewritten once the copy that last read it has run (its event, not the whole stream), so the host stages a
/// prompt's next chunk while the card still runs this one.
struct TokenStage {
    int32_t* pin[2] = {};
    cudaEvent_t read[2] = {};
    int next = 0;

    /// Slots of up to `rows` tokens
    void alloc(int rows) {
        for (int i = 0; i < 2; ++i) {
            LAMINA_CK(hmalloc(&pin[i], ((size_t) rows + 1) * sizeof(int32_t), cudaHostAllocDefault));
            LAMINA_CK(cudaEventCreateWithFlags(&read[i], cudaEventDisableTiming));
        }
    }
    /// `pos`, then toks[0, T), to `dst` on `st`
    void put(int32_t* dst, int64_t pos, const int32_t* toks, int T, cudaStream_t st) {
        int32_t* p = pin[next];
        LAMINA_CK(cudaEventSynchronize(read[next]));
        p[0] = (int32_t) pos;
        std::memcpy(p + 1, toks, (size_t) T * sizeof(int32_t));
        LAMINA_CK(cudaMemcpyAsync(dst, p, ((size_t) T + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        LAMINA_CK(cudaEventRecord(read[next], st));
        next ^= 1;
    }
};

}   // namespace lamina::core
