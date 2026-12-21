// include/lamina/core/draft_tail.hpp - the draft head's tail (lamina/spec/draft_vocab.hpp's): the head's rows of the
// special tokens past its first rows, gathered into a matrix of their own on the current device, which the draft head
// scores after the first rows (a pick there mapped back by kernels::pick_tail).
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace lamina::core {

struct DraftTail {
    Mat rows;                 ///< the gathered rows (d null: none)
    int32_t* ids = nullptr;   ///< their tokens
};

/// `ids`' rows of `head` (whole blocks a row) on the current device; none where `ids` is empty
inline DraftTail gather_draft_tail(const Mat& head, const std::vector<int32_t>& ids, cudaStream_t st) {
    DraftTail t;
    int elems = 0, bytes = 0;
    if (ids.empty() || !lamina::block_geometry((uint32_t) head.type, elems, bytes) || head.n_in % elems != 0) return t;
    const size_t row = (size_t) (head.n_in / elems) * (size_t) bytes;
    t.ids = dalloc<int32_t>(ids.size());
    LAMINA_CK(cudaMemcpy(t.ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    uint8_t* rows = dalloc<uint8_t>(ids.size() * row);
    lamina::kernels::gather_rows(head.d, (int64_t) row, t.ids, (int64_t) ids.size(), rows, st);
    LAMINA_CK(cudaStreamSynchronize(st));
    t.rows = head;
    t.rows.d = rows;
    t.rows.n_out = (int) ids.size();
    return t;
}

}   // namespace lamina::core
