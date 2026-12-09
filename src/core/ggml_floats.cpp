// src/core/ggml_floats.cpp - see include/lamina/core/ggml_floats.hpp.
#include "lamina/core/ggml_floats.hpp"

#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/cpu/q8_0_rows.hpp"

#include "ggml.h"

#include <algorithm>
#include <vector>

namespace lamina::core {
namespace {

/// q8_0_mat's rows a thread (a smaller matrix on fewer threads)
constexpr int64_t kQ8RowsPerThread = 256;

/// ggml dequantizes `type`, its blocks this engine's (a ggml of another block layout reads its own bytes otherwise)
bool ggml_dequantizes(uint32_t type) {
    int elems = 0, bytes = 0;
    if (type >= (uint32_t) GGML_TYPE_COUNT || !lamina::block_geometry(type, elems, bytes)) return false;
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
    return tr->to_float != nullptr && tr->blck_size == elems && tr->type_size == (size_t) bytes;
}

}   // namespace

bool floats_readable(uint32_t type) {
    return type == GgmlType::F32 || type == GgmlType::F16 || type == GgmlType::BF16 || ggml_dequantizes(type);
}

bool read_floats(uint32_t type, const uint8_t* src, size_t n, float* out) {
    if (lamina::widen_floats(type, src, n, out)) return true;
    if (!ggml_dequantizes(type)) return false;
    ggml_get_type_traits((ggml_type) type)->to_float(src, out, (int64_t) n);
    return true;
}

bool q8_0_rows(uint32_t type, const uint8_t* src, int64_t rows, int64_t cols, uint8_t* dst) {
    int elems = 0, bytes = 0;
    if (!floats_readable(type) || !lamina::block_geometry(type, elems, bytes) || cols % elems != 0 ||
        cols % kQ8Values != 0)
        return false;
    const size_t in_row = (size_t) (cols / elems) * (size_t) bytes, out_row = (size_t) (cols / kQ8Values) * kQ8_0Bytes;
    std::vector<float> x((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        read_floats(type, src + (size_t) r * in_row, x.size(), x.data());
        lamina::kernels::cpu::quantize_q8_0_rows(x.data(), 1, cols, dst + (size_t) r * out_row);
    }
    return true;
}

Mat q8_0_mat(WeightArena& arena, const float* w, int64_t rows, int64_t cols) {
    Mat m;
    m.type = GgmlType::Q8_0;
    m.n_in = (int) cols;
    m.n_out = (int) rows;
    const size_t bytes = (size_t) rows * (size_t) (cols / kQ8Values) * kQ8_0Bytes;
    std::vector<uint8_t> q(bytes);
    const int64_t threads = std::clamp<int64_t>(rows / kQ8RowsPerThread, 1, (int64_t) kUploadThreads);
    lamina::kernels::cpu::quantize_q8_0_rows(w, rows, cols, q.data(), (int) threads);
    m.d = arena.copy(q.data(), bytes, kWeightPad);
    return m;
}

}   // namespace lamina::core
