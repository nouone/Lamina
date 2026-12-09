// include/lamina/hy4/kernel_limits.hpp - what Hy4-flash's kernels take of a model's geometry (the sizes they are
// built for: kernel_sizes.hpp): the engine's load and lamina check refuse a model past them alike.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/hy4/geometry.hpp"
#include "lamina/hy4/kernel_sizes.hpp"

#include <string>

namespace lamina::hy4 {

/// "" or the first limit of the kernels that `g` passes
inline std::string kernel_limits(const Geometry& g) {
    namespace k = sizes;
    using std::to_string;
    auto no = [](const std::string& what, const std::string& takes) {
        return "Hy4-flash's path does not run " + what + " (its kernels take " + takes + ")";
    };
    if (g.kv_lora != k::kLatent) return no("a latent of " + to_string(g.kv_lora) + " values", to_string(k::kLatent));
    if (g.n_rot != k::kRot) return no(to_string(g.n_rot) + " rotated values a head", to_string(k::kRot));
    if (g.k_head != k::kHead) return no("query heads of " + to_string(g.k_head) + " values", to_string(k::kHead));
    if (g.idx_heads != k::kIdxHeads || g.idx_dim != k::kIdxDim)
        return no("an indexer of " + to_string(g.idx_heads) + " heads of " + to_string(g.idx_dim) + " values",
                  to_string(k::kIdxHeads) + " of " + to_string(k::kIdxDim));
    for (int64_t h : g.n_head)
        if (h % k::kHeadGroup != 0)
            return no("a layer of " + to_string(h) + " heads", "whole groups of " + to_string(k::kHeadGroup));
    if (g.hc > k::kHcMax) return no(to_string(g.hc) + " hyper-connection streams", "at most " + to_string(k::kHcMax));
    if (g.n_expert > k::kExpertMax || g.top_k > k::kPicksMax)
        return no(to_string(g.n_expert) + " experts a layer, " + to_string(g.top_k) + " a token",
                  "at most " + to_string(k::kExpertMax) + ", " + to_string(k::kPicksMax));
    if (g.eng_dim > k::kEngramDimMax)
        return no("Engram rows of " + to_string(g.eng_dim) + " values", "at most " + to_string(k::kEngramDimMax));
    return {};
}

/// Why the path does not read `t` (named `name`) as a dense matrix: it takes Q8_0, and BF16 or F32 of whole 32-value
/// rows, which it makes Q8_0 as it reads them; empty when it does.  The file check and the load (hy4_load.cpp) hold a
/// matrix to it.
inline std::string dense_matrix_problem(const std::string& name, const TensorInfo& t) {
    if (t.type == GgmlType::Q8_0 ||
        ((t.type == GgmlType::BF16 || t.type == GgmlType::F32) && t.shape[0] % kQ8Values == 0))
        return {};
    return name + " is " + t.type_name() + "; this path reads its dense matrices as Q8_0 (or BF16 / F32 made Q8_0)";
}

/// The routed experts' formats as the path holds them: a BF16 file's made Q8_0 as they are read (`bf16`), another's
/// as the file has them.
struct ExpertTypes {
    bool bf16;
    int gate_up, down;
};
inline ExpertTypes expert_types(uint32_t gate_up, uint32_t down) {
    const bool bf16 = gate_up == GgmlType::BF16 && down == GgmlType::BF16;
    return {bf16, bf16 ? (int) GgmlType::Q8_0 : (int) gate_up, bf16 ? (int) GgmlType::Q8_0 : (int) down};
}

}   // namespace lamina::hy4
