// include/lamina/core/lora_limits.hpp - the LoRA adapters' limits the qwen35 path's kernels hold to (q36_lora.cuh),
// and the rule a pair is held to against its product, which the file check (model_check.cpp's lora_file_problem) and
// the load (q36_load.cpp) both apply: one place for both.
#pragma once

#include <cstdint>
#include <string>

namespace lamina::core {

constexpr int kLoraGroup = 8;           ///< a pair's rank is padded to a multiple of it (the A stage's rows a block)
constexpr int kLoraMaxRank = 512;       ///< the ranks of a product's pairs summed, at most
constexpr int kLoraInputMultiple = 8;   ///< a product's inputs a multiple of it (the elements a lane reads at once)

/// A pair's rank padded to whole groups.
constexpr int64_t lora_padded_rank(int64_t rank) { return (rank + kLoraGroup - 1) / kLoraGroup * kLoraGroup; }

/// Why the kernels take no pair `name` (lora_a [a_in, rank], lora_b [rank, b_out]) for a product of n_in inputs and
/// n_out outputs: widths of another model, a rank or an input count past theirs; empty when they take it.
inline std::string lora_pair_problem(const std::string& name, int64_t n_in, int64_t n_out, int64_t a_in, int64_t b_out,
                                     int64_t rank) {
    if (a_in != n_in || b_out != n_out)
        return name + " is " + std::to_string(n_in) + " x " + std::to_string(n_out) + " in the model, its pair " +
               std::to_string(a_in) + " x " + std::to_string(b_out) + " (an adapter of another model?)";
    if (n_in % kLoraInputMultiple != 0 || lora_padded_rank(rank) > kLoraMaxRank)
        return name + ": rank " + std::to_string(rank) + " over " + std::to_string(n_in) + " inputs (ranks up to " +
               std::to_string(kLoraMaxRank) + ", inputs a multiple of " + std::to_string(kLoraInputMultiple) + ")";
    return {};
}

}   // namespace lamina::core
