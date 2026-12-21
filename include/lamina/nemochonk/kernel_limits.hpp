// include/lamina/nemochonk/kernel_limits.hpp - a NemoChonk file's geometry checked against the sizes its kernels are
// written for (kernel_sizes.hpp), for the engine's load and lamina check alike.  Header-only and GPU-free.
#pragma once

#include "lamina/nemochonk/geometry.hpp"
#include "lamina/nemochonk/kernel_sizes.hpp"

#include <string>

namespace lamina::nemochonk {

/// "" where the kernels take the geometry, else why not
inline std::string kernel_limits(const Geometry& g) {
    using namespace sizes;
    if (g.head_dim != kHeadDim || g.n_head > kHeadsMax) return "attention heads other than up to 32 of 256";
    if (g.idx_dim != kIdxDim || g.idx_heads > kIdxHeadsMax) return "indexer heads other than up to 8 of 128";
    if (g.ssm_state != kSsmState || g.ssm_v() != kSsmV) return "DeltaProduct heads other than 128 keys, 64 values";
    if (g.hc != kStreams) return "hyper-connection streams other than 3";
    if (g.n_expert > kExpertMax || g.top_k > kPicksMax) return "more than 1024 experts or 32 picks";
    if (g.n_latent % 32 != 0) return "a latent width not of whole q8_1 blocks";
    return {};
}

}   // namespace lamina::nemochonk
