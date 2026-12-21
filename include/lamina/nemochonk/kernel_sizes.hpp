// include/lamina/nemochonk/kernel_sizes.hpp - the sizes NemoChonk's kernels are written for (src/nemochonk).
// Header-only and GPU-free.
#pragma once

#include <cstdint>

namespace lamina::nemochonk {
namespace sizes {

inline constexpr int kMaxT = 8;           ///< a decode or verify window's rows (the native MMVQ's columns)
inline constexpr int kHeadDim = 256;      ///< an attention head's keys and values
inline constexpr int kHeadsMax = 32;      ///< attention heads a query
inline constexpr int kIdxDim = 128;       ///< an indexer head
inline constexpr int kIdxHeadsMax = 8;    ///< indexer heads
inline constexpr int kSsmState = 128;     ///< a DeltaProduct head's q and k
inline constexpr int kSsmV = 64;          ///< ... its values
inline constexpr int kStreams = 3;        ///< the hyper-connection streams
inline constexpr int kExpertMax = 1024;   ///< the router's experts (k_route_w: 32 a lane)
inline constexpr int kPicksMax = 32;      ///< its picks a token

}   // namespace sizes

}   // namespace lamina::nemochonk
