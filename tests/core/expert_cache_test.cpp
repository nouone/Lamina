// tests/core/expert_cache_test.cpp - ExpertCache's sized slots (a profile's: each slot its pair's blob, open_sized):
// each slot filled with its own blob and read back; a blob larger than its slot refused before any copy, its
// neighbour's bytes kept; a fill of the slot's own size (bytes 0) bounded by that slot, not by the largest; a read back
// past a slot refused; a list of pinned and pageable blobs, each slot its own; a cache larger than the card refused,
// uniform or sized, the refusal naming its own slots.  A GPU, well under a second; no device: skipped (77).
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t kSmall = 1000, kLarge = 3000;   // two layers' blobs (UD-Q4_K_XL's differ by layer)

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

std::vector<uint8_t> blob(int64_t bytes, int seed) {
    std::vector<uint8_t> b((size_t) bytes);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t) (seed * 37 + i * 7);
    return b;
}

}   // namespace

int main() {
    using lamina::core::ExpertCache;
    std::printf("expert_cache_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    ExpertCache cache;
    std::string err;
    if (!cache.open_sized({kSmall, kLarge, kSmall}, 2, 4, err)) {
        std::printf("FAIL: open_sized: %s\n", err.c_str());
        return 1;
    }
    const std::vector<uint8_t> b0 = blob(kSmall, 1), b1 = blob(kLarge, 2), b2 = blob(kSmall, 3);
    const bool filled =
        cache.fill_slots({{0, b0.data(), kSmall}, {1, b1.data(), kLarge}, {2, b2.data(), kSmall}}, nullptr, err) &&
        cudaDeviceSynchronize() == cudaSuccess;
    check(filled && cache.verify_slot(0, b0.data(), err, kSmall) && cache.verify_slot(1, b1.data(), err, kLarge) &&
              cache.verify_slot(2, b2.data(), err, kSmall),
          "each slot filled with its own blob reads back");
    check(cache.slot_room(0) >= kSmall && cache.slot_room(0) < kLarge && cache.slot_room(1) >= kLarge,
          "a slot's room is its own blob's (" + std::to_string(cache.slot_room(0)) + ", " +
              std::to_string(cache.slot_room(1)) + ")");
    const std::vector<uint8_t> big = blob(kLarge, 4);
    err.clear();
    const bool over = cache.fill_slots({{0, big.data(), kLarge}}, nullptr, err);
    cudaDeviceSynchronize();
    check(!over && err.find("slot 0") != std::string::npos && cache.verify_slot(1, b1.data(), err, kLarge),
          "a larger layer's blob for a small slot is refused, its neighbour kept");
    const std::vector<uint8_t> whole = blob(cache.slot_room(0), 5);
    const bool own = cache.fill_slots({{0, whole.data(), 0}}, nullptr, err) && cudaDeviceSynchronize() == cudaSuccess;
    check(own && cache.verify_slot(0, whole.data(), err) && cache.verify_slot(1, b1.data(), err, kLarge),
          "a fill of the slot's own size stays in that slot");
    err.clear();
    const bool past = cache.verify_slot(0, big.data(), err, kLarge);
    check(!past && err.find("slot 0") != std::string::npos, "a read back past a slot is refused: " + err);
    // a list of pinned and pageable blobs: the pinned one sent as a submission of its own, the others a copy each
    lamina::core::HostAlloc held;
    const std::vector<uint8_t> q0 = blob(kSmall, 6), q1 = blob(kLarge, 7), q2 = blob(kSmall, 8);
    bool mixed = held.alloc(kLarge, cudaHostAllocDefault);
    if (mixed) std::memcpy(held.get(), q1.data(), q1.size());
    err.clear();
    mixed = mixed &&
            cache.fill_slots({{0, q0.data(), kSmall}, {1, held.as<uint8_t>(), kLarge, true}, {2, q2.data(), kSmall}},
                             nullptr, err) &&
            cudaDeviceSynchronize() == cudaSuccess;
    check(mixed && cache.verify_slot(0, q0.data(), err, kSmall) && cache.verify_slot(1, q1.data(), err, kLarge) &&
              cache.verify_slot(2, q2.data(), err, kSmall),
          "pinned and pageable blobs in one list, each slot its own" + (err.empty() ? "" : ": " + err));
    // more than any card holds (a TiB): refused before any allocation, each refusal its own slots'
    constexpr int64_t kHuge = 1 << 20, kMiB = 1 << 20;
    ExpertCache huge;
    std::string why;
    const bool uniform = huge.open(kHuge, 2, 4, kMiB, why);
    check(!uniform && why.find("1048576 slots of 1048576 B") != std::string::npos, "a uniform cache too large: " + why);
    const bool sized = huge.open_sized(std::vector<int64_t>((size_t) kHuge, kMiB), 2, 4, why);
    check(!sized && why.find("1048576 slots of their layers' sizes") != std::string::npos,
          "a sized cache too large: " + why);
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
