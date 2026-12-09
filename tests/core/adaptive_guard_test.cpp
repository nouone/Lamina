// tests/core/adaptive_guard_test.cpp - the adaptive tier's guard (core::pageable_blobs, AdaptiveTier::guarded): on
// where a blob the tier copies, an expert in RAM, lies in pageable memory; off where the RAM's experts are all pinned,
// an expert only in VRAM among them (--vram-pin-gib: a layer's expert 0 too).  An arena-like source: its first layers
// pinned, some experts only in VRAM (CPU only).
#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <utility>

namespace {

constexpr int64_t kLayers = 4, kExperts = 8;

/// ArenaExpertSource's answers: layers [0, pinned_layers) page-locked, `vram_only` held by a GPU alone
class Source : public lamina::core::ExpertSource {
public:
    int64_t pinned_layers = kLayers;
    std::set<std::pair<int64_t, int64_t>> vram_only;
    const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
    const lamina::kernels::cpu::ExpertLayout& layout() const override { return lay_; }
    bool pinned(int64_t layer, int64_t expert) const override { return layer < pinned_layers && in_ram(layer, expert); }
    bool in_ram(int64_t layer, int64_t expert) const override { return vram_only.count({layer, expert}) == 0; }

private:
    lamina::kernels::cpu::ExpertLayout lay_;
};

}   // namespace

int main() {
    int bad = 0;
    auto expect = [&](const char* what, const Source& s, bool guarded) {
        if (lamina::core::pageable_blobs(s, kLayers, kExperts) != guarded) {
            std::printf("FAIL: %s: %s\n", what, guarded ? "not guarded" : "guarded");
            ++bad;
        }
    };
    Source all;
    expect("every layer pinned", all, false);
    Source pin0 = all;
    pin0.vram_only = {{1, 0}, {1, 3}, {2, 5}};
    expect("every layer pinned, layer 1's expert 0 only in VRAM", pin0, false);
    Source tail;
    tail.pinned_layers = kLayers - 1;
    expect("the last layer pageable", tail, true);
    Source tail0 = tail;
    tail0.vram_only = {{kLayers - 1, 0}};
    expect("the last layer pageable, its expert 0 only in VRAM", tail0, true);
    Source tail_vram = tail;
    for (int64_t e = 0; e < kExperts; ++e) tail_vram.vram_only.insert({kLayers - 1, e});
    expect("the last layer pageable, every expert of it only in VRAM", tail_vram, false);
    std::printf(bad == 0 ? "adaptive_guard_test: ok\n" : "adaptive_guard_test: %d failed\n", bad);
    return bad == 0 ? 0 : 1;
}
