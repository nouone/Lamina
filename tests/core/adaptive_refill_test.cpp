// tests/core/adaptive_refill_test.cpp - the lent slots' refill through an adaptive tier (AdaptiveTier::refill), on the
// first GPU: by window a batch a pump, no update ranked and no move dropped until it is through; what a new loan gives
// up (drop_queued) back among the empty slots, which the next update fills; at once every move sent in the call; each
// expert's bytes in its slot in the end.  A paced tier (its copies between windows) and an unpaced one.
#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int64_t kLayers = 4, kExperts = 16, kHeld = 4;   // experts [0, kHeld) of each layer in slots of their own
constexpr int64_t kLent = 4;                               // experts [kHeld, kHeld + kLent) go to the lent slots
constexpr uint64_t kBlob = 1 << 20;
constexpr uint64_t kBatch = 2 * kBlob + kBlob / 2;   // a paced tier's pump: two whole experts
constexpr int64_t kWanted = 12;                      // an expert neither held nor refilled

/// Every expert pinned, its bytes its own
class Source : public lamina::core::ExpertSource {
public:
    bool init() {
        lay_.n_layers = kLayers;
        lay_.n_expert = kExperts;
        lay_.bytes.assign((size_t) kLayers, kBlob);
        for (int64_t l = 0; l < kLayers; ++l) lay_.offset.push_back((uint64_t) (l * kExperts) * kBlob);
        lay_.max_blob = kBlob;
        lay_.total = (uint64_t) (kLayers * kExperts) * kBlob;
        if (!arena_.alloc(lay_.total, cudaHostAllocDefault)) return false;
        auto* p = (uint8_t*) arena_.get();
        for (uint64_t i = 0; i < lay_.total; ++i) p[i] = (uint8_t) (i / kBlob * 37 + i % 251);
        return true;
    }
    const uint8_t* blob(int64_t l, int64_t e) override {
        return (const uint8_t*) arena_.get() + (uint64_t) (l * kExperts + e) * kBlob;
    }
    const lamina::kernels::cpu::ExpertLayout& layout() const override { return lay_; }
    bool pinned(int64_t, int64_t) const override { return true; }
    bool in_ram(int64_t, int64_t) const override { return true; }

private:
    lamina::kernels::cpu::ExpertLayout lay_;
    lamina::core::HostAlloc arena_;
};

int bad = 0;
void check(bool ok, const char* tier, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s: %s\n", tier, what);
    ++bad;
}

/// A cache with its lent slots just given back, its tier and the refill's moves
struct Case {
    const char* name;
    lamina::core::ExpertCache cache;
    lamina::core::AdaptiveTier tier;
    std::vector<int32_t> res = std::vector<int32_t>((size_t) (kLayers * kExperts), lamina::core::kNotResident);
    std::vector<float> usage = std::vector<float>((size_t) (kLayers * kExperts), 0.0f);
    std::vector<std::array<int32_t, 3>> moves;
    std::string err;

    Case(Source& src, bool paced) : name(paced ? "paced" : "unpaced") {
        check(cache.open(kLayers * (kHeld + kLent), kLayers, kExperts, (int64_t) kBlob, err), name, "the cache");
        check(tier.init(cache, src, res, kLayers, kExperts, 64, err), name, "the tier");
        if (paced) tier.set_paced(nullptr);
        for (int64_t l = 0; l < kLayers; ++l) {
            for (int64_t e = 0; e < kHeld; ++e) res[(size_t) (l * kExperts + e)] = (int32_t) (l * kHeld + e);
            for (int64_t k = 0; k < kLent; ++k)
                moves.push_back({(int32_t) l, (int32_t) (kHeld + k), (int32_t) (kLayers * kHeld + l * kLent + k)});
            usage[(size_t) (l * kExperts + kWanted)] = 100.0f;
        }
    }
    int64_t refilled() const {
        int64_t n = 0;
        for (const auto& m : moves) n += res[(size_t) (m[0] * kExperts + m[1])] == m[2] ? 1 : 0;
        return n;
    }
    bool bytes_right(Source& src) {
        for (size_t i = 0; i < res.size(); ++i)
            if (res[i] >= kLayers * kHeld &&
                !cache.verify_slot(res[i], src.blob((int64_t) i / kExperts, (int64_t) i % kExperts), err))
                return false;
        return true;
    }
};

void by_window(Source& src, bool paced) {
    Case c(src, paced);
    const auto all = (int64_t) c.moves.size();
    check(c.tier.refill(c.moves, kBatch, true, c.err) && c.tier.sent_bytes == 0, c.name, "by window: none sent yet");
    check(c.tier.pump_all(c.err) && c.tier.sent_bytes > 0 && c.tier.sent_bytes <= kBatch, c.name,
          "by window: a pump sends one batch");
    check(c.tier.adapt(c.usage, c.err, false) && c.tier.swaps == 0 && c.tier.dropped == 0, c.name,
          "no update while the refill goes on");
    for (int i = 0; i < 64 && c.tier.refill_left(); ++i) check(c.tier.refill_step(c.err), c.name, "a step");
    check(!c.tier.refill_left() && c.refilled() == all, c.name, "by window: every expert in its slot");
    check(c.bytes_right(src), c.name, "by window: the slots' bytes");
    check(c.tier.adapt(c.usage, c.err, false) && c.tier.swaps == kLayers, c.name, "the updates again after it");
}

void given_up(Source& src, bool paced) {
    Case c(src, paced);
    check(c.tier.refill(c.moves, kBatch, true, c.err) && c.tier.refill_step(c.err), c.name, "a refill's first batch");
    c.tier.drop_queued();
    c.tier.apply_pending(true);
    const int64_t in = c.refilled();
    check(in > 0 && in < (int64_t) c.moves.size(), c.name, "given up: the batch sent is in, the rest is not");
    check(!c.tier.refill_left() && c.tier.free_slots() == (int64_t) c.moves.size() - in, c.name,
          "given up: the slots left are empty ones");
    check(c.tier.adapt(c.usage, c.err, false), c.name, "given up: the next update");
    c.tier.apply_pending(true);
    int64_t wanted = 0;
    for (int64_t l = 0; l < kLayers; ++l) wanted += c.res[(size_t) (l * kExperts + kWanted)] >= 0 ? 1 : 0;
    check(wanted == kLayers && c.bytes_right(src), c.name, "given up: the next update's experts in, their bytes");
}

void at_once(Source& src, bool paced) {
    Case c(src, paced);
    check(c.tier.refill(c.moves, kBatch, false, c.err) && !c.tier.refill_left() &&
              c.tier.sent_bytes == c.moves.size() * kBlob,
          c.name, "at once: every move sent");
    c.tier.apply_pending(true);
    check(c.refilled() == (int64_t) c.moves.size() && c.bytes_right(src), c.name, "at once: every expert, its bytes");
}

}   // namespace

int main() {
    Source src;
    if (!src.init()) {
        std::printf("adaptive_refill_test: no pinned memory\n");
        return 1;
    }
    for (const bool paced : {true, false}) {
        by_window(src, paced);
        given_up(src, paced);
        at_once(src, paced);
    }
    std::printf(bad == 0 ? "adaptive_refill_test: ok\n" : "adaptive_refill_test: %d failed\n", bad);
    return bad == 0 ? 0 : 1;
}
