// src/program/prompt_buffers.hpp - the batched prompt path's device buffers on each GPU (PromptBuffers): the expert
// cache's last slots lent for them (SlotLoan), and what those slots take back after a prompt, at once or as the GPU
// tiers' moves (refill_plan); the residency table's upload (prompt_buffers.cpp).
#pragma once

#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/session.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/prefill/experts.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

/// Uploads the expert residency table. Kernels on non-blocking streams read it, which do not wait for the legacy
/// stream this copy runs on, and a copy from pageable memory can return before its DMA has landed: so it waits for it.
cudaError_t res_put(int32_t* dst, const std::vector<int32_t>& res);

/// Expert-cache slots lent to the batched prompt path for its buffers: the cache's last slots, as many as hold the
/// buffers, while at least 128 stay.  `lend` takes their experts out of the residency table (the prompt path
/// streams them instead), `give_back` (give_back_loans) copies them in again from the arena once the prompt is done.
struct SlotLoan {
    lamina::core::ExpertCache* cache = nullptr;
    std::vector<int32_t>* res = nullptr;
    int32_t* d_res = nullptr;   // the table's device copy, or null
    int device = 0;             // the cache's GPU; `main_device` is current again after `give_back`
    int main_device = 0;
    int32_t first = -1;                              // the first lent slot, -1 when the cache cannot spare the bytes
    int64_t keep = 0;                                // the slots [0, keep) are never lent
                                                     // (experts only in VRAM, --vram-pin-gib)
    std::vector<std::pair<int32_t, int32_t>> lent;   // (residency index, slot) while lent

    uint64_t offset(int64_t slot) const;
    /// The last slots that hold `need` bytes; false when the cache cannot spare them.
    bool plan(uint64_t need);
    /// Optional prefetch may use the remaining lendable slots; fixed buffers must fit without another allocation.
    bool plan_prefetch(uint64_t need, uint64_t fixed);
    void* base() const;
    uint64_t bytes() const;
    int64_t slots() const;
    void lend();
    /// After the borrower's last use: give_back_loans of this one.
    bool give_back(lamina::core::ExpertSource& src, int64_t n_expert, std::string& err);
};

/// After the borrowers' last use: each loan's lent slots copied back from `src` once its GPU's work is waited for, as
/// one submission on a stream of that GPU, every loan's queued before any is waited for (the GPUs' links copy at once:
/// a 16K prompt's 1.1 GiB to an RTX 3090 over its x4 link took 184 ms, then 5 GiB to an RTX 5070 Ti 118 ms); then
/// their residency tables, `main_device` current.  False with the reason where a lent slot's expert has no blob or a
/// copy fails (each one's copies waited for all the same; the tables then left without the lent experts).
bool give_back_loans(const std::vector<SlotLoan*>& loans, lamina::core::ExpertSource& src, int64_t n_expert,
                     std::string& err);

/// The prompt's counts into the tiers' usage, each layer's scaled to kPromptUsage: about a conversation's settled
/// counts a layer (~30 routed entries a round kept at 0.7 an update), so the answer's own rounds soon outweigh
/// them, while the prompt's most-routed experts pass the tiers' threshold (2) for their first updates.  (400 a
/// layer: the first answer on new content as fast on average, IQ3_S's slower.)
constexpr float kPromptUsage = 120.0f;
template <class T> void add_prompt_usage(std::vector<T>& usage, const std::vector<uint32_t>& routed, int64_t n_expert) {
    const float total = kPromptUsage;
    if (usage.size() != routed.size()) return;
    for (size_t l0 = 0; l0 < routed.size(); l0 += (size_t) n_expert) {
        double sum = 0;
        for (size_t e = 0; e < (size_t) n_expert; ++e) sum += routed[l0 + e];
        if (sum > 0)
            for (size_t e = 0; e < (size_t) n_expert; ++e) usage[l0 + e] += (T) (total * routed[l0 + e] / sum);
    }
}

/// What a loan's slots take back after a prompt, (layer, expert, slot) each: per layer the lent slots' own experts,
/// except that with `routed` (the prompt's counts) a missing expert routed clearly more often (twice as often and
/// twice more) takes the place of the least-routed of them.  `taken` (n_layers x n_expert): the experts another GPU
/// holds or takes back; this loan's are added to it.
std::vector<std::array<int32_t, 3>> refill_plan(const SlotLoan& loan, const std::vector<uint32_t>* routed,
                                                std::vector<uint8_t>& taken, int64_t n_expert,
                                                lamina::core::ExpertSource& src);

/// The batched prompt path's device buffers on each GPU: expert-cache slots lent for every prompt, as many as its
/// chunk needs, else allocated once for the longest chunk.
struct PromptBuffers {
    lamina::prefill::Prefill* prefill = nullptr;
    lamina::prefill::ExpertRunner* offload = nullptr;   // the second GPU's share, or null
    lamina::prefill::PromptSplit* split = nullptr;      // --prompt-split, or null
    const lamina::core::ModelGeometry* g = nullptr;
    const lamina::core::SessionState* ss = nullptr;
    const lamina::kernels::cpu::ExpertLayout* lay = nullptr;   // the model's experts' layout
    SlotLoan loan, loan2;                                      // each GPU's cache (a null cache lends nothing)
    bool lend = false, lend2 = false;
    // --prompt-split: take's region for each stage of the split, in its order (empty: no split this prompt)
    std::vector<lamina::prefill::PromptSplit::Region> split_regions;
    // --prompt-split L,M: the middle stage, on the tier after the first (`mid`), has the second GPU compute the
    // experts its cache lacks, on this runner; its region comes from that tier's cache (loan3, where it may lend)
    lamina::prefill::ExpertRunner offload_mid;
    bool mid = false, borrow3 = false;
    // --prompt-tiers 2: the later tier's runner for the main GPU's stage, set up or not (`help`); its buffers in its
    // cache's last slots (loan3) unless the card has the room beside its cache (own3: allocated once, nothing to
    // refill after a prompt).  `helping`: this prompt has it (use_helper: not while that tier runs a middle stage)
    lamina::prefill::ExpertRunner helper;
    bool help = false, helping = false;
    SlotLoan loan3;
    bool lend3 = false, own3 = false;

    uint64_t helper_bytes(int64_t chunk) const;
    /// After the prompt path and its second GPU's runner have been initialized.
    bool init(int64_t max_chunk, bool borrow, std::string& err);
    /// Before take: whether this prompt's main stage has the later tier's runner (--prompt-tiers 2).
    void use_helper(bool on);
    /// Before a prompt whose chunks hold up to `chunk` tokens; `split_need`: with a split, each stage's bytes
    /// (PromptSplit::bytes_for, in its order), which `split_regions` then hold when the stages' caches could lend
    /// them (else they stay empty: no split this prompt).
    bool take(int64_t chunk, std::string& err, const std::vector<uint64_t>& split_need = {});
    /// After it: the lent slots refilled.
    bool give_back(lamina::core::ExpertSource& src, std::string& err);
    /// After it, through the tiers of the loans' GPUs (null or off: give_back_loans of those): what the lent slots
    /// take back (refill_plan, `routed` the prompt's counts) is queued as their moves, which go out between and beside
    /// the windows (AdaptiveTier::refill), each admitted as it lands.  Sent at once they held up the first windows,
    /// whose transfers waited behind them: 20-160 ms to the first token after 2K-16K tokens, as much to the second
    /// window.  LAMINA_REFILL_BY_WINDOW=0 sends them so (an A/B).
    /// `gbps_of`: a card's link, the probe's GB/s (the refill's batches).
    bool give_back_tiers(lamina::core::AdaptiveTier* t1, lamina::core::AdaptiveTier* t2, lamina::core::AdaptiveTier* t3,
                         const std::vector<uint32_t>* routed, lamina::core::ExpertSource& src,
                         const std::function<double(int)>& gbps_of, std::string& err);
};

}   // namespace lamina::program
