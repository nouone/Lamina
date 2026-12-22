// src/program/prompt_buffers.cpp - the prompt path's buffers in lent expert-cache slots and their refill
// (prompt_buffers.hpp).
#include "prompt_buffers.hpp"

#include "lamina/core/cuda_owners.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace lamina::program {

cudaError_t res_put(int32_t* dst, const std::vector<int32_t>& res) {
    const cudaError_t e = cudaMemcpy(dst, res.data(), res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    return e != cudaSuccess ? e : cudaStreamSynchronize(cudaStreamLegacy);
}

uint64_t SlotLoan::offset(int64_t slot) const {
    return cache->slot_offsets() ? cache->slot_offsets()[slot]
                                 : (uint64_t) slot * (uint64_t) (cache->bytes() / cache->slots());
}

bool SlotLoan::plan(uint64_t need) {
    int64_t k = 0;
    while (k < cache->slots() && (uint64_t) cache->bytes() - offset(cache->slots() - k) < need) ++k;
    first = k + 128 <= cache->slots() && cache->slots() - k >= keep ? (int32_t) (cache->slots() - k) : -1;
    return first >= 0;
}

bool SlotLoan::plan_prefetch(uint64_t need, uint64_t fixed) {
    const int64_t retained = std::max<int64_t>(128, keep);
    const uint64_t room = retained <= cache->slots() ? (uint64_t) cache->bytes() - offset(retained) : 0;
    uint64_t bytes = 0;
    if (!lamina::prefill::fit_prefetch(fixed, need, room, bytes)) {
        first = -1;
        return false;
    }
    return plan(bytes);
}

void* SlotLoan::base() const { return first >= 0 ? (void*) cache->device_slot(first) : nullptr; }

uint64_t SlotLoan::bytes() const { return first >= 0 ? (uint64_t) cache->bytes() - offset(first) : 0; }

int64_t SlotLoan::slots() const { return first >= 0 ? cache->slots() - first : 0; }

void SlotLoan::lend() {
    if (first < 0) return;
    std::vector<int32_t>& r = *res;
    for (size_t i = 0; i < r.size(); ++i)
        if (r[i] >= first) {
            lent.emplace_back((int32_t) i, r[i]);
            r[i] = lamina::core::kNotResident;
        }
    if (d_res != nullptr) res_put(d_res, r);
}

bool SlotLoan::give_back(lamina::core::ExpertSource& src, int64_t n_expert, std::string& err) {
    return give_back_loans({this}, src, n_expert, err);
}

bool give_back_loans(const std::vector<SlotLoan*>& loans, lamina::core::ExpertSource& src, int64_t n_expert,
                     std::string& err) {
    struct Back {
        SlotLoan* loan = nullptr;
        lamina::core::Stream stream;   // the copies' (cudaMemcpyBatchAsync takes no legacy stream)
    };
    std::vector<Back> backs;
    bool ok = true;
    const auto& lay = src.layout();
    for (SlotLoan* l : loans) {
        if (!ok || l->lent.empty()) continue;
        const lamina::core::OnDevice on(l->device);
        cudaDeviceSynchronize();   // the borrower's last use of the slots
        std::vector<lamina::core::ExpertCache::SlotFill> fills;
        for (const auto& [i, slot] : l->lent) {
            const int64_t layer = i / n_expert, e = i % n_expert;
            const uint8_t* b = src.blob(layer, e);
            if (b == nullptr) {
                err = "no arena blob for a lent slot";
                ok = false;
                break;
            }
            fills.push_back({slot, b, (int64_t) lay.blob_bytes(layer), src.pinned(layer, e)});
        }
        Back& back = backs.emplace_back();
        back.loan = l;
        if (ok && !back.stream.create(cudaStreamNonBlocking)) {
            err = "no stream for a loan's copies back";
            ok = false;
        }
        ok = ok && l->cache->fill_slots(fills, back.stream, err);
    }
    for (Back& b : backs) {   // every loan's copies landed, a failed one's too
        const cudaError_t e = b.stream != nullptr ? cudaStreamSynchronize(b.stream) : cudaSuccess;
        if (ok && e != cudaSuccess) {
            err = std::string("a loan's copies back: ") + cudaGetErrorString(e);
            ok = false;
        }
    }
    for (Back& b : backs) {
        SlotLoan& l = *b.loan;
        const lamina::core::OnDevice on(l.main_device);
        if (ok)
            for (const auto& [i, slot] : l.lent) (*l.res)[(size_t) i] = slot;
        if (ok && l.d_res != nullptr) res_put(l.d_res, *l.res);
        l.lent.clear();
    }
    return ok;
}

std::vector<std::array<int32_t, 3>> refill_plan(const SlotLoan& loan, const std::vector<uint32_t>* routed,
                                                std::vector<uint8_t>& taken, int64_t n_expert,
                                                lamina::core::ExpertSource& src) {
    std::vector<std::array<int32_t, 3>> out;
    std::vector<std::pair<int32_t, int32_t>> lent = loan.lent;   // (residency index, slot), by layer
    std::sort(lent.begin(), lent.end());
    std::vector<std::pair<uint32_t, int32_t>> vict, cand;
    for (size_t a = 0; a < lent.size();) {
        const int64_t l = lent[a].first / n_expert;
        size_t b = a;
        while (b < lent.size() && lent[b].first / n_expert == l) ++b;
        const uint32_t* r = routed ? routed->data() + l * n_expert : nullptr;
        vict.clear();
        cand.clear();
        for (size_t i = a; i < b; ++i) {
            const int32_t e = (int32_t) (lent[i].first % n_expert);
            vict.emplace_back(r ? r[e] : 0u, e);
        }
        if (r != nullptr) {
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                const size_t i = (size_t) (l * n_expert + e);
                bool own = false;
                for (size_t k = a; k < b && !own; ++k) own = lent[k].first == (int32_t) i;
                if (!own && !taken[i] && (*loan.res)[i] < 0 && r[e] > 0 && src.in_ram(l, e)) cand.emplace_back(r[e], e);
            }
            std::sort(vict.begin(), vict.end());
            std::sort(cand.begin(), cand.end(), std::greater<>());   // the most routed first
            for (size_t k = 0; k < vict.size() && k < cand.size() && cand[k].first >= 2 * vict[k].first + 2; ++k)
                vict[k] = cand[k];
        }
        for (size_t k = 0; k < vict.size(); ++k) {
            out.push_back({(int32_t) l, vict[k].second, lent[a + k].second});
            taken[(size_t) (l * n_expert + vict[k].second)] = 1;
        }
        a = b;
    }
    return out;
}

uint64_t PromptBuffers::helper_bytes(int64_t chunk) const {
    return (lamina::prefill::ExpertRunner::bytes_needed(*lay, chunk, g->n_expert, true, false) + 255) & ~255ull;
}

bool PromptBuffers::init(int64_t max_chunk, bool borrow, std::string& err) {
    if (help) {   // (a card with neither the room nor the slots: the prompts run without its share)
        lend3 = !own3 && borrow && loan3.cache != nullptr && loan3.res != nullptr && !loan3.res->empty() &&
                loan3.plan(helper_bytes(max_chunk));
        std::string he;
        if (!lend3 && !helper.bind(nullptr, 0, max_chunk, he)) {
            std::fprintf(stderr, "lamina: --prompt-tiers off: %s\n", he.c_str());
            help = false;
            prefill->set_helpers({});
        }
    }
    helping = help;
    borrow3 = borrow && loan3.cache != nullptr && loan3.res != nullptr && !loan3.res->empty();
    lend =
        borrow && loan.cache != nullptr && loan.res != nullptr && !loan.res->empty() &&
        loan.plan(lamina::prefill::Prefill::bytes_needed(*g, *lay, *ss, max_chunk, offload != nullptr, help ? 1 : 0));
    lend2 = offload != nullptr && borrow && loan2.cache != nullptr && loan2.res != nullptr && !loan2.res->empty() &&
            loan2.plan(lamina::prefill::ExpertRunner::bytes_needed(*lay, max_chunk, g->n_expert, true, true));
    return (lend || prefill->bind(nullptr, 0, max_chunk, err)) &&
           (offload == nullptr || lend2 || offload->bind(nullptr, 0, max_chunk, err));
}

void PromptBuffers::use_helper(bool on) {
    on = on && help;
    if (on == helping) return;
    helping = on;
    prefill->set_helpers(on ? std::vector<lamina::prefill::ExpertRunner*>{&helper}
                            : std::vector<lamina::prefill::ExpertRunner*>{});
}

bool PromptBuffers::take(int64_t chunk, std::string& err, const std::vector<uint64_t>& split_need) {
    auto up = [](uint64_t n) { return (n + 255) & ~255ull; };
    // sized before either loan, from the residency both GPUs' prefetch areas are sized for
    const uint64_t need = lend ? prefill->bytes_for(chunk) : 0;
    const uint64_t need2 = lend2 ? offload->bytes_for(chunk, loan.res ? loan.res->data() : nullptr) : 0;
    split_regions.clear();
    if (lend) {
        const uint64_t fixed =
            lamina::prefill::Prefill::bytes_needed(*g, *lay, *ss, chunk, offload != nullptr, helping ? 1 : 0);
        if (!loan.plan_prefetch(need, fixed)) {
            err = "prompt buffers no longer fit in the main GPU's lendable cache";
            return false;
        }
        loan.lend();
    }
    // no loan (none, or not this prompt's bytes): the runner's own buffers, carved for this chunk as a loan is,
    // so neither the last loan's slots, refilled since, nor another chunk size stays bound
    if (!prefill->bind(loan.base(), loan.bytes(), chunk, err)) return false;
    if (offload == nullptr) return true;
    // the later tier's cache lends its --prompt-tiers runner's buffers (unless they are its own) and a middle
    // stage's region; the second GPU's its runner for the main GPU's stage, then with a split the middle stage's
    // runner and its own stage's region
    const uint64_t one3 = helping ? helper_bytes(chunk) : 0;
    const uint64_t h3 = lend3 ? one3 : 0;
    const bool want = !split_need.empty() && split_need.size() == (mid ? 2u : 1u);
    const uint64_t r2 = up(need2);
    const uint64_t r2m = want && mid ? up(offload_mid.bytes_for(chunk, loan3.res ? loan3.res->data() : nullptr)) : 0;
    bool with_split = want && lend2 && loan2.plan(r2 + r2m + up(split_need.back()));
    if (with_split && mid) with_split = borrow3 && loan3.plan(h3 + up(split_need.front()));
    if (lend2) {
        if (!with_split && !loan2.plan_prefetch(need2, lamina::prefill::ExpertRunner::bytes_needed(
                                                           *lay, chunk, g->n_expert, true, true))) {
            err = "prompt buffers no longer fit in the offload GPU's lendable cache";
            return false;
        }
        loan2.lend();
    }
    if (!(with_split && mid)) {
        if (h3 > 0) loan3.plan(h3);
        else loan3.first = -1;
    }
    loan3.lend();
    if (!offload->bind(loan2.base(), with_split ? r2 : loan2.bytes(), chunk, err)) return false;
    uint8_t* const base2 = (uint8_t*) loan2.base();
    uint8_t* const base3 = (uint8_t*) loan3.base();
    const bool in3 = lend3 && base3 != nullptr;   // the later tier's runner in its cache's last slots, else its own
    if (helping && !helper.bind(in3 ? base3 : nullptr, in3 ? one3 : 0, chunk, err)) return false;
    if (with_split) {
        if (mid) {
            if (!offload_mid.bind(base2 + r2, r2m, chunk, err)) return false;
            split_regions.push_back({base3 + h3, loan3.bytes() - h3});
        }
        split_regions.push_back({base2 + r2 + r2m, loan2.bytes() - r2 - r2m});
    }
    return true;
}

bool PromptBuffers::give_back(lamina::core::ExpertSource& src, std::string& err) {
    return give_back_loans({&loan, &loan2, &loan3}, src, g->n_expert, err);
}

bool PromptBuffers::give_back_tiers(lamina::core::AdaptiveTier* t1, lamina::core::AdaptiveTier* t2,
                                    lamina::core::AdaptiveTier* t3, const std::vector<uint32_t>* routed,
                                    lamina::core::ExpertSource& src, const std::function<double(int)>& gbps_of,
                                    std::string& err) {
    static const bool by_window = [] {
        const char* v = std::getenv("LAMINA_REFILL_BY_WINDOW");
        return v == nullptr || std::atoi(v) != 0;
    }();
    std::vector<uint8_t> taken(loan.res ? loan.res->size() : loan2.res ? loan2.res->size() : 0, 0);
    for (const SlotLoan* l : {&loan, &loan2, &loan3})
        if (l->res != nullptr)
            for (size_t i = 0; i < taken.size() && i < l->res->size(); ++i) taken[i] |= (*l->res)[i] >= 0 ? 1 : 0;
    const std::pair<SlotLoan*, lamina::core::AdaptiveTier*> loans[3] = {{&loan, t1}, {&loan2, t2}, {&loan3, t3}};
    std::vector<SlotLoan*> back;   // the loans of GPUs without a tier: copied back first, at once
    for (const auto& [l, t] : loans)
        if (!l->lent.empty() && (t == nullptr || !t->on())) back.push_back(l);
    if (!give_back_loans(back, src, g->n_expert, err)) return false;
    for (const auto& [l, t] : loans) {
        if (l->lent.empty()) continue;   // (those given back among them)
        {
            const lamina::core::OnDevice on(l->device);
            cudaDeviceSynchronize();   // the prompt path's last use of the slots
        }
        auto moves = refill_plan(*l, routed, taken, g->n_expert, src);
        if (routed != nullptr) {   // the prompt's most routed first
            auto uses = [&](const std::array<int32_t, 3>& m) {
                return (*routed)[(size_t) m[0] * (size_t) g->n_expert + (size_t) m[1]];
            };
            std::stable_sort(moves.begin(), moves.end(),
                             [&](const auto& a, const auto& b) { return uses(a) > uses(b); });
        }
        l->lent.clear();
        // the refill's batches: what the card's link moves in ~8 ms, 64 to 256 MiB (an RTX 3090's x4: 64; an RTX
        // 5070 Ti's x16: 256)
        const double batch = gbps_of(l->device) * 1e9 * 0.008;
        // a card without a tier behind it: at once where its link is through in kAtOnceMs, which costs the answer less
        // than the CPU's work on the experts still missing (an RTX 5070 Ti's x16: ~30 ms, answers 1% sooner; an RTX
        // 3090's x4, over 100 ms: up to 12% later)
        constexpr double kAtOnceMs = 50;
        uint64_t bytes = 0;
        for (const auto& m : moves) bytes += lay->blob_bytes(m[0]);
        const bool alone = l == &loan && (t2 == nullptr || !t2->on());
        const bool paced = by_window && !(alone && (double) bytes < gbps_of(l->device) * 1e6 * kAtOnceMs);
        if (!t->refill(moves, (uint64_t) std::clamp(batch, (double) (64ull << 20), (double) (256ull << 20)), paced,
                       err))
            return false;
    }
    return true;
}

}   // namespace lamina::program
