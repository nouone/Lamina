// include/lamina/core/split_cards.hpp - an engine's cards in a layer split, for the paths that hold every weight in
// VRAM (Gemma 4, NemoChonk): each stage's Card (its GPU `dev`, stream `st`, event `ev` and buffers), the current one
// the engine itself (its methods read its buffers as their own), the others in `cards`.
#pragma once

#include "lamina/core/device_memory.hpp"
#include "lamina/core/run_owned.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace lamina::core {

/// The cards of an engine `Self` that is its current `Card` (struct Self : Card, SplitCards<Self, Card>)
template <class Self, class Card> struct SplitCards {
    /// each stage's card, the current one's slot empty (its card is the engine's); one GPU: none
    std::vector<Card> cards;
    int cur = 0;
    int n_cards() const { return std::max<int>(1, (int) cards.size()); }
    bool last_card() const { return cur + 1 == n_cards(); }

    /// Card s's state into the engine (the current one's back in its slot), its GPU current
    void use_card(int s) {
        if (s == cur) return;
        Card& here = card();
        std::swap(here, cards[(size_t) cur]);
        std::swap(here, cards[(size_t) s]);
        cur = s;
        LAMINA_CK(cudaSetDevice(here.dev));
    }
    template <class F> void each_card(F f) {
        for (int s = 0; s < n_cards(); ++s) {
            use_card(s);
            f(s);
        }
    }
    /// Every card's stream waited for; false where one failed
    bool sync_cards() {
        bool ok = true;
        each_card([&](int) { ok = soft(cudaStreamSynchronize(card().st)) && ok; });
        return ok;
    }
    /// Each card's free VRAM, its work done first
    std::vector<uint64_t> free_vram() {
        std::vector<uint64_t> out;
        each_card([&](int) {
            size_t fr = 0, tot = 0;
            LAMINA_CK(cudaDeviceSynchronize());
            LAMINA_CK(device_mem_info(&fr, &tot));
            out.push_back(fr);
        });
        return out;
    }
    /// `bytes` of the current card's `src` to card `to`'s `dst`, its stream after them, and they after its earlier
    /// work (its reads of `dst`)
    void hand_off(int to, void* dst, const void* src, size_t bytes) {
        hand_off(to, dst, src, bytes, card().st, card().ev);
    }
    /// The same from `src` as stream `st` of the current card leaves it, `ev` that card's event for it
    void hand_off(int to, void* dst, const void* src, size_t bytes, cudaStream_t st, cudaEvent_t ev) {
        Card& c = cards[(size_t) to];
        LAMINA_CK(cudaEventRecord(c.ev, c.st));
        LAMINA_CK(cudaStreamWaitEvent(st, c.ev, 0));
        LAMINA_CK(cudaMemcpyPeerAsync(dst, c.dev, src, card().dev, bytes, st));
        LAMINA_CK(cudaEventRecord(ev, st));
        LAMINA_CK(cudaStreamWaitEvent(c.st, ev, 0));
    }

private:
    Card& card() { return static_cast<Card&>(static_cast<Self&>(*this)); }
};

}   // namespace lamina::core
