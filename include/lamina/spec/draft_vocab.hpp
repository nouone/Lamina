// include/lamina/spec/draft_vocab.hpp - the draft head's vocabulary (--draft-vocab): the tokens an MTP block's drafts
// pick among, for the engine paths whose draft head reads the model's own head (qwen35, nemochonk).  Header-only and
// GPU-free.
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

namespace lamina::spec {

/// The head's first `n` rows (the lowest token ids are the most frequent ones) and the special tokens past them (the
/// chat's turns, thinking and tool-call tags, which an agent's answers write: `tail`, their rows gathered), while the
/// text's last kWideSpan tokens hold no more than `outside_max` outside them; else (a text in another script: Korean
/// holds about half its tokens past 98,304 in Qwen's vocabulary), and with n 0, the whole vocabulary.  A draft only
/// proposes: the verify window decides, so a token outside the subset is a rejected draft and nothing else - the
/// answer is the plain answer whatever the head drafts over.
struct DraftVocab {
    static constexpr int kWideSpan = 32;   // (the bits of `recent`)
    int n = 0;                             ///< the head's first rows (0: the whole vocabulary)
    std::vector<int32_t> tail;             ///< the special tokens past them, ascending
    int outside_max = 0;                   ///< the last tokens outside the subset it drafts over still
    uint32_t recent = 0;                   ///< the text's last tokens, a bit each (the last the lowest): 1 outside

    /// The first `first` rows of a vocabulary of n_vocab (0, or n_vocab and more: the whole) and the special tokens
    /// `special` (any order) past them
    void set(int64_t first, int64_t n_vocab, const std::vector<int32_t>& special) {
        n = first > 0 && first < n_vocab ? (int) first : 0;
        tail.clear();
        recent = 0;
        if (n == 0) return;
        for (const int32_t t : special)
            if (t >= n && t < n_vocab) tail.push_back(t);
        std::sort(tail.begin(), tail.end());
        tail.erase(std::unique(tail.begin(), tail.end()), tail.end());
    }
    bool contains(int32_t t) const { return n <= 0 || t < n || std::binary_search(tail.begin(), tail.end(), t); }
    /// Token t joins the text
    void note(int32_t t) { recent = recent << 1 | (contains(t) ? 0u : 1u); }
    /// The text, from its last kWideSpan tokens
    void note_text(const std::vector<int32_t>& text) {
        recent = 0;
        for (size_t i = text.size() > (size_t) kWideSpan ? text.size() - kWideSpan : 0; i < text.size(); ++i)
            note(text[i]);
    }
    /// Whether the drafts pick among the whole vocabulary now
    bool wide() const { return n <= 0 || std::popcount(recent) > outside_max; }
};

}   // namespace lamina::spec
