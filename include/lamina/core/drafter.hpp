// include/lamina/core/drafter.hpp - a drafter of Flash-Next's path's verify windows, as the decode round, the serve
// loop and the generate mode drive it: the MTP draft layer (mtp.hpp) or a DFlash2 block drafter (dflash.hpp).
#pragma once

#include "lamina/kernels/sampler.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace lamina::core {

class Drafter {
public:
    /// A draft round: the window at cell `p` (`tokens` its picks: row t's is the token at p + t + 1), its last
    /// accepted row `a`, the chain's limit (0: as many as the drafter makes) and the probability a kept draft needs;
    /// `lookup`: the next window's drafts are prompt lookup's, and the drafter keeps up with the accepted rows alone
    struct Round {
        const int32_t* tokens = nullptr;
        int64_t p = 0;
        int a = 0;
        int max_drafts = 0;
        float min_p = 0.0f;
        bool lookup = false;
    };

    Drafter() = default;
    virtual ~Drafter() = default;
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    /// A request's prompt, `ids` [0, n), of which the cells [0, reused) come from the prompt cache
    virtual void set_prompt(const int64_t* ids, int64_t reused, int64_t n) = 0;
    /// The request's sampling (the drafts a sampled request keeps)
    virtual void set_sampling(const lamina::kernels::SamplerParams& sp) = 0;
    /// Round `r`: the accepted rows taken in, then the next window's drafts into `drafts` (their probabilities into
    /// `probs`, if given); the drafts kept, -1 with `err`
    virtual int draft(const Round& r, int32_t* drafts, float* probs, std::string& err) = 0;
    /// A prompt window's T cells from `p` taken in (`tokens` as a round's), no draft: the prompt's own tokens come next
    virtual bool catch_up(const int32_t* tokens, int64_t p, int T, std::string& err) = 0;
    /// Every graph a round, a catch-up or a chain step launches, captured now rather than at its first use
    virtual bool capture_all(std::string& err) = 0;
    /// What it holds on its GPU
    virtual uint64_t vram_bytes() const = 0;

    /// Called with each draft as soon as it is known (j = 0.., whether it is kept): the next window's PLE rows start
    /// there.
    std::function<void(int j, int32_t token, bool kept)> on_draft;

    double ms_draft = 0;
    int64_t rounds = 0;
};

}   // namespace lamina::core
