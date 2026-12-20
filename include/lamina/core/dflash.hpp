// include/lamina/core/dflash.hpp - a DFlash2 block drafter on the GPU: RadixArk's for Qwen4-35B-A3B (llama.cpp's
// dflash-*.gguf, architecture dflash with a selector).
//
// Its layers read the trunk's attention inputs (a layer's input after the hyper-connections' mix) at a few of the
// trunk's layers (target_layers): their concatenation, projected (fc) and normed, gives each of its layers the K and V
// of every position the trunk has kept (the context).  A round drafts a block: the next token, known (the anchor),
// then mask tokens, through layers of a two-tap dynamic convolution before and after a causal attention (over the
// block and the context's last `window` positions) and the same around a SwiGLU FFN; the trunk's head scores the
// block's rows after the anchor, and a selector walks their likeliest tokens (kernels/dflash.hpp) by each one's
// transition from the token before it.  llama.cpp's graph and walk are the reference.
//
// The context's K and V live in a ring of kRing positions a layer.  A window's accepted rows go in once it is
// committed, from the rows the verifier wrote of them (tap_rows); a prompt's last `window` positions from the rows the
// batched prompt path wrote (prompt_taps, inject_prompt), the rest of its tail through the feed windows (catch_up).
// Positions [lo_, hi_) hold the conversation's: a request keeps those its prompt shares with them, and a parked
// conversation the prompt cache brings back brings none (the drafter's ring is no part of its state).  Its drafts
// only shape the windows: the verify window decides every token.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/drafter.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/dflash.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace lamina::core {

class NativeEmbed;
class NativeHead;

/// What the batched prompt path writes for the drafter (lamina/prefill/prefill.hpp): the attention inputs of the
/// trunk's `layers` at positions [first, first + cap), FP16, position p's at rows + ((p - first) * n + k) * n_embd for
/// its k-th layer (n = layers' count)
struct DFlashPromptTaps {
    std::vector<int64_t> layers;
    uint16_t* rows = nullptr;
    int64_t first = 0, cap = 0;
    /// The tap of trunk layer `l` (its index in `layers`), -1 where it is none
    int tap_of(int64_t l) const {
        for (size_t k = 0; k < layers.size(); ++k)
            if (layers[k] == l) return (int) k;
        return -1;
    }
};

class DFlashDrafter final : public Drafter {
public:
    /// The ring's positions a layer: twice the drafter's window, so a turn that goes back into the last answer (a
    /// template that drops its thinking) still finds the window before it
    static constexpr int64_t kRing = 4096;

    DFlashDrafter() = default;
    ~DFlashDrafter() override = default;

    /// Loads the drafter at `path` for the trunk of geometry `g` (its widths, layers and vocabulary checked against the
    /// file's), its blocks `spec` rows at most (the anchor and spec - 1 drafts), and allocates its ring and buffers for
    /// windows of up to `max_t` rows.  On the current GPU, before the expert cache is sized.
    bool load(const std::string& path, const ModelGeometry& g, int spec, int max_t, std::string& err);
    /// The trunk's embedding and its head, whole on this GPU (the selector scores every token)
    bool bind(const NativeEmbed& embed, const NativeHead& head, std::string& err);

    /// The trunk layers whose attention inputs it reads, and where a verify window writes them: row t's k-th at
    /// tap_rows() + (t * taps + k) * n_embd, for up to max_t rows (Verifier::set_taps)
    const std::vector<int64_t>& tap_layers() const { return taps_; }
    float* tap_rows() const { return feat_; }
    /// The batched prompt path's rows for this request's prompt (after set_prompt)
    const DFlashPromptTaps& prompt_taps() const { return ptaps_; }
    /// The prompt's positions the batched prompt path has written, up to `end`, taken in
    bool inject_prompt(int64_t end, std::string& err);

    void set_prompt(const int64_t* ids, int64_t reused, int64_t n) override;
    /// Greedy drafts in every request: a sampled request's are kept by their probability, as a greedy one's
    void set_sampling(const lamina::kernels::SamplerParams&) override {}
    int draft(const Round& r, int32_t* drafts, float* probs, std::string& err) override;
    bool catch_up(const int32_t* tokens, int64_t p, int T, std::string& err) override;
    bool capture_all(std::string& err) override;

    uint64_t vram_bytes() const override { return vram_; }
    int block_rows() const { return R_; }

private:
    /// A projection: its ggml type and blocks
    struct Proj {
        int type = -1;
        const void* w = nullptr;
    };
    struct Layer {
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const float *attn_base = nullptr, *ffn_base = nullptr;   // the convolutions' fixed taps
        Proj attn_conv, ffn_conv, q, k, v, o, gate, up, down;
        uint16_t *ring_k = nullptr, *ring_v = nullptr;   // FP16 [kRing][n_head_kv][head_dim]
    };
    /// load's steps: the file's numbers and tensors, the weights into VRAM, the buffers
    bool read_file(const std::string& path, const ModelGeometry& g, std::string& err);
    bool make_buffers(int max_t, std::string& err);
    /// T rows of feat_ into the ring at args.inject (the fc, its norm, each layer's K and V)
    void record_inject(int T, cudaStream_t cs);
    /// The block's forward from args.n, the head, the candidates and the walk into the mapped drafts
    bool record_block(cudaStream_t cs, std::string& err);
    /// x's q8_1 image in xq_ (and with 2+ rows its interleaved copy in xil_)
    void quantize(const float* x, int64_t n_in, int cols, cudaStream_t cs) const;
    /// y = p x for the rows quantize wrote
    void mm(const Proj& p, float* y, int64_t n_in, int64_t n_out, int cols, cudaStream_t cs) const;
    struct Product {
        const Proj* p;
        float* y;
        int64_t n_out;
    };
    /// mm of several matrices over the same rows: Q8_0 ones of 2+ rows in one launch
    void mm_jobs(std::initializer_list<Product> jobs, int64_t n_in, int cols, cudaStream_t cs) const;
    /// mm on the tensor cores where native_mma_q8_0 takes the matrix (Q8_0 rows of a width it tiles, 2+ rows)
    void mm_wide(const Proj& p, float* y, int64_t n_in, int64_t n_out, int cols, cudaStream_t cs) const;
    bool capture_round(int T, std::string& err);
    bool capture_inject(int T, std::string& err);
    bool capture_prompt(int T, std::string& err);
    /// The ring's positions [p, p + T) written
    void wrote(int64_t p, int64_t T);
    bool launch(GraphExec& g, const char* what, std::string& err);

    // the file's
    int64_t N_ = 0, FF_ = 0, NH_ = 0, NKV_ = 0, block_ = 0, taps_k_ = 0, group_ = 0, window_ = 0, n_vocab_ = 0;
    int32_t mask_ = 0;
    float eps_ = 0.0f, theta_scale_ = 0.0f, logit_scale_ = 1.0f;
    std::vector<int64_t> taps_;
    std::vector<Layer> layers_;
    Proj fc_, sel_hidden_;
    const float *enc_norm_ = nullptr, *out_norm_ = nullptr;
    int table_type_ = -1;
    const void *pred_ = nullptr, *succ_ = nullptr;
    // the trunk's
    const NativeEmbed* embed_ = nullptr;
    const NativeHead* head_ = nullptr;
    int R_ = 0, max_t_ = 0;   // the block's rows, a window's
    uint64_t vram_ = 0;

    DeviceBuffer weights_, ring_, arena_;
    float *feat_ = nullptr, *g_ = nullptr, *gn_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *x_ = nullptr, *h_ = nullptr, *hc_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *att_ = nullptr, *o_ = nullptr, *gt_ = nullptr, *up_ = nullptr, *logits_ = nullptr, *gate_ = nullptr;
    float* cand_v_ = nullptr;
    int32_t *cand_ = nullptr, *tok_ = nullptr;
    uint16_t *blk_k_ = nullptr, *blk_v_ = nullptr, *rows16_ = nullptr;
    uint8_t* xq_ = nullptr;
    uint8_t* xil_ = nullptr;   ///< xq_'s interleaved copy, for products of 2+ rows
    void *attn_scratch_ = nullptr, *top_scratch_ = nullptr;
    lamina::kernels::DFlashArgs* args_ = nullptr;
    DFlashPromptTaps ptaps_;

    Stream cs_;
    struct Io {
        Mapped<lamina::kernels::DFlashArgs> args;
        Mapped<int32_t> drafts;
        Mapped<float> probs;
    } io_;
    GraphExec round_exec_[lamina::kernels::kVerifyMaxT + 1];    // a round's of T accepted rows, 1..max_t
    GraphExec inject_exec_[lamina::kernels::kVerifyMaxT + 1];   // a catch-up's of T rows
    GraphExec prompt_exec_[lamina::kernels::kVerifyMaxT + 1];   // T prompt rows'

    // the ring's positions of this conversation, [lo_, hi_), and its tokens from position 0 on (a request keeps the
    // positions its prompt shares)
    int64_t lo_ = 0, hi_ = 0;
    std::vector<int32_t> ctx_;
};

}   // namespace lamina::core
