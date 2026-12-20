// include/lamina/kernels/dflash.hpp - the DFlash2 block drafter's own kernels (core/dflash.hpp): its two-tap dynamic
// convolutions, its heads' norm and rotation, the block's attention over the context's last positions, each row's
// likeliest tokens under the head and the selector's walk over them.  llama.cpp's DFlash2 graph
// (src/models/dflash.cpp, dflash2.cpp) and its walk (common/speculative.cpp) are the reference.  Every function
// launches on the stream it is given and none waits, so a graph captures them; what the host changes between
// launches (the positions, the anchor) the kernels read from a DFlashArgs in device memory.  Arguments a kernel cannot
// take throw std::invalid_argument before anything is launched.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {

inline constexpr int kDFlashHeadDim = 128;   ///< the attention's head width
inline constexpr int kDFlashTopK = 16;       ///< the selector's candidates a position
inline constexpr int kDFlashRank = 256;      ///< the selector's rank
inline constexpr int kDFlashMaxLayers = 8;   ///< the layers one dflash_kv_store launch writes at most
inline constexpr int kDFlashMaxRows = 8;     ///< the block's rows dflash_attention takes at most

/// What a round's launches read: the block's first position (its anchor's), the first context position its rows may
/// see (the ring's valid ones start there), the first injected row's position, the first prompt row the injection
/// reads (dflash_rows_from_f16) and the anchor token
struct DFlashArgs {
    int32_t n = 0;
    int32_t lo = 0;
    int32_t inject = 0;
    int32_t row0 = 0;
    int32_t anchor = 0;
};
inline constexpr int kDFlashArgsWords = (int) (sizeof(DFlashArgs) / 4);

/// The two-tap dynamic convolution of one side of a layer's half (side 0 its input, 1 its output) over a block of
/// `rows` rows of n values: out[t][h] = sum over taps k < min(taps, rows) with k <= t of
/// (dyn[t][h / group + (n / group) (k + taps side)] + base[h + n (k + taps side)]) x[t - k][h], dyn's rows
/// 2 taps n / group wide; `add`: added to out's values.  x and out apart.
void dflash_conv(const float* x, const float* dyn, const float* base, int side, int taps, int group, int rows, int n,
                 float* out, bool add, void* stream);

/// The queries' RMS norm (each head's kDFlashHeadDim values times gamma) and rotation in place: `rows` rows of `heads`
/// heads, row r at position *pos + r, NeoX's pairs (i, i + 64) at the angle position theta_scale^i
void dflash_q_norm_rope(float* q, int rows, int heads, const float* gamma, float eps, const int32_t* pos,
                        float theta_scale, void* stream);

/// Each layer's K/V rows as dflash_kv_store writes them: K normed by its k_norm and rotated, V as computed, FP16,
/// [slot][heads_kv][kDFlashHeadDim]
struct DFlashKv {
    const float* k_norm[kDFlashMaxLayers] = {};
    uint16_t* k[kDFlashMaxLayers] = {};
    uint16_t* v[kDFlashMaxLayers] = {};
};
/// `rows` rows of K and V of each of `layers` layers (k and v [layer][row][heads_kv][kDFlashHeadDim] floats) into
/// their slots: row r at position *pos + r, its slot (*pos + r) % cap (cap 0: r)
void dflash_kv_store(const float* k, const float* v, int layers, int rows, int heads_kv, const DFlashKv& kv, float eps,
                     const int32_t* pos, int cap, float theta_scale, void* stream);

/// The block's causal attention: `rows` queries of `heads` heads (q [row][head][kDFlashHeadDim], rotated) at
/// positions args->n + r, each over the context's positions p in [max(args->lo, n + r - window + 1), n) - K and V at
/// slot p % cap of ring_k / ring_v - and the block's rows 0..r (blk_k / blk_v); a head h reads K/V head
/// h / (heads / heads_kv); rows at most kDFlashMaxRows.  `scratch` dflash_attention_scratch_bytes; out
/// [row][head][kDFlashHeadDim].
void dflash_attention(const float* q, const uint16_t* ring_k, const uint16_t* ring_v, const uint16_t* blk_k,
                      const uint16_t* blk_v, const DFlashArgs* args, int rows, int heads, int heads_kv, int cap,
                      int window, float scale, void* scratch, float* out, void* stream);
size_t dflash_attention_scratch_bytes(int rows, int heads, int window);

/// Each of `rows` rows' kDFlashTopK largest of n_vocab logits (in no order): ids [row][kDFlashTopK] and their
/// values, through `scratch` (dflash_top_k_scratch_bytes)
void dflash_top_k(const float* logits, int rows, int n_vocab, void* scratch, int32_t* ids, float* vals, void* stream);
size_t dflash_top_k_scratch_bytes(int rows, int n_vocab);

/// The selector's walk over `steps` positions: step s scores its kDFlashTopK candidates (cand, cand_logit:
/// dflash_top_k's of row s) by succ[c] . (pred[prev] * gate[s]) + logit_scale * logit, prev the anchor at step 0
/// and the step before's pick after it; drafts[s] the best (the first of equals) and probs[s] its share of the scores'
/// softmax.  pred and succ: ggml blocks of `table_type`, a token's kDFlashRank values a row (n_vocab rows: a
/// candidate outside them, a row of non-finite logits', scores nothing); gate [step][kDFlashRank].
void dflash_walk(int table_type, const void* pred, const void* succ, const float* gate, const int32_t* cand,
                 const float* cand_logit, const DFlashArgs* args, int steps, int n_vocab, float logit_scale,
                 int32_t* drafts, float* probs, void* stream);
/// Whether dflash_walk reads tables of ggml type `type`
bool dflash_walk_supported(int type) noexcept;

/// `rows` rows of `width` FP16 values from row args->row0 of `src` into dst as floats
void dflash_rows_from_f16(const uint16_t* src, const DFlashArgs* args, int64_t width, int rows, float* dst,
                          void* stream);

}   // namespace lamina::kernels
