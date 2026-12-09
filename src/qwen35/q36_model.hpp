// src/qwen35/q36_model.hpp - the qwen35 path's model as it holds it (Model: Qwen3.6-35B-A3B's and Qwen3.8-27B's
// layers, their matrices on their stage's GPU, the routed experts' blobs, the MTP block, the LoRA adapters' pairs),
// the VRAM a card keeps free, and the loading's declarations (q36_load.cpp).
#pragma once

#include "q36_types.hpp"

#include "lamina/artifact/chat_tokens.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace lamina::qwen35 {

namespace K = lamina::kernels;

// The VRAM a card keeps free once its experts are placed, and a loan.  The server's image encoder, which runs in this
// process, may hold no VRAM of its own between pictures and borrow for each new one (the serve protocol's LEND); it
// says so before the engine loads (lamina::core::gpu_loan_ask).  This engine has no cache to lend from.  In the
// hybrid mode the loan is the prompt path's two staging buffers, idle between prompts (place_experts).  Else it is of
// the VRAM left free, and where the placement has a choice (a layer split's layers, the prompt chunk's size) the
// card keeps the loan and kLoanFree (what the encoder takes beside it: its kernels' images, MMQ's buffers) free
// past the reserve: the reserve itself is not the loan's, as the engine's later allocations come out of it (the
// 27B's split: 100 MiB in its first request).
constexpr size_t kVramReserve = (size_t) 768 << 20;
constexpr size_t kLoanFree = (size_t) 64 << 20;
/// The context without a --max-context, and --max-context auto's steps (plan_stages)
constexpr int kCtxDefault = 32768, kCtxStep = 4096;
/// What `dev` keeps free for the loan asked of it (0: none asked).
size_t loan_keep(int dev);
/// The reserve `dev` keeps: its card's reserve= (--stage-reserve-mib), else kVramReserve and, on a card the desktop or
/// another graphics program draws on (or where NVML cannot say), the desktop's share of the engine's default reserves
/// (core::kReserveDesktop - kReserveHeadless: 836 MiB)
size_t vram_reserve(int dev);
/// --stage-reserve-mib: `dev`'s reserve= in bytes
void set_vram_reserve(int dev, size_t bytes);
/// What the reserve of `dev` keeps past kVramReserve, the amount the placement's own rules assume (negative: a
/// reserve= under it)
inline int64_t reserve_past(int dev) { return (int64_t) vram_reserve(dev) - (int64_t) kVramReserve; }

// ------------------------------------------------------------------------------------------------ the model
/// LoRA adapters (--lora, --lora-scaled: llama.cpp's GGUF adapters; q36_lora.cuh's kernels).  One adapter's pair at one
/// product: A [rank][n_in] and B [n_out][rank] on the product's GPU, the rank padded to a multiple of q36lora::kGroup
/// with zeros; F16 (the file's F16 and Q8_0 pairs) or F32 (its F32 and BF16 ones).
struct LoraSeg {
    int adapter = 0;
    int rank = 0;
    float rank_true = 0.f;
    bool f32 = false;
    void* a = nullptr;
    void* b = nullptr;
};
/// the adapters' pairs at one product
struct LoraMat {
    std::vector<LoraSeg> segs;
};
/// a loaded adapter
struct LoraAdapter {
    std::string path, task_name, prompt_prefix;
    float alpha = 0.f;   // adapter.lora.alpha (0: none, a pair's scale is the adapter's as given)
    int pairs = 0, rank_min = 0, rank_max = 0;
    uint64_t bytes = 0;   // on the GPUs
};

struct Mat : lamina::core::Mat {
    const LoraMat* lora = nullptr;   // the adapters' pairs for this product (null: none)
};

struct Layer {
    bool attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr,
                *ssm_norm = nullptr;
    const LoraMat *lora_alpha = nullptr, *lora_beta = nullptr;   // the adapters' pairs for the
                                                                 // F32 alpha / beta products
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    Mat ffn_gate, ffn_up, ffn_down;       // the dense FFN of a qwen35 layer (no router, no experts)
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kWeightPad zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors in the mapped file, until place_experts has built the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;   // hybrid mode: every expert's blob in host memory, `stride` apart
    int n_slots = 0;             // hybrid mode: the experts resident in VRAM
};

struct Model {
    /// its weights on each GPU (the dense ones, the experts' blocks, the adapters' pairs) in one range: the first
    /// member, the last to go
    lamina::core::WeightArena weights;
    lamina::core::ModelGeometry g;
    bool moe = true;                           // qwen35moe: the routed and shared experts; qwen35: a dense FFN
    std::shared_ptr<lamina::GgufModel> file;   // mapped until the experts are placed (after the engine's buffers)
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    bool kv_q8 = false;                        // --kv q8_0: K and V in q8_0 rows (kKvQ8Row), else FP16
    /// A KV head's cell of K or V, in bytes
    size_t kv_row() const { return kv_q8 ? (size_t) kKvQ8Row : (size_t) g.head_dim * sizeof(__half); }
    // the GGUF-native MTP block (blk.<n_layers>, drafting with --drafts-per-step): eh_proj over [enorm(e) | hnorm(h)],
    // then an attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    std::vector<int64_t> end_ids;       // the tokens an answer ends with (GgufFile::end_ids)
    lamina::ChatTokens chat;            // the chat grammar's tokens: the checkpoints' turns, the pictures' pads
    std::vector<int32_t> special_ids;   // the control and user-defined tokens, ascending (the draft head's tail)
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    std::vector<LoraAdapter> loras;   // --lora's files, in their order (a request's scales are in it too)
    std::deque<LoraMat> lora_mats;    // the products' pairs (Mat::lora points here)
    const uint8_t* embd = nullptr;
    const uint8_t* embd_mtp = nullptr;   // the MTP block's: embd, or its copy on the last stage's GPU
    int embd_type = -1;
    size_t embd_row = 0;
    int64_t embd_rows = 0;
    // the layer split (--second-gpu): stage s runs the layers below stage_end[s] (from stage_end[s - 1]) on GPU
    // stage_dev[s]; the embedding is on the first stage's GPU,
    // the output norm, the head and the MTP block on the last's
    std::vector<int> stage_dev;
    std::vector<size_t> stage_end;
    int dev_of(int64_t l) const {
        for (size_t i = 0; i < stage_end.size(); ++i)
            if ((size_t) l < stage_end[i]) return stage_dev[i];
        return stage_dev.back();   // the MTP block (index n_layers)
    }
};

/// --lora / --lora-scaled: a file and its scale at the start
struct LoraSpec {
    std::string path;
    float scale = 1.f;
};

/// The model's file at `path` into `m`: its checks (lamina check's), the layer split over `devs` (`split`: its
/// layer counts; the plan for a `ctx`-cell context and `chunk`-token prompt chunks; `ctx_auto`: `ctx` becomes the
/// trained context, or the longest the GPUs hold), the dense tensors on their stage's GPU, the routed experts mapped
/// until place_experts; then the adapters (`lora_specs`).  False, with the reason in `err`.
bool load(const std::string& path, Model& m, std::string& err, bool want_mtp, const std::vector<int>& devs,
          const std::vector<int>& split, int& ctx, bool ctx_auto, int chunk, const std::vector<LoraSpec>& lora_specs);

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
void expert_blob(const Layer& L, int64_t e, uint8_t* dst);

}   // namespace lamina::qwen35
