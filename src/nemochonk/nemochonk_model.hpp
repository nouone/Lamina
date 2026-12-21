// src/nemochonk/nemochonk_model.hpp - NemoChonk's model as the engine path holds it (Model): every weight but the
// embedding in VRAM in its GGUF blocks (the matrices for the native MMVQ and llama.cpp's MMQ, F16, BF16 and F32 ones
// for float activations, the norms, the hyper-connections' weights and the router as floats, the routed experts as
// native blobs [up | down]), its layers split over the GPUs, the MTP block that drafts with the last; the embedding in
// pinned RAM the GPU reads (a row a token).  nemochonk_load.cpp reads them from the files.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/layer_split.hpp"
#include "lamina/core/weight_arena.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/nemochonk/geometry.hpp"
#include "lamina/nemochonk/kernel_sizes.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace lamina::nemochonk {

namespace K = lamina::kernels;
using lamina::core::Mat;
using lamina::core::Placement;
using sizes::kMaxT;

/// A layer part's hyper-connections: its read of the streams (weights [hc]), its write back (the output's weights
/// [hc], the streams' mix [hc][hc]: stream i gets sum_k mix[k + hc i] stream k)
struct Hc {
    const float *read = nullptr, *write = nullptr, *mix = nullptr;
};

/// A trunk layer's weights, or the MTP block's attention and MoE (no hyper-connections)
struct Layer {
    bool attn = false;   // its mixer: multi-query attention, else the gated DeltaProduct
    Hc hc_attn, hc_ffn;
    const float* hc_moe = nullptr;   // the routed input's read of the streams before the mixer (MoE layers)
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *pre_exp_norm = nullptr;
    Mat wq, wk, wv, wo;   // the mixer's projections (the DeltaProduct's q, its steps' k and v, its output)
    // attention: the indexer's query (after its layer norm), key (layer-normed) and heads' weights
    Mat iq, ik, iw;
    const float *iq_norm = nullptr, *iq_norm_b = nullptr, *ik_norm = nullptr, *ik_norm_b = nullptr;
    // the gated DeltaProduct: its output gate, decay and betas' projections, its conv, its decay's terms, its norm
    Mat wg, alpha, beta;
    const float *conv = nullptr, *ssm_a = nullptr, *dt_b = nullptr, *ssm_norm = nullptr;
    // FFN: the dense MLP's or the shared expert's up and down (relu^2 between)
    Mat up, down;
    // MoE: the router (F32 [n_expert][n_embd]) and its selection bias, the latent's projections and norm, the experts
    const float *router = nullptr, *probs_b = nullptr, *routed_norm = nullptr;
    Mat latent_down, latent_up;
    K::NativeExpertLayout gl;
    uint8_t* experts = nullptr;   // n_expert blobs, `stride` bytes apart
    size_t stride = 0;
    // placed by use (Model::ranked): the expert at each place, the most used first, the router's rows in that order
    // too, so its picks are places; the first n_slots blobs at `experts`, the others from `rest` on (pinned RAM,
    // mapped)
    std::vector<int32_t> order;   // [n_expert]; empty: the file's order, every blob at `experts`
    int n_slots = 0;
    const uint8_t* rest = nullptr;   // null: one place holds them all
    bool in_ram = false;   // the blobs in pinned RAM mapped for the cards, read across the bus or by the CPU ...
    const uint8_t* experts_h = nullptr;   // ... there, as the host addresses them
    /// its dense matrices (the experts aside); a missing one's d null
    std::array<const Mat*, 14> mats() const {
        return {&wq, &wk, &wv, &wo, &iq, &ik, &iw, &wg, &alpha, &beta, &up, &down, &latent_down, &latent_up};
    }
};

/// The MTP block (llama.cpp's build_mtp): x = eh_proj [rms(embedding(t)) enorm | rms(h) hnorm], h the trunk's normed
/// output of the row before; r = x + attention(rms(x) attn_norm); out = r + moe(rms(r) ffn_norm, routed rms(x)
/// pre_exp_norm, else the same); its normed output rms(out) shnorm reads the model's head, the token after next
struct Mtp {
    Layer L;
    Mat eh_proj;
    const float *enorm = nullptr, *hnorm = nullptr, *shnorm = nullptr;
    bool on() const { return eh_proj.d != nullptr; }
};

/// Where the MTP block comes from: none (no drafts), the model's file, or an MTP head's file
struct MtpSource {
    bool want = false;
    std::string head;     ///< the head's file ("": the model's own block)
    bool asked = false;   ///< drafts asked for (--drafts-per-step, --drafter): kept with experts in RAM too
};

struct Model {
    /// its weights on the GPUs, a range each: the first member, the last to go
    lamina::core::WeightArena weights;
    std::shared_ptr<lamina::GgufModel> file;
    Geometry g;
    std::vector<Layer> layers;   // the trunk's
    Mtp mtp;                     // the MTP block, on the last stage's GPU (where drafts are asked for)
    // token_embd [n_vocab][n_embd] in embd_host (pinned RAM mapped for the GPU; in VRAM where the host does not pin
    // it), a row embd_row bytes
    Mat embd;
    lamina::core::Mapped<uint8_t> embd_host;
    std::deque<lamina::core::Mapped<uint8_t>> ram_experts;   // the experts of the layers that keep them in RAM
    // --expert-profile: every (layer, expert) pair, the most used first; where the cards do not hold the model, each
    // keeps those of its layers' experts (empty: whole layers' experts go to RAM instead)
    std::string profile;
    bool profile_asked = false;   // (named, not the saved one found at the start: one that cannot be read ends the
                                  // load)
    std::vector<std::pair<int32_t, int32_t>> ranked;
    size_t embd_row = 0;
    Mat head;                          // output [n_vocab][n_embd]
    const float* out_norm = nullptr;   // output_norm
    const float* hc_head = nullptr;    // hc_head_read: the head's read of the streams
    std::vector<int32_t> end_ids;      // the tokens an answer ends with
    double gib = 0;                    // the weights' GiB on the GPUs
    int32_t image_pad = -1;            // [IMG]: a picture's cells in a prompt (the server writes one a row)
    bool float_mats = false;           // F16 or BF16 matrices on the products (a chunk's input rounded to them)
    // the layer split: the last stage holds the head and the final norm
    lamina::core::Stages stages;
};

/// The model's file at `path` into `m`, its layers on `where`'s GPUs, the MTP block from `mtp`: false, with the reason
/// in `err` (an MTP block that cannot draft is said, and left out)
bool load(const std::string& path, Model& m, const Placement& where, const MtpSource& mtp, std::string& err);

}   // namespace lamina::nemochonk
