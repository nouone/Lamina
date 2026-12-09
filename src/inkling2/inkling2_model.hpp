// src/inkling2/inkling2_model.hpp - Inkling 2's model as the engine path holds it (Model: each layer's weights on its
// card, the experts in slots on the card or in RAM, a layer split's card, the ranking) and the drafter's (Spark), with
// the sizes the loading and the engine share (a visit's cells, the window rings, the checkpoints' marks); the
// loading's declarations (inkling2_load.cpp).
#pragma once

#include "inkling2_marks.hpp"
#include "inkling2_types.hpp"

#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/inkling2/geometry.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/nvfp4_gemm.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace lamina::inkling2 {

namespace K = lamina::kernels;
namespace C = lamina::kernels::cpu;
using ik::kMaxT;

/// A full visit's K or V in one lot: the addresses of a window of the context's positions (the whole context where no
/// other card takes the older cells) and the memory mapped into it, in chunks named by their place in the whole
/// context.  The kernels index a cell by its position from `ptr`: the window's first address less what lies before
/// the window.
struct CellRange {
    lamina::core::VmmRange vm;
    int64_t base = 0;   // the context's chunks before the window
    uint8_t* ptr() const { return vm.base() - (size_t) base * (size_t) lamina::core::vmm_granularity(); }
    int64_t span() const { return vm.chunks(); }
    int64_t chunks() const { return base + vm.chunks(); }   // the chunk past the window's last
    bool mapped(int64_t i) const { return vm.mapped(i - base); }
    int64_t mapped_count() const { return vm.mapped_count(); }
    /// (the chunks are the window's: false where they are not, nothing mapped)
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take) {
        return lo >= base && hi <= chunks() && vm.map_range(lo - base, hi - base, take);
    }
    lamina::core::VmmChunk unmap(int64_t i) { return i >= base && i < chunks() ? vm.unmap(i - base) : 0; }
};

constexpr int64_t kGrow = 4096;            // cells a full visit's storage grows by
constexpr int64_t kContextFloor = 32768;   // a context not set is what fits, not under this
constexpr int kRingSub = ik::kTcCells;     // a window visit's ring: a multiple of an attention tile's cells
constexpr int32_t kFar = 1 << 30;          // a row's position as a card sees it: every cell there is before it
constexpr float kSparkWhole = 0.35f;       // the drafter's head in one product from this share of
                                           // blocks whose first draft goes on (the two products'
                                           // 0.5 + 0.7 p ms against one's 0.76: even at 0.37)
/// A window visit's ring: its window and a forward's rows, in whole tiles
int64_t ring_cells(const Geometry& g);
// The checkpoints a prompt chunk takes inside it at most, and the device buffers of a window visit's ring their parts
// go out through (Engine::MarkBufs)
constexpr int kMaxMarks = 4, kMarkRings = 2;
/// Those buffers' bytes on a card: the rings', then each mark's of a visit's convolution states
uint64_t mark_bytes(const Geometry& g, bool q8);

// ------------------------------------------------------------------------------------------------ the model
using lamina::kWeightPad;   // zero bytes after each weight: a kernel may read past a short last row
static_assert(ik::kGroupTile == K::kNvfp4GemmEntries, "a chunk's grouping on the card writes nvfp4_gemm's tiles");
static_assert(C::MAXT >= kMaxT, "the CPU's jobs hold a decode forward's rows");

using lamina::core::Mat;

struct Layer {
    int il = 0;
    bool full = false, looped = false, first = false;   // first: its block's first layer
    int nq = 0;                                         // the attention mix's queries: 0 (the first layer:
                                                        // no mix), 1 (a window layer), 3 (a full one)
    int ext = 0;                                        // distances its bias table has
    Mat wq, wk, wv, wrel, wgate, wo;
    const float *sink = nullptr, *k_dyn = nullptr, *v_dyn = nullptr;
    const float *q_scale = nullptr, *rel_scale = nullptr, *rel_table = nullptr;
    const float *k_conv = nullptr, *v_conv = nullptr, *a_conv = nullptr, *f_conv = nullptr;
    const float* norm[3] = {};   // the attention inputs' norm weights: q, k, v (a window layer: one for the three)
    const float *attn_query = nullptr, *ffn_query = nullptr, *ffn_norm = nullptr;
    // the loop: the messages' queries [4][N] (q, k, v, ffn) and each one's gate
    const float* msg_query = nullptr;
    const float *cD[4] = {}, *cG[4] = {}, *cF[4] = {};
    // the MoE
    const float *router = nullptr, *route_bias = nullptr;
    K::NativeExpertLayout gl;
    const float *gu_scale = nullptr, *d_scale = nullptr;   // [n_expert]: the scales of an
                                                           // expert's rows' products, or none
    size_t stride = 0;                                     // a blob's bytes in a slot: a
                                                           // multiple of both formats' blocks
    uint8_t* slots = nullptr;                              // device: the slots, an expert's blob each
    int n_slots = 0;                                       // those filled at the load: every expert's,
                                                           // or (Model::in_ram) the ones in VRAM alone
    int32_t* slot_of = nullptr;                            // device [n_expert]: its slot or -1
    // The layer's experts in the ranking's order, and an expert's place in it: where the card holds them all, each
    // expert's own number, its slot.  With experts in RAM the first n_slots of the order are in VRAM alone, in the
    // slots of their places; the others' blobs are in RAM (blob_h, in the order's order) and the engine says which
    // of them the card has and where (Engine::slot_at).  fmt: the layer as the CPU pool computes it; slot_vm: the
    // slots' addresses, mapped as far as slots are in use.
    std::vector<int32_t> order, slot_at;
    std::vector<const uint8_t*> blob_h;
    C::NativeFmt fmt;
    std::unique_ptr<lamina::core::VmmRange> slot_vm;
};

/// The chunks a layer's first n slots take of its range (with the bytes a kernel may read past the last)
int64_t slot_chunks(const Layer& L, int n);

/// The experts' RAM arena where the driver would not pin it in one piece (a process's pinning limit, WSL2's small
/// budget): page-aligned memory pinned in pieces as far as the driver allows (cudaHostRegister: a piece's uploads
/// overlap the GPU's work, a pageable one's wait), the rest locked resident; given back at its end.  A piece is whole
/// layers, 256 MiB or more: a copy may not span two registrations, and the uploads copy within a layer.
struct ArenaPages {
    uint8_t* base = nullptr;
    uint64_t bytes = 0, pinned = 0, locked = 0;
    std::vector<uint8_t*> pieces;
    ArenaPages() = default;
    ArenaPages(const ArenaPages&) = delete;
    ArenaPages& operator=(const ArenaPages&) = delete;
    ~ArenaPages();
    /// The layers' bytes in their order, at most `pin_most` pinned: false when the system has no such memory
    bool make(const std::vector<uint64_t>& layer_bytes, uint64_t pin_most);
};

struct Model : MessageTokens {   // (the message tokens: inkling2_marks.hpp)
    /// its weights on each GPU (the dense ones, the experts each in their own number's slot) in one range: the first
    /// member, the last to go
    lamina::core::WeightArena weights;
    Geometry g;
    std::vector<Layer> layers;
    // the embedding table in host memory, as the file has it
    std::unique_ptr<uint8_t[]> embd;
    int embd_type = -1;
    size_t embd_row = 0;
    std::vector<float> tok_norm;
    const float *out_norm = nullptr, *out_query = nullptr;
    Mat head;
    int32_t eos = -1;
    int32_t image_pad = -1;                                    // the token the chat template writes for a
                                                               // picture's rows (after <|content_image|>), or -1
    int64_t trained_ctx = lamina::inkling2::kTrainedContext;   // context_length (the model's where the file says none)
    // A card smaller than the model and the context asked of it: the experts are in RAM (`arena`, but the ranking's
    // first `n_fixed`, which RAM had no room for: VRAM alone holds those), and the card has the ones used most, as
    // many as its VRAM holds beside the cells - fewer as the context grows (Engine: experts in RAM).  The CPU
    // computes the others where a token routes them (a decode forward's: the RAM experts' card where there is one).
    bool in_ram = false;
    std::vector<std::pair<int32_t, int32_t>> ranked;   // every (layer, expert), the most used first
    int64_t n_fixed = 0;
    uint8_t* arena = nullptr;
    std::unique_ptr<ArenaPages> arena_pages;   // (where the driver did not pin it in one piece)
    uint64_t arena_bytes = 0;
    uint64_t expert_cap = 0;      // --expert-cache: the experts' VRAM at most (0: no limit)
    bool ranking_given = false;   // the ranking is a profile given (--expert-profile), not the built-in one
    // A layer split: the layers [sat_lo, sat_hi] - their weights, and in the engine their visits' cells and states -
    // are on card sat_dev (-1: none).  The loop is whole among them or not at all, the first and the last layer are
    // this card's: a forward crosses there once and back once.  In a split that ends with the loop this card may run
    // the loop's last sat_back applications (the split's card the others), with the weights of the layers they are a
    // second time (twin): the forward comes back to it there.
    int sat_dev = -1, sat_lo = 0, sat_hi = -1;
    int64_t sat_back = 0;
    uint64_t sat_reserve = 0;   // (the loader's own split: the VRAM its card leaves free)
    /// What the split moved off this card, and what --layer-split-back puts back on it a second time: a chunk's rows
    /// are sized against the VRAM the weights leave, and a twin copy is VRAM the cells do not get
    uint64_t sat_bytes = 0, twin_bytes = 0;
    std::vector<Layer> twin;   // [n_layers]: a looped layer's weights on this card, where it runs some of its visits
    bool on_sat(int64_t l) const { return sat_dev >= 0 && l >= sat_lo && l <= sat_hi; }
    /// Visit v runs on the split's card
    bool sat_visit(int64_t v) const {
        const int64_t l = g.visit_layer(v);
        return on_sat(l) && (!g.looped(l) || v < g.first_visit(g.loop_end) - sat_back);
    }
    /// The layer's weights are on this card too: a visit of it runs here though the layer is the split's
    bool twin_layer(int64_t l) const {
        return sat_back > 0 && on_sat(l) && g.looped(l) && (sat_back >= g.core() || l >= g.loop_end - sat_back);
    }
    /// The weights visit v reads: its layer's, or the twin's where it runs here while the layer is the split's
    const Layer& layer_at(int64_t v) const {
        const int64_t l = g.visit_layer(v);
        return on_sat(l) && !sat_visit(v) ? twin[(size_t) l] : layers[(size_t) l];
    }
};

/// What a start asks of the loader beside the file
struct LoadOpts {
    int threads = 8;
    bool file_cache = true;
    size_t reserve = 0;
    uint64_t expert_vram = 0;   // --expert-cache
    std::string profile;        // --expert-profile: the ranking (empty: the one built into the programs)
    int64_t max_ctx = 0;        // --max-context
    bool q8 = false, cache = false, cell_cards = false;
    int prefill = 1024;
    uint64_t ram_reserve = 0;                    // the experts take no RAM below this much available to the system
    int sat_dev = -1, sat_lo = 0, sat_hi = -1;   // --layer-split: the layers [sat_lo, sat_hi] on card sat_dev
    int64_t sat_back = 0;                        // --layer-split-back: the loop's last
                                                 // applications on this card instead
    int split_try = -1;                          // the card the looped layers go to where this
                                                 // one would keep few of the experts, or -1
    std::vector<int> split_cands;                // (or these in turn, the fastest link
                                                 // first: the first that holds its share)
    std::vector<uint64_t> split_reserves;        // each one's VRAM left free
    bool more_cards = false;                     // cell cards past a split's
    uint64_t sat_reserve = 700ull << 20;         // the VRAM a split's card leaves free
};

// ------------------------------------------------------------------------------------------------ the drafter
/// The model's block drafter as its file has it: DSpark (GGUF architecture dflash with a Markov head; unsloth's
/// dspark-*.gguf beside the model).  A few dense layers over a block of rows - the last token and masks - whose
/// attention reads, beside the block, context cells made from the target's own states of every position; then a
/// recurrent head a drafted position.  llama.cpp's src/models/dspark.cpp (graph_inkling2) is the reference.
struct SparkLayer {
    Mat wq, wk, wv, wo, wk_ctx, wv_ctx, gate, up, down;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *ctx_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                *k_ctx_norm = nullptr;
    bool window = false;   // its rows see the last n_swa context cells (else
                           // every one the engine keeps: --dspark-reach)
};
struct Spark {
    lamina::core::WeightArena weights;   // its weights on the GPU, in one range
    int n_layer = 0, N = 0, H = 0, HK = 0, D = 0, F = 0, R = 0, block = 0, n_swa = 0, V = 0;
    float eps = 0, cap = 0;   // (load_spark: the file's, or llama.cpp's defaults)
    double rope_base = 0;
    std::vector<int> taps;   // the target's layer applications whose inputs it reads; the last: the final normed state
    std::vector<SparkLayer> layers;
    std::vector<float> fuse;   // [n_layer + 1][taps]: each layer's weights of the taps, then the head's context's
    const float *out_norm = nullptr, *mask = nullptr, *rnn_norm = nullptr, *joint_w = nullptr, *joint_b = nullptr;
    int mask_rows = 1;                // mask's rows [mask_rows][N]: one for every masked row, or a row each
    const uint16_t* w1 = nullptr;     // [the file's vocabulary][R] bfloat16: a token's row for the head
    std::vector<float> hidden_cols;   // hidden_out's columns [R][N], then its bias
                                      // [N]: the head's product is made of them
    std::vector<float> w2, w2_bias;   // or that product as a file folds it ([V][R], its bias [V]): let go once made
    double gib = 0, load_s = 0;
};

static_assert(lamina::inkling2::kDrafterRows == kMaxT && lamina::inkling2::kDrafterTile == ik::kTcCells,
              "the drafter's rings as geometry.hpp sizes them");

/// The model's file at `path` into `m` as `o` asks (lamina check's checks first; the layer split, the experts' place
/// in VRAM or RAM by the ranking).  False, with the reason in `err`.
bool load(const std::string& path, Model& m, const LoadOpts& o, std::string& err);

/// The drafter of model `m` from `path`: a dspark GGUF in either layout, or the checkpoint's mtp.safetensors
/// (lamina/inkling2/geometry.hpp, the model's block drafter).  False with `err`: not such a file, or not one this
/// path's kernels run.
bool load_spark(const std::string& path, const Model& m, Spark& s, std::string& err);

}   // namespace lamina::inkling2
