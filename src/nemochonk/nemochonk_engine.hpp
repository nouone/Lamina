// src/nemochonk/nemochonk_engine.hpp - the engine path of NemoChonk (GGUF architecture nemochonk: Mistral 5 Nano
// Preview), a driver of its own built from the engine's kernels and src/nemochonk/nemochonk_kernels.cuh:
//
//   * the model as lamina/nemochonk/geometry.hpp reads it (llama.cpp's src/models/nemochonk.cpp is the reference);
//     every weight but the embedding in VRAM in its GGUF blocks: the products on the native MMVQ (a decode or verify
//     window: q8_1 activations) and on llama.cpp's MMQ (a prompt chunk), F16 and BF16 matrices on float activations
//     (prefill/products.hpp); the routed experts as native blobs [up | down], grouped per expert in a window, sorted by
//     expert for MMQ in a prompt chunk;
//   * a layer split: each GPU its stage's layers, their cells, states and buffers of its own (a Card), the residual
//     streams handed from one to the next by a peer copy; the last holds the head;
//   * T rows at consecutive positions through every layer: the streams read and written by each layer's parts (a
//     pending write applied with the next part's read); the attention layers' K, V and indexer keys in cells by
//     position, a row's queries over its cells, or over the indexer's top-k of them once it sees more; the gated
//     DeltaProduct's conv and recurrent state carried from one forward to the next; the latent experts beside the
//     shared one;
//   * drafts (llama.cpp's MTP speculation): the MTP block reads every row the trunk keeps, token p beside the trunk's
//     normed output of row p - 1, into cells of its own; a step drafts by chaining it from the token after the last
//     kept row, then verifies [token, drafts] in one window, whose DeltaProduct layers leave their state and replay the
//     kept rows into it after;
//   * generate mode: --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] (parity runs against llama.cpp);
//     --serve: lamina's engine protocol with its conversation cache (lamina/program/split_serve.hpp).
// The engine's methods: nemochonk_engine.cu holds those that launch kernels (it alone includes the kernel header),
// nemochonk_engine.cpp the host's; the model and its loading: nemochonk_model.hpp, nemochonk_load.cpp; the command
// line: nemochonk_serve.cpp.
#pragma once

#include "nemochonk_model.hpp"

#include "lamina/artifact/model_family.hpp"
#include "lamina/core/draft_tail.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/split_cards.hpp"
#include "lamina/core/token_stage.hpp"
#include "lamina/kernels/cpu/miss_jobs.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/nemochonk/chat_tags.hpp"
#include "lamina/nemochonk/engine.hpp"
#include "lamina/nemochonk/split.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/prefill/products.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/accept_drafts.hpp"
#include "lamina/spec/draft_vocab.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lamina::nemochonk {

namespace MMQ = lamina::prefill::mmq;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)

/// An attention block's cells on its card: K and V [cap][head_dim], the indexer's keys [cap][idx_dim], all F16
struct AttnCells {
    __half *k = nullptr, *v = nullptr, *ik = nullptr;
};
/// A DeltaProduct layer's state on its card: the recurrence [heads][state][values] and the conv's last rows
/// [ssm_conv - 1][channels]
struct GdpState {
    float *s = nullptr, *conv = nullptr;
};

/// A window's part on a card whose RAM experts the CPU computes: a graph up to the point where the host acts, then
/// what it does there
struct WindowPart {
    enum class Then {
        Go,       ///< nothing: the window's last
        Routed,   ///< mark the stream: the layer's picks and latents are on their way to the host
        Rows,     ///< wait for that mark, then the CPU computes `layer`'s routed rows
    };
    cudaGraphExec_t graph = nullptr;
    Then then = Then::Go;
    const Layer* layer = nullptr;
};

constexpr int kAttnPer = 256;   // a decode block's cells of a row's (k_attn's split)

/// What a forward works with on one GPU: its stream, its rows' buffers ([tmax] rows), its products' and attention's
/// scratch.  One GPU: the engine's own; a layer split: a card a stage (Engine::cards), the one the engine works on
/// swapped into it (use_card).  The last card's alone: the logits and the picks.
struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;   // a layer split: the point a hand-off waits for
    lamina::prefill::Products pr;

    // ---- the rows: the streams [T][hc][n_embd], a part's input and output, the routed input
    float *hs = nullptr, *x = nullptr, *xr = nullptr, *o = nullptr, *o2 = nullptr, *hfin = nullptr;
    // attention: q, k, v, the heads' output; the indexer's query input (layer-normed), query, key and heads' weights
    float *aq = nullptr, *ak = nullptr, *av = nullptr, *att = nullptr, *xln = nullptr, *iq = nullptr, *ikr = nullptr,
          *iw = nullptr;
    // the DeltaProduct: q, the steps' k and v, the output gate, the decay's and betas' inputs, the conv's output, y
    float *gq = nullptr, *gk = nullptr, *gv = nullptr, *gz = nullptr, *ga = nullptr, *gb = nullptr, *gmix = nullptr,
          *gy = nullptr;
    // FFN: the MLP's hidden rows; MoE: the latent, its experts' sum, the router's logits, the entries' rows and weights
    float *fu = nullptr, *lat = nullptr, *lsum = nullptr, *lg_r = nullptr, *erows = nullptr, *ewts = nullptr;
    int32_t* ids = nullptr;
    unsigned long long* grp_ptr = nullptr;
    int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    void* escr = nullptr;   // the grouped experts' scratch
    // a window's routed blobs of a layer whose experts are in RAM, copied here (its groups' cap of the card's widest
    // such layer), and their addresses
    uint8_t* ram_stage = nullptr;
    unsigned long long* staged = nullptr;
    // --ram-experts cpu: a window's picks and latents on their way to the host, the CPU's rows on theirs back (pinned),
    // the mark after the first two, the windows' parts: [verify][the indexer picks][rows]
    int32_t* h_ids = nullptr;
    float *h_lat = nullptr, *h_rows = nullptr;
    cudaEvent_t routed = nullptr;
    std::vector<WindowPart> wparts[2][2][kMaxT + 1];
    // ... of a layer placed by use, the ones in RAM alone: their addresses there and in the stage, how many
    unsigned long long *ram_ptr = nullptr, *ram_at = nullptr;
    int32_t* n_ram = nullptr;
    // the indexer's scores [Engine::score_rows][ctx] and picks [tmax][top_k]; the decode attention's partials
    float* scores = nullptr;
    int32_t* sel = nullptr;
    float *pm = nullptr, *pl = nullptr, *pacc = nullptr;
    int score_blocks = 1;      // k_scores' blocks a row: the context's tiles, a full wave of the card at most
    int32_t* pos0 = nullptr;   // [0] the position, [1..] the tokens
    lamina::core::TokenStage tok_stage;   // their pinned staging
    // the head (the last card's)
    float* logits = nullptr;
    int32_t* pick = nullptr;
    void* argmax_scratch = nullptr;
    // the MTP block (the last card's): its rows' input [embedding | h] and x, the trunk's normed output of the rows it
    // has yet to read and of the last kept row (hpend), the draft chain's seed (its last row's normed output); its
    // rows' position and tokens
    float *mcat = nullptr, *mx = nullptr, *hpend = nullptr, *hseed = nullptr;
    int32_t* mpos0 = nullptr;
    lamina::core::TokenStage mtok_stage;
    // pictures (the first card's, and the last's for the MTP block): the request's rows [n][n_embd], a chunk's rows'
    // picture row (-1: text) on the device and in pinned memory, whether the chunk has any
    float* d_img = nullptr;
    size_t img_cap = 0;
    bool img_held = false;   // d_img holds the request's rows
    int32_t *d_map = nullptr, *h_map = nullptr;
    bool map_on = false;
    // a prompt chunk's experts on MMQ: the entries sorted by expert (expert_groups.cuh's sort_entries), MMQ's row
    // map, their up and hidden rows
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    int64_t ident_rows = 0;
    float *mq_u = nullptr, *mq_h = nullptr;
    void* mq_hq = nullptr;
    cudaGraphExec_t gx[2][2][kMaxT + 1] = {};   // a window's part: [verify][the indexer picks][rows]
    cudaGraphExec_t gc[kMaxT + 1] = {};         // a verify window's kept rows into its DeltaProduct states: [rows]
    // the MTP block's rows: [chained][the indexer picks][the draft head over the whole vocabulary][rows]
    cudaGraphExec_t gm[2][2][2][kMaxT + 1] = {};
};

struct Engine : Card, lamina::core::SplitCards<Engine, Card> {
    // what lamina/program/split_serve.hpp's templates read: the family, a window's rows, the cells the state goes back
    // without a checkpoint (none: the DeltaProduct layers' state goes back by checkpoints alone), drafts, pictures
    static constexpr ModelFamily kFamily = ModelFamily::NemoChonk;
    static constexpr int kWindow = kMaxT;
    static constexpr int64_t kRewind = 0;
    // (pictures: a picture's rows read in as many chunks as the text's, the attention causal over them, as mtmd
    // decodes Pixtral's)
    static constexpr bool kDrafts = true, kPictures = true, kWholePictures = false;
    bool vision = false;                                // --vision: GENI requests' pictures
    const lamina::program::ImageCells* img = nullptr;   // the request's pictures (null: none)
    int drafts = 0;                                     // drafts a step (the MTP block's: 0 without it)
    const Model* m = nullptr;
    int64_t ctx = 0;                // the attention layers' cells
    int tmax = kMaxT;               // rows a forward takes: a prompt chunk's, at least a window's
    int score_rows = 0;             // the rows of the indexer's scores a card holds at once
    int attn_parts = 1;             // a window's attention blocks a row: the most cells a row attends, kAttnPer a block
    bool use_graphs = true;         // windows through CUDA graphs
    int64_t pos = 0;                // cells holding a processed token
    std::vector<int32_t> seq;       // the tokens in the state, in order
    bool use_mmq = false;           // a prompt chunk's products and experts on MMQ
    std::vector<AttnCells> cells;   // an attention block's (else empty), the MTP block's last
    std::vector<GdpState> states;   // a DeltaProduct layer's (else empty)
    std::vector<GdpWindow> wins;    // ... its verify-window inputs (where the MTP block drafts)
    bool verifying = false;         // the forward is a verify window's: the DeltaProduct states stay
    std::vector<int32_t> unread;    // the rows the MTP block has yet to read: positions pos - size .. pos - 1
    lamina::spec::DraftVocab vocab;   // the draft head's tokens (--draft-vocab) ...
    lamina::core::DraftTail dtail;    // ... and the special tokens' rows past them (the last card's)
    // --ram-experts cpu: the windows' experts of the layers in RAM on the CPU's pool (else staged to their card)
    bool ram_on_cpu = false;
    int cpu_threads = 0;   // --pool-workers (0: a worker a core)
    std::unique_ptr<K::cpu::ExpertPool> pool;
    std::unique_ptr<K::cpu::HostPin> host_pin;   // the host loop on the core the pool's workers leave
    std::vector<K::cpu::NativeFmt> cpu_fmt;      // [layer]
    K::cpu::MissJobs cpu_jobs;
    std::vector<uint8_t> cpu_acts;                  // a window's quantized latents
    std::vector<WindowPart>* recording = nullptr;   // the parts a window's first forward captures

    // ---- a layer split (SplitCards): the current card's streams' T rows to card `to`'s
    void hand(int to, int T) {
        hand_off(to, cards[(size_t) to].hs, hs, (size_t) T * m->g.hc * m->g.n_embd * sizeof(float));
    }

    /// The buffers, cells and states on each card for `max_ctx` cells (0: what every card's free VRAM above its
    /// `reserve` holds, up to the trained context) and prompt chunks of `prefill` rows (kMaxT or fewer: the decode's
    /// forwards)
    void init(Model& model, int64_t max_ctx, int prefill, const std::vector<uint64_t>& reserve);
    /// The VRAM a card's part of the engine takes beside its weights, cells and states at a prompt chunk of `rows`
    /// and `ctx` cells (nemochonk_load.cpp's plan; the MTP block's: split.hpp's)
    static uint64_t card_bytes(const Model& m, int rows, int64_t ctx);
    /// Layer indices below this limit can keep their verification inputs in the prompt's MMQ buffer.
    static size_t window_slots(const Geometry& g, int rows);
    bool mtp() const { return m->mtp.on(); }
    /// The CPU's pool, formats and pinned rows for the layers in RAM (--ram-experts cpu)
    void init_cpu_experts();
    // ---- the experts by use (--expert-profile-save): each MoE layer's picks counted on its card, [windows' | prompt
    // chunks'][n_expert] by place, and the ranking they make of the start's
    std::vector<uint32_t*> hits;   // [layer], null without experts; empty: not counted
    std::string profile_save;      // the file ("": none)
    double profile_every = 60;     // the seconds between its writes, at an answer's end
    /// After an answer: the ranking saved where one is due
    void answered() { profile_write(false); }
    /// The ranking saved (`now`: due or not)
    void profile_write(bool now);

    /// The widest expert blob of card s's layers with experts in RAM (0: none), its window stage's
    uint64_t ram_blob(int s) const;
    /// The card of cells[li] (the MTP block's: the last)
    int cells_card(size_t li) const { return li < m->layers.size() ? m->stages.of((int64_t) li) : n_cards() - 1; }
    /// The kernels' launch settings on the current device (k_attn's shared memory for `heads`)
    static void kernels_setup(int heads);
    /// k_scores' blocks a row on the current device over `cells`
    static int score_grid(int64_t cells);
    /// The buffers a forward of T rows takes, each through take(buffer, count) (core/row_buffers.hpp's passes)
    template <class Take> void row_buffers(int T, int64_t cells, Take& take);
    void reset();   // a fresh sequence: the states zeroed

    /// The rows' tokens and position on the device (pinned staging)
    void put_tokens(const int32_t* toks, int T);
    /// T <= tmax rows (put_tokens' tokens) at the position `pos` through every layer; the last `heads` rows' logits
    /// in `logits` and their greedy picks in `pick` (the last card's, current after).  The position does not move;
    /// with `verify` (a window) neither do the DeltaProduct states (commit).
    void forward(int T, int heads, bool verify = false);
    /// The current card's part of it: its layers (forward_part: through a graph where it takes one)
    void forward_part(int T, int heads);
    void part_body(int T, int heads);
    /// part_body on a card whose RAM experts the CPU computes: its graphs in turn, the host's work after each
    void launch_parts(std::vector<WindowPart>& w, int T, int heads);
    /// A part's end in part_body, `then` the host's: the capture closed and launched where one records
    void part_end(WindowPart::Then then, const Layer* L, int T);
    void host_work(WindowPart::Then then, const Layer* L, int T);
    /// The CPU's rows of layer L's routed experts for the window's T rows, from h_ids and h_lat into h_rows
    void cpu_rows(const Layer& L, int T);
    /// A forward of T rows at the position (at `at`) picks cells by the indexer: a row sees more than its top-k
    bool picks(int T) const { return picks_at(pos, T); }
    bool picks_at(int64_t at, int T) const { return at + T > m->g.idx_top_k; }
    void advance(int T) { pos += T; }
    /// The tokens at the position, in forwards of up to tmax rows; the last row's logits stay.  on_chunk(done) after
    /// each forward is queued, false: the read ends there (the tokens read are returned).  The forwards are not
    /// waited for in between: a layer split's cards run consecutive ones at once.
    int64_t feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk = nullptr);
    /// Logits row r (host)
    void host_logits(int r, std::vector<float>& out);
    /// The greedy picks of the last forward's head rows (host)
    void host_picks(int n, int32_t* out);
    /// One token at the position through the model: its logits in row 0
    void step(int32_t t);

    // ---- drafts (the last card's MTP block)
    /// The MTP block's rows after the trunk's forward of T rows at the position (the last card's tokens): row t reads
    /// the trunk's output of the row before (hpend's last kept row for the first), and hpend takes the last row's
    void mtp_after(int T);
    /// The MTP block over R rows at the position `at` (from p0: [0] the position, [1..] the tokens), row t reading
    /// h0's row t for t < nh, else h1's row t - nh; with `head` the last row's normed output in hseed, its logits and
    /// greedy pick in `logits` and `pick`
    void mtp_body(const int32_t* p0, int64_t at, int R, const float* h0, int nh, const float* h1, bool head);
    /// mtp_body on mpos0's rows: hpend's (`chained` false: the rows it has yet to read, then the next) or the chain's
    /// seed, through a graph where it takes one
    void mtp_rows(int64_t at, int R, bool chained);
    /// The rows the MTP block has yet to read, read (before a forward of the trunk, or a copy of the state)
    void mtp_settle();
    /// Up to n drafts after token `tok` (decided, not processed: its position is pos), the MTP block's greedy chain
    std::vector<int32_t> draft(int32_t tok, int n);
    /// The draft head over the first `first` token ids and the special tokens (0: the whole vocabulary)
    void draft_vocab(int64_t first);
    /// The draft head on the chain's seed: its pick among `vocab`'s tokens
    void draft_head();
    /// img's rows for the T rows from position pos on the cards that embed tokens (the first; the last's MTP block):
    /// d_img (the request's, once), d_map, map_on
    void stage_pictures(int T);
    /// T rows of embeddings that take a picture's row instead where the chunk's map says (map_on: it has one)
    void picture_rows(float* rows, int T);
    /// A verify window's first n rows into the DeltaProduct states (each card's layers: commit_part)
    void commit(int n);
    void commit_part(int n);
    /// One drafted window after `tok`, the token at `pos` (decided, not processed): up to n drafts, the window
    /// [tok, drafts] through the model, row k's token by the request's chain `sp` at position pos + 1 + k (after
    /// tail[0..n_tail), the text before tok, and the window's tokens before it) while it matches draft k, each kept
    /// one passed to `keep` (false: stop there).  The state then ends after tok and the kept drafts; `next` is the
    /// token after them (the first pick that is no draft, -1 for a non-finite row, -2 where `keep` stopped).
    struct Window {
        std::vector<int32_t> drafts;
        int kept = 0;
        int32_t next = -1;
    };
    template <class Keep>
    Window drafted(int32_t tok, int n, const lamina::kernels::SamplerParams& sp, const int32_t* tail, int64_t n_tail,
                   Keep keep) {
        Window w;
        const int64_t P = pos;
        w.drafts = draft(tok, n);
        std::vector<int32_t> win{tok};
        win.insert(win.end(), w.drafts.begin(), w.drafts.end());
        const int T = (int) win.size();
        put_tokens(win.data(), T);
        forward(T, T, true);
        int32_t picks[kMaxT];
        sampler.pick(sp, logits, T, (int) m->g.n_vocab, P + 1, tail, n_tail, win.data(), st, picks);
        const lamina::spec::Accepted a = lamina::spec::accept_drafts(picks, w.drafts, keep);
        w.kept = a.kept;
        w.next = a.stopped ? -2 : a.next;
        keep_rows(win, w.kept + 1);
        return w;
    }
    /// After a window: its first n rows kept (the DeltaProduct states take them, the position moves past them), the
    /// MTP block's rows of them pending (mtp_settle, or the next draft's first forward)
    void keep_rows(const std::vector<int32_t>& win, int n);

    // ---- sampling (the last card's)
    lamina::program::HeadSampler sampler{kMaxT};
    lamina::program::BiasRow logit_bias;
    /// The next token by a request's chain from logits row r
    int32_t pick_next(const lamina::kernels::SamplerParams& sp, int r, const std::vector<int32_t>& hist);

    // ---- the state the conversation cache keeps beside the cells: each DeltaProduct layer's recurrence and conv
    // rows, the trunk's normed output of the last row (the MTP block's next input), then a prompt end's logits
    uint64_t state_bytes() const;
    bool state_out(uint8_t* host);
    bool state_in(int64_t p, const uint8_t* host);
    /// The states to or from `host` in state_bytes' layout, queued on each card's stream: the end of them in `host`
    uint8_t* states_copy(uint8_t* host, bool to_host);
    /// The attention blocks' cells: a copy of cells [lo, held) holds each block's K, V and indexer keys in turn
    uint64_t kv_bytes(int64_t cells) const;
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host);
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const;
    std::chrono::steady_clock::time_point profile_at = std::chrono::steady_clock::now();   // (its last write)
    const std::vector<float>* end_logits = nullptr;   // a prompt's end's logits, which its checkpoint keeps
    bool logits_held = false;                         // the state brought back held them ...
    std::vector<float> held_logits;                   // ... these

    // ---- the forward's parts (the current card's rows)
    /// Attention layer L over cells c: T rows at the position `at` (p0: [0] the position, [1..] the tokens)
    void attention(const Layer& L, const AttnCells& c, const int32_t* p0, int64_t at, int T);
    void deltaproduct(size_t li, int T);
    void mlp(const Mat& up, const Mat& down, const float* in, float* out, int T);
    void moe(const Layer& L, int T);
    /// The experts of rows r0 .. r0 + T - 1 (T <= kMaxT): grouped by expert on the native kernels, into erows
    void experts_rows(const Layer& L, int r0, int T);
    /// A prompt chunk's experts on MMQ: the entries sorted by expert, up and down a launch each, into erows
    void experts_mmq(const Layer& L, int T);
    /// The head over n normed rows: their logits in `logits`, their greedy picks in `pick`
    void head(const float* rows, int n);
    /// The current card's products: their input, then out [T][w.n_out] = w . it
    void quant(const float* in, int n, int T) { pr.quant(in, n, T, st); }
    void mm(const Mat& w, float* out, int T) { pr.mm(w, out, T, st); }
};

}   // namespace lamina::nemochonk
