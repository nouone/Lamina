// src/inkling2/inkling2_engine.hpp - the engine path of Inkling 2 (GGUF architectures inkling2 and inkling2_loop:
// Thinking Machines Lab's Inkling 2 Mini), a driver of its own beside Flash-Next's, Qwen3.6's and Hy4-flash's, built
// from the engine's kernels and src/inkling2/inkling2_kernels.cuh:
//
//   * the model as lamina/inkling2/geometry.hpp reads it (llama.cpp's src/models/inkling2.cpp is the reference); the
//     dense weights on the GPU in their GGUF blocks (native_mmvq and iq_mmvq against q8_1 activations, BF16 through the
//     MMVF GEMV against floats), the small float matrices and vectors as floats; the experts as native blobs
//     [gate | up | down | scales] in slots on the GPU (native_expert_grouped); the embedding table in host memory;
//   * T <= kMaxT rows at consecutive positions through every layer application (a "visit": the looped layers run
//     n_pass times a token, each pass with cells and convolution state of its own): the depth mix over the block
//     inputs, the loop's messages and gates, attention with the distance bias and the sink over a window visit's ring
//     of cells or a full visit's every cell (FP16 or q8_0), the experts, the causal convolutions after each;
//   * generate mode: --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] (parity runs against llama.cpp);
//     --serve: lamina's line protocol.
// The engine's classes: inkling2_engine.cpp holds their host methods (the cell cards': inkling2_cards.cpp; the
// experts in RAM's: inkling2_experts.cpp; the parked conversations' lots and the copies between the cards and RAM:
// inkling2_lots.cpp; the sequence's start and the state the prompt cache keeps: inkling2_state.cpp),
// inkling2_engine.cu the ones that launch kernels (it alone includes the kernel headers); the model and its
// loading: inkling2_model.hpp, inkling2_load.cpp; the drafts, the protocol and the command line: inkling2_serve.cpp.
#pragma once

#include "inkling2_model.hpp"
#include "inkling2_types.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/safetensors.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/core/warm_up.hpp"
#include "lamina/inkling2/engine.hpp"
#include "lamina/inkling2/geometry.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/cpu/q8_0_rows.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mma.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/nvfp4_gemm.hpp"
#include "lamina/kernels/q8_1_block.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace ik {   // the kernels' arguments the launching methods take (inkling2_kernels.cuh)
struct CtrlIn;
struct MixIn;
struct NormIn;
struct TcIn;
}   // namespace ik

namespace lamina::inkling2 {

namespace K = lamina::kernels;
namespace C = lamina::kernels::cpu;
namespace MMQ = lamina::prefill::mmq;
namespace proto = lamina::program::proto;
using ik::kMaxT;
using ik::stretch_of;
using ik::stretches;
using lamina::GgmlType;
using lamina::kGiB;
using lamina::kMiB;
using lamina::kQ8_0Bytes;
using lamina::kQ8_1Bytes;
using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;

#define CK(x) LAMINA_CK(x)
using lamina::core::capture_abandon;
using lamina::core::capture_begin;
using lamina::core::dalloc;
using lamina::core::dfree;
using lamina::core::dzero;
using lamina::core::event_new;
using lamina::core::Fatal;
using lamina::core::graph_capture;
using lamina::core::graph_drop;
using lamina::core::graph_end;
using lamina::core::hfree;
using lamina::core::hmalloc;
using lamina::core::hzero;
using lamina::core::OnDevice;
using lamina::core::Owned;
using lamina::core::owned_count;
using lamina::core::owned_since;
using lamina::core::soft;
using lamina::core::stream_new;
/// An environment switch set to a number other than 0
bool env_on(const char* name);

// ------------------------------------------------------------------------------------------------ the engine
using ImgReq = lamina::program::ImageCells;   // a request's pictures (--vision)

/// The rows' buffers of a forward: the decode's (kMaxT rows), or a prompt chunk's (`cap` rows, `batch`: its matrix
/// products through llama.cpp's MMQ, its routed entries grouped by expert, a window visit's cells in position order).
struct Rows {
    int cap = 0;
    bool batch = false;
    float *x = nullptr, *prelude = nullptr, *pass_out = nullptr, *sblk = nullptr, *vblk = nullptr, *mixed = nullptr,
          *ctl = nullptr, *msg = nullptr, *nrm = nullptr;
    K::BlockQ8_1 *img = nullptr, *aimg = nullptr;
    float *qraw = nullptr, *graw = nullptr, *rraw = nullptr, *sink = nullptr, *kraw = nullptr, *vraw = nullptr,
          *dynk = nullptr, *dynv = nullptr, *tau = nullptr, *q = nullptr, *bias = nullptr, *kc = nullptr, *vc = nullptr,
          *part = nullptr, *aout = nullptr, *oraw = nullptr, *fraw = nullptr, *w = nullptr, *rows = nullptr,
          *logits = nullptr, *ctl_h = nullptr, *probs = nullptr;
    __half* qh = nullptr;     // a chunk's q as halves, for the cell cards
    float* crows = nullptr;   // with experts in RAM: the CPU's rows of a visit (or the RAM experts' card's), packed in
                              // the entries' order
    // the step record: the rows' positions, then the cells in use and the full visits' {the first cell in use, the
    // stretches in use, the first one's number}
    int32_t *step_d = nullptr, *pos_d = nullptr, *live_d = nullptr, *dyn_d = nullptr;
    // -sink a row and head (a chunk's attention, and with cells on cards a decode forward's); with cells on cards the
    // cards' sums [cards][T][H][D + 2] and this card's own partial sums; a chunk's segments' partial sums
    float *ns = nullptr, *rpart = nullptr, *tpart = nullptr, *spart = nullptr;
    int32_t *ids = nullptr, *grp_start = nullptr, *n_groups = nullptr, *n_miss = nullptr, *ent_dst = nullptr,
            *ent_tok = nullptr;
    unsigned long long* grp_ptr = nullptr;
    void* scratch = nullptr;
    // 1 where a head row's logits hold a non-finite one
    int32_t* bad = nullptr;
    // pinned host rows
    float* emb_h = nullptr;
    int32_t* step_h = nullptr;
    // a chunk's: the inputs' and the attention output's MMQ images a layout, the routed entries by expert (their
    // token rows, their experts, each expert's bounds), their gate/up rows and hidden rows, a window visit's cells
    uint8_t *xq[3][3] = {}, *aq[3] = {}, *tq = nullptr, *hq = nullptr, *wk = nullptr, *wv = nullptr;
    bool have[4][3] = {};
    float *gu = nullptr, *h = nullptr;
    float* wf = nullptr;      // a BF16 matrix widened to floats for a GEMM
    uint8_t* gsc = nullptr;   // the float products' scratch (a K split's partial sums: few rows fill the card that way)
    size_t gsc_bytes = 0;
    float *tqs = nullptr, *hqs = nullptr;                  // the entries' row scales where the
                                                           // experts run on FP4 tensor cores
    float *cz = nullptr, *cs1 = nullptr, *cs2 = nullptr;   // the loop gates' normed pair
                                                           // [T][2 N] and their two products
    // with the drafter: the rows' mixes of the target's states [its layers + 1][cap][N] (normed in place), a layer's
    // context K and V projections and K rotated, the rows' rotations [cap][D / 2][2] (their pinned source), the mixes'
    // q8_1 images (a decode forward's) or one's MMQ image (a chunk's)
    float *f_fused = nullptr, *f_kc = nullptr, *f_vc = nullptr, *f_kn = nullptr, *f_cs = nullptr, *f_cs_h = nullptr;
    K::BlockQ8_1* f_img = nullptr;
    uint8_t* f_q = nullptr;
    int32_t *ent_row = nullptr, *ent_exp = nullptr, *bounds = nullptr, *ident = nullptr;
    int64_t ids_rows = 0;
    int32_t *ids_h = nullptr, *ent_row_h = nullptr, *ent_dst_h = nullptr, *ent_exp_h = nullptr, *bounds_h = nullptr;
    // the experts on the FP16 tensor cores (nvfp4_gemm): each place's blob, the tiles of 64 entries
    unsigned long long *pptr = nullptr, *pptr_h = nullptr;
    int32_t *tiles = nullptr, *tiles_h = nullptr;
    int* grp = nullptr;   // a chunk's grouping on the card (group_kernel's counts and masks)
    int n_part = 0;       // stretches `part` holds a row and head
    // the checkpoints inside the chunk (rows ascending, kMaxMarks at most): the state after its first `row` rows into
    // the pinned buffer `host` (Engine::state_bytes(): each visit writes its part as the chunk passes the row)
    struct Mark {
        int row = 0;
        uint8_t* host = nullptr;
    };
    std::vector<Mark> marks;
    int head_rows() const { return batch ? 1 : cap; }
};

/// What a card's driver works with, swapped between the engine and the split's card (Engine::use_card): the engine's
/// fields are the current card's
struct CardState {
    cudaStream_t st = nullptr;
    void* il_buf = nullptr;                          // a decode forward's rows interleaved (native_mmvq_il)
    void* il_att[3] = {nullptr, nullptr, nullptr};   // the attention's inputs interleaved (il_proj_min rows and more)
    float* conv_all = nullptr;                       // every visit's convolution state
    float* win_raw = nullptr;   // a decode forward of several rows: every visit's convolution inputs [kMaxT] rows
    int main_sms_ = 0, main_arch_ = 0;   // the card's multiprocessors and arch (main_sms(): read at the first use)
    int il_proj_min = 0;                 // (0: by the card)
    std::unique_ptr<MMQ::Context> mmq;
    bool tc_on = false;
    long long* nan_at = nullptr;   // LAMINA_INK_NAN: the first non-finite value's place
};

struct Engine : CardState {
    const Model* m = nullptr;
    int64_t ctx = 0;   // positions a sequence may take
    bool kv_q8 = false;
    bool grow = true;     // the full visits' cells mapped as the context grows (CUDA virtual memory)
    size_t reserve = 0;   // VRAM left free
    bool prof = false;    // LAMINA_INK_PROF: the steps timed (a wait after each); 2: every launch, by events; 3: the
                          // steps with their parts apart (tick_part)
    int prof_level = 0;
    bool use_graphs = true;   // a forward of T rows replayed from its captured graph
    /// A forward's captured graph (or its segments) by what it was captured for: its rows, the rows whose logits it
    /// makes, a window's waits (keep()), the cells on cards (far_mode), the experts in RAM (moe_cuts), the lot whose
    /// cells it reads (a graph holds its arrays' addresses)
    struct GraphKey {
        int T = 0, n_head = 0;
        bool waits = false, far_mode = false, moe_cuts = false;   // (not `far`: a macro of the Windows headers)
        int lot = 0;
        bool operator<(const GraphKey& o) const {
            return std::tie(lot, moe_cuts, far_mode, waits, T, n_head) <
                   std::tie(o.lot, o.moe_cuts, o.far_mode, o.waits, o.T, o.n_head);
        }
    };
    std::map<GraphKey, cudaGraphExec_t> graphs;
    int prefill = 1024;   // rows a prompt chunk takes (0: prompts through the decode's forwards)
    // A chunk grows to prefill_max rows for a part that long while the VRAM free above the reserve holds its larger
    // buffers beside the cells it will write (~0.75 MiB a row); they stay until the cells ask for their VRAM
    // (chunk_give).  With experts in RAM the larger buffers take the coldest experts' VRAM for a part of two such
    // chunks or more, and those are back before the tokens after it (chunk_fit, chunk_back); with a layer split both
    // cards take them.
    int prefill_max = 4096;
    int chunk_cap = 0;                   // the rows the chunk's buffers hold now
    int chunk_rows = 0;                  // the rows a chunk takes now (chunk_fit: by
                                         // the part, no more than the buffers hold)
    bool chunk_held = false;             // a part's chunks are under way: the buffers stay as they are
    std::vector<void*> ck_dev, ck_pin;   // those buffers (in the run's lists too)
    int chunk_min = 17;                  // a shorter prompt part goes through the decode's
                                         // forwards (LAMINA_INK_CHUNK_MIN: a test's)
    bool fuse_products = true;           // a decode forward's five attention projections
                                         // in one launch (LAMINA_INK_FUSE=0: apart)
    // A window's Q8_0 products from mma_rows rows on the int8 tensor cores (LAMINA_INK_MMA=0: the dp4a kernels;
    // LAMINA_INK_MMA_ROWS=N: from N rows, 2-8)
    bool mma_q8 = true;
    int mma_rows = 6;
    bool q_half = true;     // a chunk's q to the cell cards as halves (LAMINA_INK_QHALF=0: as floats)
    bool fuse_qkv = true;   // its q, bias and K/V cells in one launch (LAMINA_INK_QKV=0: two)
    bool fuse_mix = true;   // a sublayer's mix and norm in one launch where
                            // no loop gate is between (LAMINA_INK_MIXNORM=0)
    // A decode forward's products of several rows from the rows' interleaved copy, where the library has a kernel for
    // the format and shape (native_mmvq_il: native_mmvq's values to the bit; LAMINA_INK_IL=0: native_mmvq)
    bool il_on = true;
    // A forward of il_proj_min rows or more: the attention's five projections read their columns interleaved too,
    // from copies the norm writes (native_mmvq_il_jobs: the same values).  The RTX 3090 gains from 3 rows (1% of a
    // forward, 2.8% at 8); the RTX 5070 Ti, whose plain kernel is as fast up to 6 columns, at 8 alone (1%).
    bool il_proj = true;
    static constexpr int kIlIn = 8192;   // values a row of such a product has at most
    // A chunk's NVFP4 experts on the FP16 tensor cores (nvfp4_gemm) instead of MMQ: where the card has no FP4 tensor
    // cores of its own, from tc_min rows a chunk (LAMINA_INK_TC=0: never; LAMINA_INK_TC_MIN: tests')
    int tc_min = 48;
    int feed_rows = kMaxT;   // rows a decode forward of a prompt part takes (LAMINA_INK_ROWS: fewer, a test's)

    // a visit: one application of a layer
    static constexpr int kLots = 4;                     // the lots a full visit's arrays have at most:
                                                        // the live sequence's, three parked ones'
    static constexpr uint64_t kLotSpare = 6ull << 30;   // addresses a card keeps to spare beside its lots
    struct Visit {
        int layer = 0, pass = 0;
        int ring_at = -1;        // a window visit's ring among all of them (its place in `rings` and a checkpoint)
        float* conv = nullptr;   // [C - 1] rows of: K's projection | V's | the attention's output | the MoE's
        ik::Cells cells{};
        CellRange *k_vm = nullptr, *v_vm = nullptr;   // a full visit's K and V: the live lot's
        std::unique_ptr<CellRange> k_lot[kLots], v_lot[kLots];
    };
    std::vector<Visit> visits;
    size_t conv_floats = 0;   // a visit's
    int64_t win_p0 = -1;      // a window's first position while its rows wait for keep() (-1: none)
    int win_T = 0;
    // ---- the full visits' cells over other cards (--cell-gpus).  The main card keeps the newest [lo, pos); the
    // positions before `lo` are on the cards, in units of `unit` positions in the order they left the main card
    // (unit_card: each unit's card).  A card's cells are all older than any row by more than the bias table reaches,
    // so it scores them with q and -sink alone (no position), and returns each row and head's partial sums.
    struct Card {
        int dev = -1;
        std::string name;
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;                                          // behind its queued scan
        std::vector<std::unique_ptr<lamina::core::VmmRange>> k_vm, v_vm;   // a full visit each: the live lot's units
        int64_t cap = 0, cells = 0;                                        // cells it has room for (every
                                                                           // lot's), and the live lot's it holds
        int64_t slots = 0;                                                 // cells the live lot's ranges have
                                                                           // addresses for (they grow: card_slots)
        struct Park {                                                      // a lot the live sequence is
                                                                           // not in: its ranges and cells
            std::vector<std::unique_ptr<lamina::core::VmmRange>> k_vm, v_vm;
            int64_t slots = 0, cells = 0;
        } park[kLots];
        int n_part = 0;                                                       // stretches its `part`
                                                                              // holds a row and head
        float *q = nullptr, *ns = nullptr, *part = nullptr, *sum = nullptr;   // a decode forward's rows on the card
        float *cq = nullptr, *cns = nullptr, *csum = nullptr;                 // a chunk's
        float *cseg = nullptr, *cseg2 = nullptr;                              // its segments' sums after the first
                                                                              // (a few rows over many cells)
        int sms = 0, seg_rows = 0, arch = 0;                                  // the card's SMs; rows of sums `cseg`
                                                                              // holds; its compute capability
        int32_t* cpos = nullptr;                                              // its rows' positions (kFar)
        float* csum_h = nullptr;                                              // pinned
        // (a staged run: the split's card's driver has rows, sums and an event of its own here - `second`)
        float *cq2 = nullptr, *cns2 = nullptr, *csum2 = nullptr, *csum_h2 = nullptr;
        cudaEvent_t ev2 = nullptr;
        int32_t* step = nullptr;                // [kMaxT] positions (kFar) | cells | {the first cell in use
                                                // (0), the stretches in use, the first one's number (0)}
        int32_t* step_h = nullptr;              // pinned
        float* sum_h = nullptr;                 // pinned: its sums on their way to the main card
        float* empty_d = nullptr;               // its empty sums (card_empty's), pushed in its place with cells_peer
        std::vector<void*> dev_mem, host_mem;   // its buffers, freed with it
        /// VRAM of the card's, zeroed (the card current), and pinned memory, freed with it
        void* dev_buf(size_t bytes) {
            void* p = nullptr;
            CK(cudaMalloc(&p, bytes));
            CK(cudaMemset(p, 0, bytes));
            dev_mem.push_back(p);
            return p;
        }
        void* host_buf(size_t bytes) {
            void* p = nullptr;
            CK(cudaHostAlloc(&p, bytes, cudaHostAllocPortable));
            host_mem.push_back(p);
            return p;
        }
    };
    std::vector<Card> cards;
    std::vector<int> cell_devs;             // --cell-gpus
    std::vector<std::string> cell_clocks;   // --cell-gpu-clocks: a card's lock while
                                            // a request runs (the last for the rest)
    std::vector<int64_t> cell_keep;         // --cell-gpu-reserve-mib: the VRAM a card leaves free (-1: by its use)
    lamina::core::GpuClocks clocks;
    lamina::core::WarmUp* warm = nullptr;   // the server's warm-up after a pause (null: none), stopped through the
                                            // device-wide waits of the chunk buffers' changes (a Pause)
    double clocks_hold = 1.0;               // seconds a lock outlasts a request
    int main_dev = 0;
    int64_t unit = kGrow;   // positions a move takes: whole mapping chunks, of K and V alike
    int64_t lo = 0;         // the main card's first cell
    int64_t near_cap = 0;   // the cells the layers' cards hold themselves (the context without cell cards)
    // (cells mapped ahead of the sequence, ensure_ahead: its real end, which keeps the cells within reach of it off the
    // cards; and whether a unit stayed for that)
    int64_t evict_end = INT64_MAX;
    bool evict_held = false;
    int moved_n = 0;   // units moved to the cards and their time, for LAMINA_INK_STAGE_LOG's line a part
    double moved_ms = 0;
    int64_t main_limit = 0;                         // --main-cells (a test's): the cells the main card keeps at most
    int64_t spread = 0;                             // --cell-spread: tokens past which the cards
                                                    // share the cells (0: when it is full)
    static constexpr int kBalance = 6;              // units a growth step moves to even the cards out
    std::vector<int> unit_card;                     // unit u -> its card
    std::vector<int> full_of;                       // a visit -> its index among the full visits, or -1
    float *xq_h = nullptr, *xs_h = nullptr;         // pinned: a forward's q and -sink on their way to the cards
    float *pq_h = nullptr, *ps_h = nullptr;         // a chunk's
    float *pq_h2 = nullptr, *ps_h2 = nullptr;       // and the split's card's driver's own in a staged run
    static constexpr int64_t kFarStretch = 16384;   // tokens a staged stretch takes with cells on cell cards
    uint8_t* stage_h[2] = {};                       // pinned: a unit of one array's cells on its way to a card
    bool far_mode = false;                          // the forward under way scores cells on cards
    // a forward with cells on cards, as graph segments: after each (but the last) the cards score full visit `fi`
    // while the main card runs its own scan `at`, issued apart
    struct Seg {
        cudaGraphExec_t exec = nullptr;
        int fi = -1;   // after it the cards score full visit `fi`
        ik::AttnIn at{};
        int moe = -1;     // after it the host computes visit `moe`'s routed experts that the card has no slot for
        int cross = -1;   // after it the forward goes on on the split's card (1) or back on this one (0)
        // (cells on cards) the card that scores visit `fi`'s own cells: its q and -sink rows, the sums' rows
        const float *q = nullptr, *ns = nullptr;
        float* sums = nullptr;
        int home = -1;
    };
    std::map<GraphKey, std::vector<Seg>> seg_graphs;   // by the forward's key (graphs', far_mode and moe_cuts too)
    std::vector<Seg>* cur_segs = nullptr;              // the one being captured
    bool capturing = false;
    /// The launches captured so far as a segment of their own (`sg`: what follows it), run
    void seg_cut(Seg sg);
    // ---- a layer split (Model::sat_dev): the visits [v0, v1) run on another card, which has their layers' weights,
    // their cells, rings and convolution states, and rows of its own.  The engine works on one card at a time
    // (use_card): its stream and the buffers its helpers take are that card's, so a visit runs there as it does
    // here.  Between two visits on different cards the forward crosses: the queued work ends (a graph's segment),
    // the rows that carry the state are packed, copied to the other card and unpacked (the stream, and the block
    // inputs made so far: carry_list).
    // A card's buffers of the checkpoints inside a chunk (Rows::marks): a window visit's ring as it stands at a mark's
    // row goes through the next of kMarkRings, and each mark's convolution states through its own, to the
    // checkpoint's pinned buffer on the card's snapshot stream; nothing waits for that copy but the buffer's next use.
    struct MarkBufs {
        uint8_t* ring = nullptr;   // [kMarkRings][K | V of ring_cap cells]
        float* conv = nullptr;     // [kMaxMarks][a visit's conv_floats]
        int next = 0;              // the ring buffer the next part takes
        bool ring_used[kMarkRings] = {}, conv_used[kMaxMarks] = {};
        cudaEvent_t ev_in = nullptr, ev_ring[kMarkRings] = {}, ev_conv[kMaxMarks] = {};
    };
    struct Sat : CardState {   // (its CardState: the engine's while that card is the current one, use_card)
        int dev = -1;
        int v0 = 0, v1 = 0;
        int w0 = 0, w1 = 0;                  // the window visits among them, counted over all
        Rows D, P;                           // its decode rows, and a chunk's (as large as this card's)
        std::vector<void*> ck_dev, ck_pin;   // the chunk's buffers there
        float* cpin = nullptr;               // pinned: a chunk's rows on their way between the cards [carry_n][rows][N]
        float* cpin_back = nullptr;          // and on their way back, where chunks run in stages
        int carry_rows = 0, back_rows = 0;   // the rows those two hold: the largest chunk's so far (kept across sizes)
        uint8_t* rings = nullptr;
        // (a checkpoint's image of its visits' rings and states, its stream and events, the buffers of the checkpoints
        // inside a chunk: as the engine's own)
        uint8_t* snap = nullptr;
        cudaStream_t st_snap = nullptr;
        cudaEvent_t ev_snap = nullptr, ev_landed = nullptr;
        MarkBufs mk;
        float *pack = nullptr, *pack_main = nullptr;   // the rows on their way: there, and on this card,
        float* pin = nullptr;                          // and in pinned memory between the two
    };
    // The cell cards' rows by peer copies (core::PeerLinks): each cell card's stream pulls the home card's q and
    // -sink rows and pushes its sums into the home card's (an empty card its empty ones), no pinned memory between;
    // per home card (0 this one, 1 the split's) where every cell card reaches it.  A decode forward's; a chunk's go
    // through pinned memory.  cell_*: the carded forward under way's home rows (cards_scan), kept in its Seg.
    bool cells_peer[2] = {};
    const float *cell_q = nullptr, *cell_ns = nullptr;
    float* cell_sums = nullptr;
    int cell_home = -1;
    bool cell_peer_now() const { return cell_home >= 0 && cells_peer[cell_home == main_dev ? 0 : 1]; }
    // the split's crossings as peer copies, one card's buffers straight into the other's (the pair's peer access:
    // core::PeerLinks), the pinned memory between them left out; not the staged prompt's (stage_a, stage_b).  The
    // card whose context has the other's memory moves the rows: the receiver (it reads across: its unpacking, or a
    // chunk's copies on its stream) where cross_pull[there], else the sender
    bool cross_peer = false, cross_pull[2] = {};
    std::unique_ptr<Sat> sat;
    bool at_sat = false;
    int carry_n = 0;                    // the rows a crossing carries at most, a token's (carry_most)
    std::string sat_clocks;             // --layer-split-clocks: its lock while a request runs
    std::string main_clocks;            // --main-gpu-clocks: the first card's
    bool main_locked = false;           // (it has a lock: held through every request)
    uint64_t sat_keep = 700ull << 20;   // --layer-split-reserve-mib: the VRAM the split's card leaves free
    bool on_sat(int v) const { return sat && v >= sat->v0 && v < sat->v1; }
    /// The card a forward works on now
    int cur_dev() const { return at_sat ? sat->dev : main_dev; }
    /// A visit's own card and its stream, between forwards (the first card is then the current one)
    int home_dev(size_t v) const { return on_sat((int) v) ? sat->dev : main_dev; }
    cudaStream_t home_st(size_t v) const { return on_sat((int) v) ? sat->st : st; }
    /// A cell card's lock sleeps while the card holds no cells (a card that runs layers keeps its own awake)
    void card_lock(const Card& c);
    /// The cards that run layers have run what was queued (between forwards)
    void homes_sync();
    Rows& sat_rows(Rows& R) { return &R == &P || &R == &P2 ? sat->P : sat->D; }

    // ---- the drafter (--drafter): its weights, a ring of context cells a layer (K and V of every position the target
    // ran, made from the target's states in that forward: positions as slots, so a block's own rows at the sequence's
    // end go in after them and are written over by the rows that stay), the block's buffers, the head's product.
    const Spark* sp = nullptr;
    int64_t sp_reach = 32768;   // context cells a layer without a window keeps (--dspark-reach)
    struct SparkRing {
        ik::Cells cells{};
        int64_t see = 0;               // context cells its layer's rows see
        int chunk = 0, n_chunks = 0;   // a scan's stretches: cells each, how many at most
    };
    std::vector<SparkRing> sp_ring;
    bool sp_q8 = false;             // its cells in q8_0 (the model's format, or LAMINA_INK_SPARK_KV's)
    std::vector<double> sp_theta;   // a pair's angle a position
    float* sp_wf = nullptr;         // a BF16 context projection widened to floats (a chunk's GEMM)
    // the context the rings hold of the state's text: positions [sp_vlo, sp_vhi), written since without a break, the
    // highest written since then one before sp_whi (a ring of `cap` slots has lost what is `cap` below that)
    int64_t sp_vlo = 0, sp_vhi = 0, sp_whi = 0;
    float* frnn = nullptr;   // [kMaxT][N]: the head's context of the last forward's rows (a chunk: its last row's)
    int64_t frnn_p0 = -1;    // the first row's position
    int frnn_n = 0;          // rows of it that are the state's
    struct SparkBlock {      // a block's rows
        float *x = nullptr, *x0 = nullptr, *xn = nullptr, *qr = nullptr, *q = nullptr, *kr = nullptr, *vr = nullptr,
              *kn = nullptr, *cs = nullptr, *zero = nullptr, *part = nullptr, *sum = nullptr, *ao = nullptr,
              *o = nullptr, *g = nullptr, *u = nullptr, *h = nullptr, *d = nullptr, *hn = nullptr, *base = nullptr,
              *pre = nullptr, *state = nullptr, *vpart = nullptr, *ctx = nullptr, *c0 = nullptr, *mscale = nullptr;
        K::BlockQ8_1 *img = nullptr, *aimg = nullptr, *himg = nullptr, *hnimg = nullptr;
        int8_t *M8 = nullptr, *lat = nullptr;   // [V][R]: the target's head over hidden_out's
                                                // columns, a scale a token; a step's latent
        // the step record: the rows' position for the scan (the block's last: every row sees the block), the cells in
        // use, the rows' own positions, a layer's stretches {cells, in use, first slot}, the token before the drafts,
        // then the head's {the drafts' joint probability (or chance under their draws), the floor, 1 once they ended,
        // 1 for the draws' rule, the sampler's seed (two words), the first draft's position + 1 (two), the temperature}
        int32_t *step = nullptr, *out = nullptr;
        float *emb_h = nullptr, *cs_h = nullptr;
        int32_t *step_h = nullptr, *out_h = nullptr;
        int n_step = 0;
    } sb;
    cudaGraphExec_t sp_graph = nullptr;         // a block's layers and its first draft
    std::map<int, cudaGraphExec_t> sp_graphs;   // the drafts after the first: by their count
    std::map<int, cudaGraphExec_t> sp_whole;    // a block's layers and every draft, the head read once: by their count
    float sp_on = 0.5f;                         // how often a block's first draft went on, of late (kSparkWhole)
    long long sp_blocks = 0;
    float sp_q[kMaxT] = {};   // the last block's drafts' probabilities under the drafter's head, each at its step
    // A sampled request's drafter chain: by the drafts' joint chance to pass under their positions' draws, at this
    // share of the floor (0.35 for the configs' 0.5: the best of 0.1-0.5 over recorded chains at temperatures 0.6-1.2)
    static constexpr float kSampledFloor = 0.7f;
    bool draw_rule = true;   // LAMINA_INK_DRAW_RULE=0: by the joint probability, as a greedy request's
    double sp_ms = 0;

    // ---- experts in RAM (Model::in_ram).  The card has n_held of them, a layer's in its first on_card[] slots: mapped
    // chunks of the layers' address ranges, taken while VRAM is free above the reserve and given up to the cells as
    // the context grows.  A decode forward that may route an expert the card does not have is a graph segment a
    // visit: behind the routing the host reads which experts it took and the MoE's input (a bell rings when both
    // are in pinned memory), the CPU pool computes the entries without a slot while the card computes the others,
    // and their rows go back before the experts' rows are summed.  A chunk sends the RAM experts it routes to a
    // scratch on the card.
    //
    // Which experts are on the card follows the decode forwards' routing.  An entry adds to its expert's heat, a
    // count that fades (a forward makes the next entries weigh 1 / kHeatKeep more) and starts from the ranking's
    // order; a looped layer's expert collects three times a token.  The card has the hottest: it gives up the
    // coldest and takes the hottest whatever their layers (give_way, place: when the cells grow, and after a request
    // the slots move between layers), and between forwards a layer's hottest expert off the card changes places with
    // its coldest one on it once it leads by kSwapLead (adapt: its blob sent into that slot, kSwaps a forward at
    // most).  A replayed agent session at 6 GiB of experts on the card: 27.5% of the entries the CPU's as the
    // built-in ranking places them, 15.1% with the swaps in a layer, 13.9% with slots moving between layers (13.4%
    // by a ranking of the session's own counts); ~1,000 copies in 8,700 tokens.
    std::unique_ptr<C::ExpertPool> pool;
    int cpu_threads = 0;                                   // --cpu-threads (0: a worker a core)
    std::vector<int> on_card;                              // a layer's slots in use
    int64_t n_held = 0;                                    // their sum
    std::vector<std::vector<int32_t>> slot_exp, slot_at;   // [layer]: the expert in a slot; an expert's slot or -1
    std::vector<std::vector<float>> heat;                  // [layer][expert]
    float heat_w = 1.f;                                    // what an entry adds now
    static constexpr float kHeatKeep = 0.999f, kSwapLead = 1.25f;
    static constexpr int kSwaps = 2;
    int32_t* swap_h = nullptr;   // pinned: the slot numbers a forward's swaps send
    long long swaps = 0;
    std::string profile_save;      // --expert-profile-save: the ranking the heat makes, written there
    double profile_every = 60.0;   // --expert-profile-save-every (seconds here)
    Clock::time_point profile_at = Clock::now();
    bool profile_new = false;      // routing counted since the last save
    lamina::core::VmmPool spare;   // chunks unmapped and not yet mapped elsewhere
    bool moe_cuts = false;         // the forward under way sends its routing to the host
    int32_t* moe_h = nullptr;      // pinned: a visit's routed experts
                                   // [kMaxT * top_k], then its MoE input [kMaxT][N]
    int32_t* bell_h = nullptr;     // pinned: -1, then a copy's last word once the
                                   // copies before it have landed (a decode forward's
                                   // entries without a slot, a chunk's first routed id)
    float* rows_h = nullptr;       // pinned: the CPU's rows, packed
    // The card of the RAM experts (--expert-gpu N, a CUDA ordinal): every expert's RAM copy in its VRAM too, a decode
    // forward's entries without a slot computed there - the routing's groups, the rows sent over and rounded to q8_1 -
    // in place of the CPU's, that card reading the rows from moe_h and writing its rows into rows_h through the
    // mapping; this card copies them behind that card's event.  Prompt chunks keep the CPU and the uploads.  A main RTX
    // 3090 with 6 GiB of experts, the other RTX 3090 that card: 600 tokens along the thinking text with the
    // drafter 95.7 / 96.1 -> 135.8 / 136.6 tok/s, a token at a time the same.
    struct XCard {
        int dev = -1;
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;
        std::vector<std::vector<unsigned long long>> blob;   // [layer][expert]: its copy there, or 0
        unsigned long long *ptr_h = nullptr, *ptr_d = nullptr;
        int32_t *tab_h = nullptr, *tab_d = nullptr;   // the groups' starts, their count, the entries' rows and tokens
        const float* nrm_d = nullptr;                 // moe_h's rows on that card (a pinned buffer: the mapping)
        void *xq_d = nullptr, *scratch = nullptr;
        float* rows_d = nullptr;   // rows_h on that card
    };
    std::unique_ptr<XCard> xc;
    int expert_gpu = -1;
    std::vector<uint8_t> acts;   // the rows' activations as the layer's dots take them
    std::vector<C::ExpertJobMulti> jobs;
    std::unique_ptr<lamina::core::VmmRange> x_vm;   // a chunk's scratch: a layer's RAM experts
    int64_t x_chunks = 0;                           // its chunks mapped
    // Uploads ahead.  A chunk's application sends the RAM experts it routes before its products can start.  Those
    // of the next application go up meanwhile on a stream of their own: the ones the chunk before routed most
    // first, then the layer's others, as many as the link carries in kAheadTime of the time the card takes for an
    // application's products (the attention and the router pass meanwhile too).  A fast link takes a layer's whole
    // set, and the products seldom wait for an upload; a slow one the few experts every chunk routes most - more
    // of them there, and the link's work grows at the CPU's cost (the RTX 3090 on 4 lanes with 6 GiB of experts, a
    // 21K-token prompt: 973 tok/s without, 1,046 / 1,094 / 1,077 / 928 at 0.75 / 1.2 / 2 / 4; the RTX 5070 Ti
    // alone 2,915 without, 3,446 / 3,528 / 3,546 / 3,551).  The scratch holds both: an application's block lies at
    // the scratch's start or at its end by its visit's parity, and the next one's experts go to the other end, into
    // the room this block leaves.  The experts not sent ahead that an application routes follow as before (the
    // CPU's, or sent before the products).
    // The budget is the card's own: kAheadTime to start, less where an application's products waited for what went
    // ahead (the link is short), more where they did not.  And the next chunk's first application's experts go up
    // during this chunk's last one (ahead_next: more of the part follows; a short piece's decode forwards before that
    // chunk may move the layer's experts - the set is taken while every one of them is still off the card).
    static constexpr double kAheadTime = 1.5;
    double ahead_k = kAheadTime;
    bool ahead_next = false, ahead_sent_next = false;
    bool ahead_across = true;   // (LAMINA_INK_AHEAD_NEXT=0: no chunk's first application sent ahead)
    bool ahead_on = true;       // (LAMINA_INK_AHEAD=0: none, a test's)
    cudaStream_t st_up = nullptr;
    cudaEvent_t up_ev[4] = {};                     // the start and end of an application's
                                                   // own uploads (the link idle beside them:
    double up_mb = 0;                              // their megabytes while the time is not
                                                   // read, for the rate as the link is now),
    bool gpu_timed = false;                        // and of its products (2, 3) while their time is not read
    std::vector<std::vector<int32_t>> sent_rows;   // [visit][expert]: the rows the chunk
                                                   // before routed to it, in RAM then
    std::vector<int> ahead_exp;                    // the experts sent ahead for visit ahead_v, in the scratch's order
    int ahead_v = -1, ahead_ns = 0;                // (and the layer's experts on the card when they went up)
    size_t blk_lo = 0, blk_hi = 0;                 // the scratch's bytes the last application's block took
    double gpu_ms = 0;                             // the card's time for an application's
                                                   // products in a chunk (a running mean)
    long long ck_ahead = 0, ck_hit = 0;            // experts sent ahead, and those of them their application routed
    // A chunk's RAM experts with the fewest rows are the CPU's while the others' blobs are on their way to the card:
    // as many as take the CPU no longer than the uploads left (the rates measured at the start)
    static constexpr int kChunkCpu = 1024;       // entries a visit at most
    float *nrm_p = nullptr, *crow_p = nullptr;   // pinned: a chunk visit's MoE input rows; the CPU's rows, packed
    int32_t* cdst_p = nullptr;                   // pinned: their entries
    float* x_rows = nullptr;                     // device: the packed rows
    int32_t* x_dst = nullptr;                    // device: their entries
    std::vector<uint8_t> cacts;                  // a chunk's rows' activations, made when a job first takes a row
    std::vector<int32_t> cact_of;                // the visit that made a row's (a count of visits)
    int32_t cvisit = 0;
    double up_ms_mb = 0.12;                              // an upload's ms a MB
    std::vector<float> cpu_job_ms, cpu_row_ms;           // [layer]: a CPU job of one row, and each row more
    long long ck_entries = 0, ck_cpu = 0, ck_sent = 0;   // a chunk's RAM entries, the CPU's of them, experts uploaded
    long long ex_entries = 0, ex_ram = 0;                // routed entries of the decode forwards,
                                                         // those of RAM experts among them
    double ex_ms = 0;                                    // their time (the CPU's, or the RAM experts' card's)
    // LAMINA_INK_ROUTE=FILE: the routing the host sees (a chunk's, and a decode forward's with experts in RAM), for
    // placement simulations: "INKR", layers, experts, top_k, each layer's blob bytes (int64); then records of
    // {kind (0 a chunk's visit, 1 a decode forward's, 2 a request's end), layer, n, n experts}, int32 each
    FILE* route_f = nullptr;
    void route_dump(int kind, int layer, int n, const int32_t* ids);

    // ---- the cells and the sequence: the window visits' rings, the full visits' mapped cells, the positions the
    // state holds, the decode's rows and a chunk's
    uint8_t* rings = nullptr;   // the window visits' cells
    size_t ring_bytes = 0;      // all of them
    int64_t ring_cap = 0;
    size_t cell_bytes = 0;   // a cell's K (and its V)
    int64_t mapped = 0;      // cells the full visits have memory for

    // the sequence: the positions whose cells the state holds
    int64_t n_pos = 0;
    int64_t pos() const { return n_pos; }

    Rows D, P;   // the decode's rows, a prompt chunk's
    // ---- a split's chunks in stages.  The two cards work one after the other on a chunk; in stages the first card
    // reads the next chunk's visits before the split, and this chunk's after it, while the split's card is in this
    // chunk's: a second set of chunk rows here (P2: the chunks take P and P2 in turn), the rows between the cards in
    // pinned memory behind events (a copy waits for the one before it on the other card, no host between them), and
    // the split's card driven by a thread of its own.  A chunk's experts wait for the host at every visit (their
    // routing), so the two drivers take turns at the host's work: stage_mu is held by the one that runs, and let go
    // of only while it waits for its card's stream (stream_wait) or for the other driver. The chunks' product
    // switches (tc_prod, group_rows, gate_fuse) sit among its own.
    Rows P2;
    bool tc_prod = true;                // LAMINA_INK_TC_PROD=0: no warps that widen q8_0 cells beside the products
    bool stages_on = true;              // LAMINA_INK_STAGES=0: a split's chunks one card after the other
    bool stages_apart = false;          // LAMINA_INK_STAGES=2 (a test's): the stretches as
                                        // in stages, their chunks one card after the other
    bool chain_cross = true;            // LAMINA_INK_CHAIN=0: the host waits for a
                                        // card's segment before it launches the other's
    bool stage_log = false;             // LAMINA_INK_STAGE_LOG=1: a line a segment of a part (staged, or why not)
    int group_rows = 1024;              // LAMINA_INK_GROUP=N: a chunk of up to N rows
                                        // grouped by expert on the card (0: never)
    int gate_fuse = 1;                  // LAMINA_INK_GATE_FUSE=N: a chunk's loop gates
                                        // in three launches from N rows (0: as products)
    static constexpr int kLag = 3;      // (the host's queue on the card's grouping: kLag - 1 applications)
    cudaEvent_t lag_ev[2][kLag] = {};   // a card's grouping done, an application each: this card's, the split's
    int lag_n[2] = {};
    bool staging = false;   // a staged run is under way
    std::mutex stage_mu;
    /// A staged run's wait: the host given to the other driver (the stage lock released) and back after it however the
    /// wait ends, a check that throws inside it too (the drivers hold the lock through a unique_lock); the waiter
    /// makes its card the current one again after
    struct HostTurn {
        std::mutex& mu;
        explicit HostTurn(std::mutex& m) : mu(m) { mu.unlock(); }
        ~HostTurn() { mu.lock(); }
        HostTurn(const HostTurn&) = delete;
        HostTurn& operator=(const HostTurn&) = delete;
    };
    std::condition_variable stage_cv;
    std::thread stage_thread;   // the split's card's driver
    std::function<void()> stage_job;
    bool stage_busy = false, stage_started = false, stage_quit = false;
    int stage_failed = 0;   // the code of an error on that driver (the first card's ends the run with it)
    // (by a chunk's parity) the rows left this card / were taken there / left that card / were taken here
    cudaEvent_t ev_out[2] = {}, ev_took[2] = {}, ev_back[2] = {}, ev_home[2] = {};
    cudaEvent_t ev_q[2] = {};   // a decode forward's q is in pinned memory for the cell cards (this card's, a split's)
    // ---- the head's last rows and its logits; MMQ's context and the layouts a chunk's dense products take
    Rows* lg_rows = nullptr;     // whose logits the last head wrote
    float* logits_h = nullptr;   // pinned
    bool lay_used[3] = {};       // the MMQ activation layouts the dense formats take
    bool bf16_chunks = false;    // a BF16 matrix among a chunk's products
    ~Engine();

    // ---- what a checkpoint of the prompt cache keeps (lamina/core/prompt_cache.hpp), the full visits' cells apart,
    // which stay where they are: [the window visits' rings | every visit's convolution state | the logits a prompt's
    // read left | int32 1 where they are held, int32 0].  A checkpoint the run takes as it goes leaves through an image
    // on the device: copied there behind the queued work, sent to the cache's buffer on a stream of its own, so neither
    // a prompt's next chunk nor the first decode step waits for the bus.  A buffer that is not pinned takes the image
    // through `snap_via`.
    bool cache_on = false;         // the image is made (init)
    uint8_t* snap = nullptr;       // the image
    uint8_t* snap_via = nullptr;   // pinned
    uint8_t* snap_to = nullptr;    // the buffer snap_via's contents belong in (null: none waits)
    bool imaged = false;           // a staged run's image of the state its caller is told of (image_part)
    cudaStream_t st_snap = nullptr;
    cudaEvent_t ev_snap = nullptr, ev_landed = nullptr;
    // A checkpoint inside a chunk (Rows::marks) is no image: visit() writes each visit's part of it as the chunk
    // passes its row - a window visit's ring as it stands there, the convolutions' states after that row - and sends
    // it to the checkpoint's buffer through `mk` (the split's card through its own), so no chunk ends there.
    MarkBufs mk;
    MarkBufs& mark_bufs() { return at_sat ? sat->mk : mk; }
    cudaStream_t snap_stream() const { return at_sat ? sat->st_snap : st_snap; }
    std::vector<const uint8_t*> marks_lost;   // the buffers of those whose copy could not be queued
    /// The checkpoint inside a chunk into `host` lacks a part (its copy could not be queued): the caller keeps none
    bool mark_lost(const void* host);
    /// How the read takes the caller's checkpoint after a part's first d tokens (feed's `marks`): `take(d, host)` is 1
    /// inside its chunk, into `host` (a pinned buffer of state_bytes()), 0 at a chunk's end there (the read's chunk, or
    /// decode forward, ends at it: `settles` says so), -1 not at all.
    using MarkTake = std::function<int(int64_t d, uint8_t*& host)>;
    struct PartMark {   // a checkpoint taken inside a chunk: after the part's first d tokens, into `host`
        int64_t d = 0;
        uint8_t* host = nullptr;
    };
    /// Those of `in` after the part's first a tokens and up to its b-th, as the rows of a chunk that starts there
    static std::vector<Rows::Mark> marks_in(const std::vector<PartMark>& in, int64_t a, int64_t b);
    bool logits_held = false;   // the state came from a prompt's end: its logits are the decode rows' row 0
    size_t conv_bytes() const { return visits.size() * conv_floats * 4; }
    /// A visit's convolution inputs of a decode forward's rows (win_raw: conv_commit takes the states from them)
    size_t win_raw_floats() const { return (size_t) kMaxT * (size_t) m->g.conv_channels(); }
    /// Where a split's card's visits sit in the rings and the convolution states, in bytes (the arrays have each
    /// visit's place on either card): rings [r0, r1), states [c0, c1)
    struct SatSpan {
        size_t r0, r1, c0, c1;
    };
    SatSpan sat_span() const;
    size_t state_bytes() const { return ring_bytes + conv_bytes() + (size_t) m->g.n_vocab * 4 + 8; }

    // timing
    std::map<std::string, double> prof_ms;
    Clock::time_point prof_t;

    int nblocks() const { return (int) ((m->g.n_layers + m->g.res_block - 1) / m->g.res_block); }
    /// a block whose input differs from pass to pass: one inside the loop after its first
    bool varying(int b) const;
    float* blk_at(const Rows& R, int b, int pass) const;

    void make_rows(Rows& R, int cap, bool batch);

    // ---- parked conversations left on the cards: the prompt cache's copy of a conversation's cells (kv_copy) is not
    // made while the cells can stay where they are.  The full visits' arrays are several address ranges each (lots:
    // addresses alone, their memory mapped as a sequence grows): the live sequence writes one, and a conversation
    // that is parked keeps its lot - its cells neither copied nor moved - while the next sequence goes on in a free
    // one.  A conversation that leaves the park (kv_take) is the live sequence in its own lot again; one that lends
    // a start has it copied from its lot to the live one, on the cards.  The cell cards hold a lot's units in ranges
    // of that lot too, so a sequence parked with cells there leaves them with its account of them (its first cell on
    // the layers' cards, each unit's card) and has them back as they are.
    // A lot's ranges are a window of the context where cell cards take the older cells (CellRange: the whole
    // context's addresses a lot do not fit an RTX 3090's process at 1,048,576 tokens), which follows the sequence.
    // Who gives way where the layers' cards' VRAM is short (ensure): a lot no conversation is in; the newest cells of
    // the parked conversations that are not one of two in turns (stale: to the cache's buffer in RAM a unit at a
    // time, the one parked the longest first); the live sequence's own oldest cells, to the cell cards; and where
    // they take none, any parked conversation's.  Where every lot holds a conversation, the one parked the longest
    // goes to its buffer whole; where the cell cards are full, its units do.  Not with experts in RAM (--park-vram
    // 0: every copy to RAM at once).
    struct Parked {
        const uint8_t* host;      // the cache's buffer it stands for: a visit's K, then its V, each `held` cells long
        int64_t held;             // the conversation's cells
        int lot;                  // the lot its cells are in
        int64_t ncard;            // the cells [0, ncard) are on the cell cards (`units`),
        int64_t from;             // [ncard, from) in the buffer,
        int64_t upto;             // [from, upto) in its lot, and [upto, held) in the buffer
        int64_t top;              // (its lot has memory as far as this)
        std::vector<int> units;   // unit u -> its card: the sequence's unit_card when it was parked
        uint64_t stamp;           // the parkings before it
        uint64_t req;             // the request it was parked in
        bool quick;               // it came back within kQuick requests the last time it was parked
    };
    std::vector<Parked> parked;
    int lots = 1, lot = 0;                // the lots the arrays have, and the live sequence's
    int64_t lot_span = 0;                 // the positions a lot's ranges have addresses for
    uint64_t park_stamp = 0, req_n = 0;   // (req_n: the requests so far, the server's count)
    bool lot_quick[kLots] = {};           // the conversation in a lot came back quickly the last time
    const uint8_t* taking = nullptr;      // the buffer of the conversation that leaves
                                          // the park with the next kv_copy (kv_take)
    // The conversation the live sequence left in its lot at the last park, until the sequence has cells again (a
    // copy in from RAM or the disk tier, a reset).  The cache may go on with the live one from a checkpoint all the
    // same (another conversation that keeps its start drops a sixteenth of it): the sequence, in a free lot now, then
    // takes the cells before it from that lot (live_cells).
    const uint8_t* left_in_lot = nullptr;
    // A parked conversation's last checkpoint image (the rings and the convolutions' states; what `snap` holds when
    // it is parked) kept on the cards beside its lot - each card its own visits' part - for its return: a state the
    // cache brings back from that checkpoint then comes from there instead of through the links
    // (LAMINA_INK_LOT_IMAGE=0: through them).  Given up first where VRAM is short.
    struct LotImage {
        uint8_t *here = nullptr, *there = nullptr;   // this card's part, the split's card's
        const uint8_t* host = nullptr;               // the conversation's buffer (kv_copy's)
        const uint8_t* ck = nullptr;                 // the checkpoint's buffer
        int64_t pos = -1;                            // its position (-1: none)
    } lot_img[kLots];
    const uint8_t* snap_dst = nullptr;   // the checkpoint buffer the last image in `snap` went to, and its position
    int64_t snap_pos = -1;
    bool img_on = true;
    int img_take = -1;   // the lot whose image the next state_load may take (kv_copy's take)
    size_t img_here_bytes() const { return ring_bytes + conv_bytes(); }
    size_t img_there_bytes() const;
    /// The last checkpoint image, of the conversation parked in lot l now (its buffer `host`), into that lot's image
    /// (where VRAM allows)
    void image_keep(int l, const uint8_t* host);
    /// A returning conversation's state at `pos` from its lot's image (the logits from its buffer's tail, as
    /// state_copy brings them): false where it has none there (state_copy then).  The image is spent either way.
    bool image_load(int64_t pos, const uint8_t* host);
    /// After a state's rings and convolution states, queued on `st` (`ok`: so far without a failure): the logits
    /// `host` holds after them where its flag says so (a prompt's end), then every copy waited for.  False where one
    /// failed.
    bool logits_back(const uint8_t* host, bool ok);
    /// The images' VRAM back to the driver (where the cells need it): true where there was some
    bool image_give();
    bool park_here = true;
    Parked* parked_of(const uint8_t* host);
    /// The bytes of `n` cells of every full visit on this card (`there`: on a split's card)
    uint64_t array_bytes(int64_t n, bool there) const;
    /// No conversation is in lot l
    bool lot_idle(int l) const;
    int lot_free() const;
    static constexpr int64_t kCardSlots = 65536;   // cells a lot's ranges on a cell card start with addresses for
    /// The cells every lot holds on a card
    int64_t card_held(const Card& c) const;
    /// The live lot's ranges on the card have addresses for `slots` cells: where they do not, ranges of twice the
    /// size (no more than the card holds) with their memory moved into them, 72 us a chunk.  False: none reserved.
    bool card_slots(Card& c, int64_t slots);
    /// The memory of the cells past `keep` in a lot's ranges on a card goes back to the driver
    void card_free(Card& c, std::vector<std::unique_ptr<lamina::core::VmmRange>>& k,
                   std::vector<std::unique_ptr<lamina::core::VmmRange>>& v, int64_t keep);
    /// The live sequence writes lot l from here: the arrays the kernels read and the memory calls map, and on the
    /// cell cards the ranges of that lot's units
    void lot_use(int l);
    /// Lot `l`'s graphs and segments dropped: the cells they read moved
    void drop_lot(int l);
    /// The live lot's window starts at chunk `b` from here: its memory keeps its place in the context (moved in the
    /// ranges: 72 us a chunk), the kernels' pointers follow, and the graphs captured on the old ones are gone
    void window_to(int64_t b);
    /// The live lot's window holds the cells [a, b): where it does not, it moves to start a quarter of its span before
    /// `a`.  False: they are more than a window.
    bool window_for(int64_t a, int64_t b);
    /// The VRAM lot l has mapped on this card
    uint64_t lot_mapped(int l, bool there) const;
    uint64_t lot_mapped(int l) const { return lot_mapped(l, false) + (sat ? lot_mapped(l, true) : 0); }
    /// Lot l's memory from the first chunk that starts at or after cell `a` on goes back to the driver
    void lot_release(int l, int64_t a);
    /// This card's VRAM that gives way to the live sequence: what the lots no conversation is in have mapped, and the
    /// parked conversations' cells in theirs
    uint64_t room_bytes(bool there) const;
    /// The chunks the live lot's arrays lack in [c0, c1) on this card (every array of a card has the same ones)
    int64_t holes(int64_t c0, int64_t c1, bool there) const;
    /// The cells [at, at + n) of every full visit between lot l and `host`, a buffer of `held` cells an array (`in`:
    /// into the lot); or, with `to`, from lot l to that lot on the cards
    bool lot_copy(int l, int64_t at, int64_t n, uint8_t* host, int64_t held, bool in, int to = -1);
    // ---- copies between the cards and host buffers in RAM (a parked conversation's): each card's on a thread of its
    // own, all at once - a copy from pageable memory holds the thread that issues it - and through a pinned stage of
    // two halves (xfer_mode 2), the card's copy of one half beside the host's of the other (LAMINA_INK_XFER=0: one
    // copy after the other on this thread; =1: the threads without the stage)
    struct Xfer {
        int dev;
        cudaStream_t s;
        uint8_t* d;
        uint8_t* h;
        size_t n;
        bool to_host;
    };
    static constexpr size_t kXferHalf = 8ull << 20;
    int xfer_mode = 2;
    std::map<int, uint8_t*> xfer_pin;   // a card's stage: two halves of kXferHalf, pinned
    bool host_xfer(const std::vector<Xfer>& xfers);
    [[noreturn]] void parked_lost();
    /// A parked conversation's cells [a, r.upto) out of its lot, to the cache's buffer; their memory goes back
    void parked_top(Parked& r, int64_t a);
    /// A parked conversation's units of the cell cards to the cache's buffer (units_copy: a copy of them); their
    /// memory on the cards goes back
    void units_out(Parked& r);
    void units_copy(const Parked& r);
    /// The live sequence goes on from a cut at `cells` within the bias table's reach of its units' end (before it or
    /// after): the layers' cards hold its cells from the first, as a sequence that grew to there would (the layout the
    /// same text read anew has), the cell cards' units copied back and given up.  False: the layers' cards have no
    /// room for them (the units stay).
    bool units_home(int64_t cells);
    /// The cell cards are full: the units of the conversation parked the longest go to its buffer.  False: no parked
    /// conversation has any.
    bool units_give();
    /// A parked conversation keeps its cells on the layers' cards, and the live sequence moves its own oldest ones to
    /// the cell cards for the room, while it is one of two that take turns: it came back within kQuick requests the
    /// last time, and was parked fewer than kStale requests ago.  Any other gives its newest cells way to RAM first
    /// (a session that ended, a subagent's parent: a sequence's cells on the cell cards stay there for its life -
    /// their scan's round trip a token, the card's clocks - which a few switches do not pay for).
    static constexpr uint64_t kQuick = 2, kStale = 4;
    bool stale(const Parked& r) const { return !r.quick || req_n - r.req >= kStale; }
    /// A parked conversation's cells all to the cache's buffer: the cell cards' units, its lot's
    void parked_all(Parked& r);
    /// The conversations whose cells are all in their buffers are the cache's alone again: their lots are free
    void parked_trim();
    /// The layers' cards' VRAM the parked conversations' cells hold: a unit of them, the newest of the conversation
    /// parked the longest, to the cache's buffer - of those not asked for lately, or with `fresh` of any.  False: no
    /// such cells.
    bool parked_room(bool fresh = false);
    /// LAMINA_INK_STAGE_LOG: the lots after a conversation left or took one - the MiB each has mapped on the layers'
    /// cards, the live one starred
    void lots_say(const char* what, int64_t cells);
    /// A lot no conversation is in gives its memory back.  False: none has any.
    bool lot_give();
    /// The cache's buffer `host` is gone, or written anew
    void parked_drop(const uint8_t* host);
    /// Memory for the live lot's cells [a, b) of every full visit where they have none (the units that come back from
    /// the cell cards, or a start a conversation lends): the VRAM as ensure finds it, short of moving cells to the
    /// cards.  False: there is none.
    bool cells_map(int64_t a, int64_t b);

    // ---- a chunk's attention (attn_tc_kernel): its blocks, and the segments its cells are scored in
    int tc_segs = 0;   // (LAMINA_INK_TC_SEGS: that many segments, a test's)
    /// this card's SMs (called with it current)
    int main_sms();
    /// its compute capability's major number (8: RTX 30 and 40, 12: RTX 50)
    int main_arch() { return main_sms(), main_arch_; }
    /// The chunk attention's warps a block (16 rows each) on a card of compute capability `arch`, for a full
    /// application or a window one: with q8_0 cells eight and four more that fetch the next tile and widen it while
    /// the eight score this one (tc_prods) - a full application's on every card, a window one's on the cards before
    /// the RTX 50s (4,096 rows over 86K cells: 97.9 -> 79.8 ms on an RTX 3090, 66.1 -> 56.1 on an RTX 5070 Ti, whose
    /// window applications keep four warps: 1.12 against 1.27 ms); FP16 cells four (eight lose 0.3-1.1% on an RTX 3090,
    /// a tenth on an RTX 50).
    int tc_warps(int T, int arch, bool window) const;
    int tc_prods(int arch, bool window) const { return kv_q8 && tc_prod && (!window || arch < 10) ? 4 : 0; }
    /// rows of partial sums the segments of a chunk write at most, on a card of `sms` SMs
    static int seg_rows_of(int sms, int n_head) { return 640 * std::max(sms, 1) / n_head + 64; }
    int seg_cap() { return seg_rows_of(main_sms(), (int) m->g.n_head); }
    /// The segments T rows' cells are scored in on a card (of `arch`, `sms` and `seg_rows`; else this one): more
    /// blocks than the rows and heads make, so that a few rows fill the card too - five blocks an SM over 16,384
    /// cells or more (the blocks end apart: the last ones alone would leave SMs idle), one and a quarter over 4,096
    /// or fewer (a block's start and end cost a short range more), a segment eight tiles at least
    int tc_segments(int T, long long cells, bool window, int arch, int sms, int seg_rows) const;
    int tc_segments(int T, long long cells, bool window);
    void tc_launch(const ik::TcIn& a, int n_seg, cudaStream_t s, int arch);

    // ---- a chunk's rows: how many (prefill, up to prefill_max while free VRAM holds them), their buffers on each
    // card, given up to the cells and taken back
    bool elastic() const { return prefill > 0 && prefill_max > prefill; }
    int chunk_most() const { return elastic() ? prefill_max : prefill; }
    /// VRAM a chunk's buffers take a row, as measured (896 MiB at 1,024 rows, the products' scratch and MMQ's
    /// buffers among them: 0.753 MiB a row; with the drafter the rows' mixes of the target's states and their context
    /// projections too)
    uint64_t chunk_bytes(int rows) const { return (uint64_t) rows * ((771ull + (sp ? 52 : 0)) << 10); }
    static constexpr int kStageRows = 2048;   // the rows a staged stretch's chunk grows to at most
    /// A split's prompt chunks run in stages (not while the steps are timed or probed, which wait after each)
    bool staged() const { return m->sat_dev >= 0 && stages_on && !prof && !nan_probe && !xrow_on; }
    /// The sets of chunk rows the first card holds: two where a split's chunks run in stages
    uint64_t chunk_sets() const { return staged() ? 2 : 1; }
    /// The first card's bytes of chunk rows at that size: the second set exists up to the staged size
    uint64_t chunk_bytes_here(int rows) const { return chunk_bytes(rows) * (rows <= kStageRows ? chunk_sets() : 1); }
    /// A chunk's partial sums of the cells on cards (the cards are known by then), in the current card's rows `R`
    void chunk_parts(Rows& R, std::vector<void*>& devs);
    /// The chunk's buffers for `rows` rows
    void chunk_alloc(int rows);
    /// They are freed (the stream idle); a prompt's logits they held move to the decode rows' first
    void chunk_free();
    /// A card's chunk buffers (VRAM and pinned memory, the current card's) out of the run's lists, back to the driver
    static void bufs_free(std::vector<void*>& dev, std::vector<void*>& pin);
    void chunk_set(int rows);
    /// The mapping chunks ensure(n) maps on this card (`there`: on the split's card), its visits' ranges each
    int64_t cells_chunks(int64_t n, bool there);
    /// ensure(n) would find its VRAM on this card with `extra` more bytes of it taken (fewer: freed); a split's card
    /// has its own check (chunk_fit)
    bool cells_fit(int64_t n, int64_t extra);
    /// `bytes` of this card's VRAM free above the reserve, with experts in RAM: the spare chunks go back to the
    /// driver, then the coldest experts give way.  False: the ones left are in VRAM alone.
    bool ram_room(uint64_t bytes);
    /// Before a chunk of a part with `left` tokens to read: the rows its buffers hold (chunk_cap).  `whole`: beside
    /// the cells of all those tokens (a staged stretch maps them before its first chunk), not of one chunk's.
    void chunk_fit(int64_t left, bool whole = false);
    /// A grown chunk's buffers give their VRAM back to the cells.  False: they hold no more than prefill's rows, or
    /// a part's chunks are under way.
    bool chunk_give();
    /// A part is read, with experts in RAM: a grown chunk's VRAM is the experts' again before the tokens after it
    void chunk_back();

    /// Whether a prompt chunk's products have their MMQ kernels on this GPU: "" or why not
    std::string batch_problem();

    // ---- the start: the switches, the split's card, the RAM experts, the chunk buffers, the visits, the prompt
    // cache's buffers, the context's size, the lots, the cell cards
    void init(const Model& model, int64_t max_ctx, bool q8, bool grow_cells, size_t reserve_bytes);

    /// The environment's switches (LAMINA_INK_*): the profiles, the probes, a prompt's rows through
    /// the decode's forwards, the products' and the interleaved rows' choices, the lots' images, the copies' mode, the
    /// lookahead
    void read_switches();

    /// The split's card: its stream, its decode rows' buffers, its products' interleaved copies, its clocks (tc_here
    /// and il_min: init's choices of the tensor-core products and the interleaved projections, asked of the card
    /// current)
    void make_sat(const std::function<bool()>& tc_here, const std::function<int(int)>& il_min);

    /// The experts in RAM: each layer's slots and the start's heat (the ranking's order), the CPU pool and its pinned
    /// rows, and on --expert-gpu, where it has room, a copy of every RAM expert for a decode forward's entries without
    /// a slot
    void make_ram_experts();

    /// A prompt chunk's buffers: none where a chunk's products have no kernel (prompts through the decode's
    /// forwards); fewer rows where this card alone holds the context and would hold less than asked (`max_ctx`)
    /// beside them; MMQ's contexts; with experts in RAM the experts' scratch, their uploads and the start's rates
    void make_chunks(int64_t max_ctx);

    /// The visits: their convolution states and the window visits' rings, on the card that runs each (the split's
    /// card's visits [v0, v1), its window visits [w0, w1) among all)
    void make_visits();

    /// The prompt cache's buffers: a checkpoint's image of the rings and states, its stream and events, the buffers
    /// of the checkpoints inside a chunk, on each card (made before the context is sized: VRAM the cells do not get)
    void make_cache_bufs();

    /// The context: what was asked (`max_ctx`), else what the free VRAM holds of the trained one (the full visits'
    /// cells), on this card, the split's and the cell cards; the decode rows' partial sums, the cells' unit, whether
    /// they are mapped as they grow (`grow_cells`).  Returns the tokens whose cells the layers' cards hold (near_cap)
    int64_t size_context(int64_t max_ctx, bool grow_cells);

    /// The full visits' cells: a lot's ranges (the whole context, or a window that follows the sequence where cell
    /// cards take the older cells) and the lots after the first (the conversations parked on the cards)
    void make_lots();

    /// The cell cards' locks and buffers: the pinned rows a decode forward's scans take and give back, a chunk's on
    /// each card (and a staged run's second set), the units' pinned staging
    void make_card_bufs();

    // ---- the cell cards (--cell-gpus): their room, copies and scans, and a forward's segments around them
    /// A cell card: its stream, the address ranges of the cells it has room for, a decode forward's buffers.  Left out
    /// (with a line) where it has no room for a unit.
    /// (at: the card's place among --cell-gpus, its clocks' and its reserve's)
    /// `budget` (a split's own card, at = SIZE_MAX): the VRAM it has past its share of the cells, already above what
    /// it leaves free; no clocks of a cell card's
    void cards_add(int dev, size_t at, uint64_t per_pos, int64_t& on_cards, uint64_t budget = 0);
    /// cards_add's card `c` made, its device current: its room for cells, stream, event, clocks, address ranges and
    /// buffers; false where it has no room for cells (left out)
    bool card_make(Card& c, size_t at, uint64_t per_pos, uint64_t budget);
    /// A card's memory, address ranges, stream and events freed, the card current (left so): one kept or one
    /// card_make did not finish
    void card_free(Card& c);
    /// A card that scores nothing: its sums say so (s = 0)
    void card_empty(Card& c);

    /// The oldest unit of cells the layers' cards hold to a cell card: the one whose cells take the least to score
    /// (the fewest: the cards score side by side), of those with room.  False: no card has room, or the cells kept
    /// would be closer to a row than the bias table reaches.
    bool evict();
    /// A card's slot of unit u: the units of that card before it
    int64_t unit_slot(size_t u) const;
    /// `bytes` of one array between a card's range (at `cell`: the live lot's, or the one given) and pinned or pageable
    /// host memory, waited for
    void card_copy(Card& c, size_t fi, int side, int64_t cell, uint8_t* host, size_t bytes, bool to_host);
    void card_copy(Card& c, lamina::core::VmmRange& range, int64_t cell, uint8_t* host, size_t bytes, bool to_host);
    /// The sequence is to continue from `pos`: where the cells within the bias table's reach before it are on cards,
    /// their units come back to the main card, and the cards drop every unit from there on (the main card's cells past
    /// `pos` are stale either way).
    void cards_rewind(int64_t pos);
    /// The cards hold nothing, the main card's cells start at position 0 again (a new sequence)
    void cards_clear();
    /// A decode forward's q and -sink (pinned) to every card that holds cells, its scan of full visit `fi` queued there
    /// and its sums on their way to pinned memory
    /// `after`: an event the cards wait for first (q's copy to pinned memory, queued and not yet run)
    void cards_scan(int fi, int T, cudaEvent_t after = nullptr);
    /// The same for a chunk of T rows: its q and -sink to the cards, each one's partial sums over its cells queued
    void cards_scan_chunk(int fi, int T);
    /// Every card's sums are in pinned memory: one spin over their events (in a staged run the other driver has the
    /// host's work meanwhile)
    void cards_wait();
    /// A forward with cells on cards, at a full visit: the launches so far run (as a graph segment of their own while
    /// one is captured), the rows' q and -sink are in pinned memory, and the cards start their scans
    void seg_end(int fi, int T);
    /// A decode forward's scan of a visit's cells on stream `s`: every row's in one launch on the tensor cores
    /// (attn_rows_kernel), each row's sums what they are when it is scored alone
    void scan(const ik::AttnIn& at, int T, cudaStream_t s);
    /// The cards' sums are in pinned memory: the next segment takes them
    void seg_begin();

    // ---- the full visits' cells, mapped as the sequence grows
    /// Memory for the full visits' cells up to position n, in the live sequence's lot: where the main card has none
    /// left above its reserve, its oldest cells move to a card first.  False: neither holds them.
    bool ensure(int64_t n);

    // ---- experts in RAM: the slots
    /// The slots' VRAM: the chunks mapped
    uint64_t slot_bytes() const;
    /// Layer l's slots of the card as the device reads them
    void slots_say(size_t l);
    /// Layer l keeps `to` of its slots: the coldest of its experts that RAM has leave, and one that stays moves out of
    /// a slot past them.  The moves are queued: the chunks go once the stream has run them (layer_chunks).
    void layer_shrink(size_t l, int to);
    /// Layer l's range is mapped as far as `to` slots reach (the chunks past them spare), and the device reads its
    /// slots as they are now.  The stream is idle.
    void layer_chunks(size_t l, int to);
    /// Layer l takes slots up to `to` (its range is mapped that far): the hottest of its experts off the card, their
    /// blobs from RAM, those in a row there in one copy
    void layer_grow(size_t l, int to);
    /// The experts RAM has, as (heat, layer * experts + expert): those on the card, or those off it
    std::vector<std::pair<float, int32_t>> by_heat(bool there) const;
    /// The coldest experts on the card leave it, whatever their layers, until `chunks` more chunks are spare.  False,
    /// and nothing changes: the ones left are in VRAM alone.
    bool give_way(int64_t chunks);
    /// The card has the hottest experts its VRAM holds: those its ranges have mapped, the spare chunks and the VRAM
    /// free above the reserve (--expert-cache at most).  At the start it fills the card; after a request the chunks
    /// the cells gave back take experts again, and slots move from a layer's cold experts to another's hotter ones
    /// (one on the card counts kSwapLead times its heat: it stays unless clearly colder).
    void place();
    /// Between forwards: where a layer's hottest expert off the card leads its coldest one on it (of those RAM has),
    /// the two change places - the slot is no one's while the blob
    /// is on its way.  The layers with the largest leads first.
    void adapt();
    /// The ranking the heat makes, written to --expert-profile-save: at a request's end once the time has passed
    /// (`now`: whenever routing was counted).  A pair's score is its share of the heat plus its share by the ranking
    /// the start had (Flash-Next's learned profile, the experts routed in general kept near the front after a run on
    /// one subject), both over all pairs rather than a layer's: the looped layers' heat counts each visit.
    void profile_write(bool now);
    /// The start's rates for a chunk's split: an upload's time a MB (64 MB of the RAM experts to the card), and each
    /// layer's CPU job of one row and of kMaxT (a few jobs of experts in RAM, random rows)
    void rates();
    /// LAMINA_INK_POOLBENCH=1: the CPU pool on a layer's experts in RAM, n experts of t rows each at a time (random
    /// rows): the time a set takes, an entry's share of it, the blobs' bytes a second
    void pool_bench();
    /// `need` more chunks can be mapped: spare ones, VRAM free above the reserve, else the experts give way
    bool chunks_room(int64_t need);
    /// A chunk's scratch holds the RAM experts of any one layer
    bool scratch_fit();
    int64_t scratch_chunks() const;
    /// The experts take the VRAM that is free again, and the scratch's chunks past a layer's RAM experts (the experts
    /// that come back leave it less to hold)
    void settle();
    /// After a request: the cells' chunks past what the state needs (two steps of room) and the scratch's past a
    /// layer's RAM experts go back to the experts; chunks none takes are freed
    void relax();
    /// What the RAM experts took of the decode forwards' routed entries since the last call (on the CPU, or on their
    /// card) and of the chunks', for a request's line
    std::string ram_summary();
    /// A decode forward with experts in RAM, behind visit v's experts: the launches so far run (as a graph segment of
    /// their own while one is captured), and the host computes the entries the card has no slot for
    void moe_cut(int v, int T);
    /// The bell's value once the copy behind a visit's routing has brought it (bell_h was -1 when that was queued)
    int bell_wait();
    /// Visit v's routed entries of T rows whose experts the card does not have: once the routing is in pinned memory
    /// (the bell), their rows by the CPU pool - the card computes the others meanwhile - and to the card, packed
    void moe_host(int v, int T);

    // ---- the steps
    bool nan_probe = false, nan_found = false;   // LAMINA_INK_NAN: the first non-finite value named
    int nan_visit = 0;
    void probe(const char* what, const float* x, size_t rows, size_t width);
    // LAMINA_INK_XROW: each visit's values under llama-eval-callback's names, for a comparison with llama.cpp's dump
    // of the same forward: the stream after the attention (ffn_inp) and after the MoE (l_out), its last row's first and
    // last three values and the rows' sum; q, K, V and (in a chunk) r, the first and last three of each dimension
    bool xrow_on = false;
    std::vector<float> xrow_h;
    void xrow(const char* what, int v, const float* x, int T);
    void xten(const char* what, int v, const float* x, int T, int H, int W);
    // LAMINA_INK_PROF=2: an event behind each launch, read once the forward is through (prof_collect): the device's own
    // times, nothing waited for in between
    std::vector<cudaEvent_t> prof_ev;
    std::vector<const char*> prof_name;
    size_t prof_n = 0;
    void prof_mark(const char* what);
    void prof_start();
    void prof_collect();
    // LAMINA_INK_DUP="name:n": the launch of that name issued n more times (its cost in the graph, by difference)
    std::string dup_name;
    int dup_n = 0;
    /// A named launch (LAMINA_INK_PROF=2 times it)
    template <class F> void run(const char* what, F&& launch) {
        launch();
        if (dup_n > 0 && dup_name == what)
            for (int i = 0; i < dup_n; ++i) launch();
        if (prof_level == 2) prof_mark(what);
    }
    /// A step's launches are queued
    void tick(const char* what);
    /// a.n inputs' norms of T rows: a block a row, or for a chunk's rows (no q8_1 image) a warp a row
    void norm(const ik::NormIn& a, int T, bool rows);
    /// A part of a step, timed apart at level 3 (the step's own name then holds what follows its last part)
    void tick_part(const char* what);
    /// A row kernel's threads: one a four values of the stream's row
    unsigned row4() const { return (unsigned) ((m->g.n_embd / 4 + 31) / 32 * 32); }
    void copy(float* dst, const float* src, size_t n);
    /// y[t] = W x[t] for T rows: x as q8_1 images (xq), or as floats (xf) for a BF16 matrix
    void mm(const Mat& W, const K::BlockQ8_1* xq, const float* xf, float* y, int T);
    /// The same for a chunk's T rows: MMQ over the rows' image for W's layout, made once an input (`input` 0-2 the
    /// attention's inputs, 3 its output)
    void mmb(Rows& R, const Mat& W, int input, const float* xf, float* y, int T);
    void mix(const float* const* blks, int nb, const float* cur, const float* queries, int nq, float* out, float* cur_n,
             int T);
    ik::MixIn mix_in(const float* const* blks, int nb, const float* cur, const float* queries, int nq, float* out,
                     float* cur_n, int T) const;
    /// (`with`: the norm of each query's mix as that input, in the same launch - a decode forward's sublayer without
    /// the loop's gate)
    void mix_launch(const ik::MixIn& a, const ik::NormIn* with = nullptr);
    /// The loop gates' h of a.n inputs: a block four of a row's outputs where several rows run (a window of drafts:
    /// 0.8% a window), one where a row is alone (four lose 0.4% there) - the same sums.
    void ctrl_h(const ik::CtrlIn& a, int T);
    void ctrl_apply(const ik::CtrlIn& a, int T);
    /// C [T][m] = B's rows [T][k] against A's rows [m][k]: c[t][i] = A[i] . b[t] (a chunk's float products)
    void gemm(Rows& R, const float* A, int m_, int k, const float* B, int T, float* C);
    /// A chunk's loop gate of one input: out = (1 - tanh(F h)) u + tanh(G h) m, h = D [u / rms(u); m / rms(m)].  At
    /// the model's rank of 64 in three launches (gate_h_part_kernel, gate_h_join_kernel, gate_apply_rows_kernel): u
    /// and m read twice, h the only array between them; else as three products (z = the rows over their rms, h, F h
    /// and G h written and read back).
    void ctrl_batch(Rows& R, const float* u, const float* msg, const float* Dm, const float* G, const float* F,
                    float* out, int T);
    void conv_keep(float* state, const float* raw, int n, int T);
    // ---- the checkpoints inside a chunk: a visit's parts through the current card's MarkBufs
    /// The next device buffer of a window visit's ring, once its last copy to the host has landed (waited for on the
    /// stream)
    int mark_ring(MarkBufs& b);
    /// Mark k's device buffer of a visit's convolution states, the same way
    float* mark_conv(MarkBufs& b, size_t k);
    /// `bytes` of a device buffer to the checkpoint buffer `host` at `at`, on the card's snapshot stream behind the
    /// stream's work; `freed` behind that copy
    void mark_out(MarkBufs& b, uint8_t* host, size_t at, const void* from, size_t bytes, cudaEvent_t freed);

    /// No upload ahead is in flight or waits for its application (before the scratch moves, and between chunks)
    void ahead_drop();
    /// The last application's uploads and products are through.  From 24 MB (fewer are their start more than their
    /// rate) the link's rate is the best of the uploads' and the start's - a link at rest is slow when the start
    /// measures it; the products' time into its running mean.
    void up_rate();
    /// The experts of a layer the scratch can take
    size_t scratch_cap(const Layer& L) const;
    /// Visit nv's RAM experts go up to its end of the scratch: the ones the chunk before routed most first, as many
    /// as the link carries in ahead_k times the card's time for an application's products and the current
    /// application's block leaves room for
    void ahead_send(int nv);

    /// A chunk's entries grouped by expert on the card, every expert in its own slot (group_kernel): the bounds,
    /// token rows, outputs and experts the host's grouping writes, the FP16 tiles' list (n_ent / 64 + E long, its tail
    /// tiles of no entries) and the experts' addresses.  The host then waits for the application before the last
    /// one's grouping: it stays a queue of two applications ahead of the card.
    void group_on_card(Rows& R, const Layer& L, int T);

    /// A chunk's routed entries through their experts: R.rows [T * top_k][N] without the down rows' scales.  v: the
    /// visit (its RAM experts sent ahead; the next visit's are sent from here).
    void experts_batch(Rows& R, const Layer& L, int T, int v);

    /// Visit v over T rows of R at positions p0 ..: x in, x out
    void visit(int v, int T, Rows& R, int64_t p0);

    /// The final normed state of rows [r0, r0 + T) of R's last forward, into R.nrm's rows [0, T) (`image`: with their
    /// q8_1 image in R.img; `rows`: by the chunks' kernel)
    void head_norm(Rows& R, int r0, int T, bool image, bool rows);
    /// The head's logits of n normed rows (`q8rows`: their q8_1 image) into R's logits rows [0, n), softcapped, a row
    /// with a non-finite one marked
    void head_logits(Rows& R, const K::BlockQ8_1* q8rows, const float* nrm, int n);

    /// The logits of rows [r0, r0 + n) of R's last forward, into its logits rows [0, n)
    void head(Rows& R, int r0, int n);

    /// With the drafter: every row's final normed state (the last of the states it reads) and the rows' context cells,
    /// then the logits of the last n rows
    void head_all(Rows& R, int T, int n);

    /// A token's embedding row as the first layer reads it (normed by the embedding's weight)
    void embed_row(int32_t tok, float* row);
    /// T tokens' rows at positions p0 .., in R.emb_h: a token's embedding, normed; a picture's cell its row as the
    /// image encoder gave it
    void embed(Rows& R, const int32_t* tok, int T, int64_t p0);
    // pictures (--vision): the request's rows while its prompt is read
    bool vision = false;
    const ImgReq* img = nullptr;

    // ---- the drafter
    /// A pair's cosine and sine for rows at positions p0, p0 + 1, ..: cs_h [T][D / 2][2] (in doubles: a position past
    /// a million leaves a float no angle)
    void rope_rows(float* cs_h, int64_t p0, int T);
    /// The drafter's buffers, its rings and the head's product (before the context is sized: VRAM the cells do not get)
    void spark_init();
    /// A tapped state of T rows into the mixes of R
    void spark_tap(Rows& R, int k, int T, const float* x);
    /// The rows' context cells of every drafter layer from their mixes, and the head's context of each row (a chunk:
    /// of its last)
    void spark_inject(Rows& R, int T);
    /// A forward or a chunk wrote the context cells of positions [p0, p0 + T)
    void spark_wrote(int64_t p0, int T, bool is_chunk);
    /// The state's text is another one from position `at` on
    void spark_cut(int64_t at);
    /// The head's steps for the block's rows [i0, i1]: the target's head over them, then a draft a row while the
    /// drafts' joint probability stays at the floor (out: a token and its probability's bits a step, -1 from where
    /// they ended)
    void spark_steps(int i0, int i1);
    /// A block's launches: [the token, masks] through the layers, then the first draft, or the first `n1`
    void spark_launches(int n1 = 1);
    /// Up to `n` drafts after x, the token the state does not hold yet (at pos()): a block through the drafter, a draft
    /// while the drafts' joint probability under its head stays at or above `min_p`.  None where the rings do not hold
    /// the context up to the position before (a state brought back from a checkpoint or the park: the next forward
    /// writes it).
    std::vector<int32_t> spark_draft(int32_t x, int n, float min_p);

    // ---- a pass's step record; a split's two cards (the one the launches go to, the rows that cross between
    // them, the host's turns while one waits) and its chunks in stages
    /// The step record of T rows at p0 ..
    void steps(Rows& R, int64_t p0, int T);
    /// The card the next visits run on: its stream and its buffers are the engine's from here
    void use_card(bool there);
    /// The rows that carry the state into visit v, in `R`: the stream and the block inputs made before its layer, and
    /// in the loop what its later visits read - the loop's input where a pass starts from it after this, and past the
    /// first pass the pass before's block inputs and output (its messages')
    int carry_list(const Rows& R, int v, float** buf) const;
    /// The rows a crossing carries at most (the buffers between the cards hold as many)
    int carry_most() const;
    /// The forward goes on at visit v on the other card: what is queued here ends (a graph's segment where one is
    /// captured), the rows that carry the state are packed, copied over and unpacked there
    void cross(Rows& R, int T, int v);
    /// This card's stream has run up to event `ev`, the other driver of a staged run taking the host meanwhile
    void event_wait(cudaEvent_t ev);
    /// This card's stream has run what was queued.  In a staged run the other card's driver has the host's work
    /// meanwhile, and this card is the current one again after.
    void stream_wait();
    /// The driver that runs is the split's card's in a staged run: the cell cards' rows of its own
    bool second() const { return staging && at_sat; }
    /// Before a staged stretch: the cells of the next `n` tokens, mapped as a sequence that grows a unit at a time maps
    /// them (a conversation written back from its park grows so: the same cells are on the cards at a length either
    /// way, and it goes on as it would have).  It stops where a step would move cells within reach of the real end, or
    /// finds no VRAM: `mapped` says how far it came.
    void ensure_ahead(int64_t n);
    /// The first card's set of chunk rows chunk k takes
    Rows& stage_rows(int k) { return (k & 1) != 0 ? P2 : P; }
    /// A chunk's first stage, on the first card: its rows in, the visits before the split, and the rows that carry
    /// the state to pinned memory once the chunk before has taken its own from there
    void stage_a(Rows& R, int T, int64_t p0, int par);
    /// Its second, on the split's card (that card's driver, the card current): the rows from pinned memory, the
    /// split's visits, and the rows back once the chunk before's are taken.  `Rm`: the chunk's rows on the first card
    /// (its step record's pinned copy).
    void stage_b(const Rows& Rm, int T, int64_t p0, int par);
    /// Its third, on the first card: the rows back from pinned memory (c_in), then the visits after the split and
    /// the head (c_rest)
    void stage_c_in(Rows& R, int T, int par);
    void stage_c_rest(Rows& R, int T, int64_t p0, int n_head);
    /// The split's card's driver: a chunk's second stage at a time, as the first card's driver posts them
    void stage_worker();
    /// How many of the `left` tokens up to a part's next cut are read as one staged stretch: a split whose first card
    /// has the second set of rows; as far as the layers' cards hold the cells themselves, and with cells on cell
    /// cards kFarStretch tokens - the cells that leave for the cards do so before a stretch (ensure, both cards
    /// idle), so `lo` stays through it.
    int64_t stage_span(int64_t left);
    /// `n` tokens (a part's, from its token `at0` of `total`) as chunks in stages.  0, -1 when `progress` said stop
    /// (the chunk under way then is read to its end first), -2 without cells; `done`: the tokens read.  `settles(d)`:
    /// the caller takes the state after the part's first d tokens (a checkpoint) when `progress` tells it of them: its
    /// image is taken stage by stage (image_part) with the next chunk under way, and where there is no image to take it
    /// into no chunk starts before the one that ends there is through.  `inside`: the checkpoints taken inside the
    /// chunks (feed's), each chunk's in its rows.
    int stage_run(const int32_t* tok, int64_t n, int64_t at0, int64_t total,
                  const std::function<bool(int64_t)>& progress, const std::function<bool(int64_t)>* settles,
                  const std::vector<PartMark>& inside, int64_t& done);
    /// A checkpoint's image where the next chunk is under way before the one it follows is through: each card's
    /// visits' rings and states into that card's image behind the stage that leaves them - 0: this card's visits
    /// before the split's (before the next chunk's are queued), 1: the split's card's, 2: this card's after them.
    /// snap_state sends the image on (`imaged`).
    void image_part(int part);
    // ---- the forwards: a pass's launches, the rows a window keeps, a decode forward, a chunk, a prompt's feed
    /// The packed rows are in pinned memory once this card's stream is through; the other card is the current one
    /// after, and its segment takes them from there (a copy between the cards' own memory took 1.1 ms a crossing
    /// here, cudaMemcpyPeerAsync; outside the streams, cudaMemcpyPeer, it returned before the rows were there)
    void carry(bool there);
    /// A forward's launches: the rows and the step record from their pinned copies, every visit, the head's rows; with
    /// `commit` the convolutions' states after a decode forward of several rows (without: keep() takes them)
    void launches(Rows& R, int T, int n_head, int64_t p0, bool commit);
    /// Every visit's convolution states after the first `rows` rows of the last decode forward of several
    void conv_commit(int rows);
    /// The window's first `a` rows stay: the sequence ends after them
    void keep(int a);
    /// T tokens at the sequence's end through every visit; the logits of the last n_head rows.  False: no cells left.
    /// `window`: the rows stay as far as keep() says (a token and its drafts).
    bool forward(const int32_t* tok, int T, int n_head, bool window = false);
    /// T tokens of a prompt as one chunk (T <= chunk_cap); the last one's logits with `logits`.  False: no cells left.
    bool chunk(const int32_t* tok, int T, bool logits);

    /// `n` prompt tokens; the last one's logits are row 0.  `marks` (ascending, in this part's tokens): the caller's
    /// checkpoints, each decided by `take` as the read comes to it - inside a chunk while chunks read the part there,
    /// else a chunk or a decode forward ends at it.  0, -1 when `progress` said stop, -2 without cells.
    /// `settles(d)`: the caller takes the state after the part's first d tokens at a chunk's end (a checkpoint): a
    /// split's staged chunks start none past it before it is whole.
    int feed(const int32_t* tok, int64_t n, const std::function<bool(int64_t)>& progress,
             const std::vector<int64_t>* marks = nullptr, const MarkTake* take = nullptr,
             const std::function<bool(int64_t)>* settles = nullptr);

    void host_logits(int row, std::vector<float>& lg);

    // ---- the request's sampler: the device's chain (lamina/program/head_sampler.hpp), a token from each head row.  A
    // row's draw is Philox(seed, the position its token takes), so a window's rows draw what a row at a time would.
    lamina::kernels::SamplerParams smp;
    lamina::program::HeadSampler sampler{kMaxT};
    lamina::program::BiasRow logit_bias;   // a request's logit_bias, the row sampler's picks add
    /// A request's chain from now on, its logit_bias a row on the head's GPU (the first card's, current from then on):
    /// false where that GPU refuses it (why in err)
    bool sampling(const lamina::program::Sampling& q, std::string& err) {
        smp = lamina::program::sampler_params(q);
        if (const cudaError_t e = cudaSetDevice(main_dev); e != cudaSuccess) {
            err = std::string("logit_bias: cudaSetDevice failed: ") + cudaGetErrorString(e);
            return false;
        }
        return logit_bias.set(q.bias, m->g.n_vocab, smp.logit_bias, err);
    }
    /// A token from each of the last head's first `rows` rows, into out: row t's is the one at position `at + t` (its
    /// draw's number) and follows tail[0..n_tail), then win[0..t] (the penalties' history; `win` null: the tail alone,
    /// one row).  -1 where a row's logits hold a non-finite one.
    void pick(int rows, int64_t at, const int32_t* tail, int64_t n_tail, const int32_t* win, int32_t* out);

    // ---- the sequence's start, and the state to and from the prompt cache's buffers
    void reset();
    /// A state restored at `pos` (the cache's state_load): where the live sequence left its conversation in its lot
    /// just before and nothing has been copied into the free lot it went on in, the cells before `pos` come from that
    /// lot, as a start a parked conversation lends (else the full visits would read that lot's memory as it was).
    bool live_cells(int64_t pos);
    /// A split's rings and convolution states between the two cards and `host`, now: each card's own visits' bytes,
    /// the two cards' copies under way at once (the first card's arrays whole took the other's visits' three quarters
    /// through its own link too: 30 ms an image on four lanes where its own part takes 8)
    bool state_io(uint8_t* host, bool out);
    /// A checkpoint of the state the queued work leaves (a chunk's end at `pos`; `end`: the prompt's, with the logits
    /// its read left): into the image behind that work, then to `host` (state_bytes()) on the snapshot stream.
    /// Nothing is waited for but an image still on its way, by the stream.  A `host` that is not pinned gets the image
    /// through snap_via (snap_wait).
    bool snap_state(uint8_t* host, bool pinned, bool end, int64_t pos);
    /// The images' copies have landed, a pageable buffer's contents are in it (before the cache reads, reuses or
    /// frees a buffer).
    void snap_wait();
    /// The state into `host` (state_bytes(), no logits with it) or from it, now.  One loaded from a prompt's end brings
    /// its logits back (logits_held).
    bool state_copy(uint8_t* host, bool to_host);
    /// A parked conversation's bytes for `cells` positions: the full visits' K and V
    uint64_t kv_bytes(int64_t cells) const;
    /// The full visits' first `cells` cells between the device and `host`, a copy of `held` >= cells cells (a visit's
    /// K, then its V, each `held` cells long)
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host);
    /// The full visits' cells [from, to) of the live sequence between the cards and `host`, laid out as a copy of cells
    /// [from, held) (kv_copy's for from 0: a visit's K, then its V, each held - from cells long) - the disk tier's
    /// blocks.  Out: the cell cards' units in the range, then the layers' cards' cells; in: as a sequence that grows (a
    /// range from 0 clears the cell cards first, ensure moves what the layers' cards have no room for to them again).
    bool kv_range(int64_t from, int64_t to, int64_t held, uint8_t* host, bool to_host);
    /// Cells [from, to) of a copy of `held` cells (kv_copy's layout) into `out`, laid out as kv_range lays them out.
    void kv_pack(int64_t from, int64_t to, const uint8_t* copy, int64_t held, uint8_t* out) const;
    /// The parked copy `host` with all its cells: those its lot and the cell cards still hold to the buffer (the disk
    /// tier writes it next)
    void parked_settle(const uint8_t* host);
    /// The bytes of the parked copy `host`, `bytes` in all, its buffer holds: all of them, but for a conversation
    /// still in its lot, the cells that gave way to RAM (its lot and the cell cards hold the others)
    uint64_t parked_in_ram(const uint8_t* host, uint64_t bytes) const;
    /// The same through the buffer alone: every cell copied
    bool kv_plain(int64_t cells, int64_t held, uint8_t* host, bool to_host);

    void prof_print(const char* what);
    std::string vram_free() const;
};

}   // namespace lamina::inkling2
