// src/core/dflash.cpp - see include/lamina/core/dflash.hpp.
#include "lamina/core/dflash.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/graph_capture.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/native_gr_norm.hpp"
#include "lamina/kernels/native_mma.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>

namespace lamina::core {
namespace {

using Clock = std::chrono::steady_clock;
using lamina::kernels::kDFlashHeadDim;
using lamina::kernels::kDFlashRank;
using lamina::kernels::kDFlashTopK;

constexpr const char* kWhat = "dflash: ";
constexpr uint64_t kAlign = 256;   // each weight's offset in the drafter's buffer

std::string key(const char* k) { return std::string("dflash.") + k; }

/// What a tensor of the file must be: its name, its shape (GGUF order) and the kind of its type
enum class Kind { F32, Proj, Table };
struct Want {
    std::string name;
    std::vector<uint64_t> shape;
    Kind kind;
};

/// The metadata a DFlash2 drafter of another kind carries, which this one leaves out: each changes the arithmetic
constexpr const char* kRefusedKeys[] = {
    "final_logit_softcapping", "embedding_scale",        "attention.scale",   "attention.value_scale",
    "hyper_connection.count",  "attention.kv_lora_rank", "rope.scaling.type", "selector_softcap_after_correction",
    "has_markov_context",      "lilicorr.hidden_size",
};

}   // namespace

// ---------------------------------------------------------------------------------------------------- the file
bool DFlashDrafter::read_file(const std::string& path, const ModelGeometry& g, std::string& err) {
    std::unique_ptr<GgufFile> f;
    try {
        f = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        err = kWhat + path + ": " + e.what();
        return false;
    }
    const MetaValue* arch = f->get("general.architecture");
    if (arch == nullptr || arch->s != "dflash" || f->find("selector_hidden.weight") == nullptr) {
        err = kWhat + path + " is not a DFlash2 drafter (architecture dflash with a selector)";
        return false;
    }
    std::string why;
    auto num = [&](const char* k, bool need = true, double dflt = 0.0) {
        const MetaValue* v = f->get(key(k));
        if (v == nullptr || !v->is_num()) {
            if (need && why.empty()) why = "has no " + key(k);
            return dflt;
        }
        return v->num();
    };
    const int64_t L = (int64_t) num("block_count");
    N_ = (int64_t) num("embedding_length");
    FF_ = (int64_t) num("feed_forward_length");
    NH_ = (int64_t) num("attention.head_count");
    NKV_ = (int64_t) num("attention.head_count_kv");
    const int64_t hk = (int64_t) num("attention.key_length"), hv = (int64_t) num("attention.value_length");
    const int64_t n_rot = (int64_t) num("rope.dimension_count");
    const double base = num("rope.freq_base");
    eps_ = (float) num("attention.layer_norm_rms_epsilon");
    block_ = (int64_t) num("block_size");
    taps_k_ = (int64_t) num("conv_kernel_size");
    group_ = (int64_t) num("conv_group_size");
    const int64_t rank = (int64_t) num("selector_rank"), top_k = (int64_t) num("selector_top_k");
    logit_scale_ = (float) num("logit_scale", false, 1.0);
    window_ = (int64_t) num("attention.sliding_window");
    const MetaValue* mask = f->get("tokenizer.ggml.mask_token_id");
    std::vector<uint64_t> tl, pattern, sections;
    if (why.empty() && (!f->numbers(key("target_layers"), &tl) || tl.empty())) why = "has no " + key("target_layers");
    const MetaValue* causal = f->get(key("attention.causal"));
    const MetaValue* source = f->get(key("target.feature_source"));
    const MetaValue* act = f->get(key("hidden_act"));
    for (const char* k : kRefusedKeys)
        if (why.empty() && f->get(key(k)) != nullptr)
            why = "has " + key(k) + ", which this engine's drafter leaves out";
    if (why.empty() && f->numbers(key("attention.sliding_window_pattern"), &pattern) &&
        std::find(pattern.begin(), pattern.end(), 0) != pattern.end())
        why = "has layers of full attention (" + key("attention.sliding_window_pattern") + ")";
    if (why.empty() && f->numbers(key("rope.dimension_sections"), &sections) &&
        (sections.empty() || (int64_t) sections[0] != n_rot / 2 ||
         std::any_of(sections.begin() + 1, sections.end(), [](uint64_t s) { return s != 0; })))
        why = "rotates in M-RoPE's sections (" + key("rope.dimension_sections") + "), not by the text position alone";
    if (why.empty()) {
        if (N_ != g.n_embd)
            why = "is for a trunk of width " + std::to_string(N_) + ", the model's is " + std::to_string(g.n_embd);
        else if (L < 1 || L > lamina::kernels::kDFlashMaxLayers)
            why = "has " + std::to_string(L) + " layers (1 to " + std::to_string(lamina::kernels::kDFlashMaxLayers) +
                  " run)";
        else if (hk != kDFlashHeadDim || hv != kDFlashHeadDim || n_rot != kDFlashHeadDim)
            why = "has heads of " + std::to_string(hk) + " rotated over " + std::to_string(n_rot) + " (" +
                  std::to_string(kDFlashHeadDim) + " run)";
        else if (NKV_ < 1 || NH_ % NKV_ != 0)
            why = "has " + std::to_string(NH_) + " query heads over " + std::to_string(NKV_) + " K/V heads";
        else if (rank != kDFlashRank || top_k != kDFlashTopK)
            why = "has a selector of rank " + std::to_string(rank) + " over " + std::to_string(top_k) +
                  " candidates (" + std::to_string(kDFlashRank) + " over " + std::to_string(kDFlashTopK) + " run)";
        else if (block_ < 2 || taps_k_ < 1 || group_ < 1 || N_ % group_ != 0)
            why = "has a block of " + std::to_string(block_) + " or convolutions of " + std::to_string(taps_k_) +
                  " taps in groups of " + std::to_string(group_);
        else if (window_ < 1 || window_ >= kRing)
            why = "has an attention window of " + std::to_string(window_) + " (1 to " + std::to_string(kRing - 1) +
                  " run)";
        else if (causal == nullptr || causal->u == 0)
            why = "attends both ways in its block (" + key("attention.causal") + " not true)";
        else if (source != nullptr && source->s != "attn_mix")
            why = "reads the trunk's " + source->s + " rows (attn_mix, the attention's input, run)";
        else if (act != nullptr && act->s != "silu") why = "has an FFN of " + act->s + " (silu run)";
        else if (mask == nullptr || !mask->is_int() || (int64_t) mask->u >= g.n_vocab)
            why = "has no mask token of the model's vocabulary (tokenizer.ggml.mask_token_id)";
        else if (!(base > 0.0) || !(eps_ > 0.0f)) why = "has no rope base or norm epsilon";
    }
    for (const uint64_t l : tl)
        if (why.empty() && (int64_t) l >= g.n_layers)
            why = "reads the trunk's layer " + std::to_string(l) + ", past its " + std::to_string(g.n_layers);
    if (!why.empty()) {
        err = kWhat + path + " " + why;
        return false;
    }
    mask_ = (int32_t) mask->u;
    n_vocab_ = g.n_vocab;
    theta_scale_ = std::pow((float) base, -2.0f / (float) n_rot);   // ggml's rope: powf(freq_base, -2 / n_dims)
    taps_.assign(tl.begin(), tl.end());
    const uint64_t n = (uint64_t) N_, ff = (uint64_t) FF_, qw = (uint64_t) (NH_ * kDFlashHeadDim),
                   kvw = (uint64_t) (NKV_ * kDFlashHeadDim), dyn = (uint64_t) (2 * taps_k_ * (N_ / group_)),
                   k = (uint64_t) taps_k_;

    // ---- the tensors: every one this drafter reads, of its shape; one it does not read refuses the file
    std::vector<Want> want = {
        {"fc.weight", {n * taps_.size(), n}, Kind::Proj},
        {"enc.output_norm.weight", {n}, Kind::F32},
        {"output_norm.weight", {n}, Kind::F32},
        {"selector_hidden.weight", {n, (uint64_t) kDFlashRank}, Kind::Proj},
        {"selector_predecessor.weight", {(uint64_t) kDFlashRank, (uint64_t) g.n_vocab}, Kind::Table},
        {"selector_successor.weight", {(uint64_t) kDFlashRank, (uint64_t) g.n_vocab}, Kind::Table},
    };
    for (int64_t l = 0; l < L; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const Want& w : std::vector<Want>{{b + "attn_norm.weight", {n}, Kind::F32},
                                               {b + "attn_conv_proj.weight", {n, dyn}, Kind::Proj},
                                               {b + "attn_conv_base", {n, k, 2}, Kind::F32},
                                               {b + "attn_q.weight", {n, qw}, Kind::Proj},
                                               {b + "attn_k.weight", {n, kvw}, Kind::Proj},
                                               {b + "attn_v.weight", {n, kvw}, Kind::Proj},
                                               {b + "attn_q_norm.weight", {(uint64_t) kDFlashHeadDim}, Kind::F32},
                                               {b + "attn_k_norm.weight", {(uint64_t) kDFlashHeadDim}, Kind::F32},
                                               {b + "attn_output.weight", {qw, n}, Kind::Proj},
                                               {b + "ffn_norm.weight", {n}, Kind::F32},
                                               {b + "ffn_conv_proj.weight", {n, dyn}, Kind::Proj},
                                               {b + "ffn_conv_base", {n, k, 2}, Kind::F32},
                                               {b + "ffn_gate.weight", {n, ff}, Kind::Proj},
                                               {b + "ffn_up.weight", {n, ff}, Kind::Proj},
                                               {b + "ffn_down.weight", {ff, n}, Kind::Proj}})
            want.push_back(w);
    }
    std::map<std::string, const Want*> by_name;
    for (const Want& w : want) by_name[w.name] = &w;
    for (const TensorInfo& t : f->tensors())
        if (by_name.find(t.name) == by_name.end()) {
            err = kWhat + path + " has " + t.name + ", which this engine's DFlash2 drafter does not read";
            return false;
        }
    // their places in one buffer
    std::map<std::string, uint64_t> at;
    uint64_t total = 0;
    for (const Want& w : want) {
        const TensorInfo* t = f->find(w.name);
        std::string bad;
        if (t == nullptr) bad = "has no " + w.name;
        else if (t->shape != w.shape) bad = "has " + w.name + " of another shape";
        else if (w.kind == Kind::F32 && t->type != GgmlType::F32) bad = "has " + w.name + " not F32";
        else if (w.kind == Kind::Proj && !lamina::kernels::native_mmvq_supported((int) t->type))
            bad = "has " + w.name + " of " + t->type_name() + ", a type the projections do not read";
        else if (w.kind == Kind::Table && !lamina::kernels::dflash_walk_supported((int) t->type))
            bad = "has " + w.name + " of " + t->type_name() + ", a type the selector does not read";
        else if (!f->in_bounds(*t) || tensor_payload_bytes(*t) == 0) bad = "has " + w.name + " past its end";
        if (!bad.empty()) {
            err = kWhat + path + " " + bad;
            return false;
        }
        at[w.name] = total;
        total += (tensor_payload_bytes(*t) + kAlign - 1) / kAlign * kAlign;
    }
    const TensorInfo* pred = f->find("selector_predecessor.weight");
    if (f->find("selector_successor.weight")->type != pred->type) {
        err = kWhat + path + "'s selector tables are of two types";
        return false;
    }
    if (!weights_.alloc(total)) {
        err = std::string(kWhat) + "its weights (" + std::to_string(total >> 20) + " MiB) do not fit";
        return false;
    }
    vram_ += total;
    for (const Want& w : want) {
        const TensorInfo* t = f->find(w.name);
        if (cudaMemcpy(weights_.as<uint8_t>() + at[w.name], f->tensor_data(*t), tensor_payload_bytes(*t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string(kWhat) + "the weights' upload: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    auto f32 = [&](const std::string& name) { return (const float*) (weights_.as<uint8_t>() + at[name]); };
    auto proj = [&](const std::string& name) {
        return Proj{(int) f->find(name)->type, weights_.as<uint8_t>() + at[name]};
    };
    fc_ = proj("fc.weight");
    sel_hidden_ = proj("selector_hidden.weight");
    enc_norm_ = f32("enc.output_norm.weight");
    out_norm_ = f32("output_norm.weight");
    table_type_ = (int) pred->type;
    pred_ = weights_.as<uint8_t>() + at["selector_predecessor.weight"];
    succ_ = weights_.as<uint8_t>() + at["selector_successor.weight"];
    layers_.assign((size_t) L, Layer{});
    for (int64_t l = 0; l < L; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        Layer& y = layers_[(size_t) l];
        y.attn_norm = f32(b + "attn_norm.weight");
        y.ffn_norm = f32(b + "ffn_norm.weight");
        y.q_norm = f32(b + "attn_q_norm.weight");
        y.k_norm = f32(b + "attn_k_norm.weight");
        y.attn_base = f32(b + "attn_conv_base");
        y.ffn_base = f32(b + "ffn_conv_base");
        y.attn_conv = proj(b + "attn_conv_proj.weight");
        y.ffn_conv = proj(b + "ffn_conv_proj.weight");
        y.q = proj(b + "attn_q.weight");
        y.k = proj(b + "attn_k.weight");
        y.v = proj(b + "attn_v.weight");
        y.o = proj(b + "attn_output.weight");
        y.gate = proj(b + "ffn_gate.weight");
        y.up = proj(b + "ffn_up.weight");
        y.down = proj(b + "ffn_down.weight");
    }
    std::fprintf(stderr, "lamina dflash: %s: %lld layers of %lld, a block of %lld, the trunk's layers", path.c_str(),
                 (long long) L, (long long) N_, (long long) block_);
    for (const int64_t l : taps_) std::fprintf(stderr, " %lld", (long long) l);
    std::fprintf(stderr, ", a window of %lld (%.0f MiB of weights)\n", (long long) window_, (double) total / (1 << 20));
    return true;
}

static_assert(lamina::kernels::kDFlashMaxRows >= lamina::kernels::kVerifyMaxT,
              "the attention takes a block of a verify window's rows");

bool DFlashDrafter::load(const std::string& path, const ModelGeometry& g, int spec, int max_t, std::string& err) {
    if (!read_file(path, g, err)) return false;
    R_ = (int) std::min<int64_t>(block_, std::min(spec, max_t));
    max_t_ = max_t;
    if (R_ < 2 || max_t > lamina::kernels::kVerifyMaxT) {
        err = std::string(kWhat) + "a block of " + std::to_string(R_) + " rows drafts nothing (--spec 2 or more)";
        return false;
    }
    return make_buffers(max_t, err);
}

bool DFlashDrafter::make_buffers(int max_t, std::string& err) {
    using namespace lamina::kernels;
    const uint64_t L = layers_.size(), N = (uint64_t) N_, MT = (uint64_t) max_t, R = (uint64_t) R_, S = R - 1;
    const uint64_t TN = taps_.size() * N, QW = (uint64_t) (NH_ * kDFlashHeadDim),
                   KVW = (uint64_t) (NKV_ * kDFlashHeadDim), DYN = (uint64_t) (2 * taps_k_ * (N_ / group_));
    const int cols = std::max(max_t, R_);
    const size_t xq = std::max({native_q8_1_bytes((int) TN, cols), native_q8_1_bytes((int) FF_, cols),
                                native_q8_1_bytes((int) QW, cols), native_q8_1_bytes((int) N, cols)});
    const size_t xil = std::max({native_q8_1_il_bytes((int) TN, cols), native_q8_1_il_bytes((int) FF_, cols),
                                 native_q8_1_il_bytes((int) QW, cols), native_q8_1_il_bytes((int) N, cols)});
    auto carve = [&](Bump& b) {
        feat_ = b.take<float>(MT * TN);
        g_ = b.take<float>(MT * N);
        gn_ = b.take<float>(MT * N);
        kc_ = b.take<float>(L * MT * KVW);
        vc_ = b.take<float>(L * MT * KVW);
        x_ = b.take<float>(R * N);
        h_ = b.take<float>(R * N);
        hc_ = b.take<float>(R * N);
        o_ = b.take<float>(R * N);
        dyn_ = b.take<float>(R * DYN);
        q_ = b.take<float>(R * QW);
        att_ = b.take<float>(R * QW);
        kb_ = b.take<float>(R * KVW);
        vb_ = b.take<float>(R * KVW);
        gt_ = b.take<float>(R * (uint64_t) FF_);
        up_ = b.take<float>(R * (uint64_t) FF_);
        logits_ = b.take<float>(S * (uint64_t) n_vocab_);
        gate_ = b.take<float>(S * kDFlashRank);
        cand_ = b.take<int32_t>(S * kDFlashTopK);
        cand_v_ = b.take<float>(S * kDFlashTopK);
        tok_ = b.take<int32_t>(R);
        blk_k_ = b.take<uint16_t>(R * KVW);
        blk_v_ = b.take<uint16_t>(R * KVW);
        rows16_ = b.take<uint16_t>((uint64_t) window_ * TN);
        xq_ = b.take<uint8_t>(xq);
        xil_ = b.take<uint8_t>(xil);
        attn_scratch_ = b.take<uint8_t>(dflash_attention_scratch_bytes(R_, (int) NH_, (int) window_));
        top_scratch_ = b.take<uint8_t>(dflash_top_k_scratch_bytes((int) S, (int) n_vocab_));
        args_ = b.take<DFlashArgs>(1);
    };
    Bump count;
    carve(count);
    const uint64_t ring = L * 2 * (uint64_t) kRing * KVW * sizeof(uint16_t);
    if (!arena_.alloc(count.used) || !ring_.alloc(ring) || !cs_.create(cudaStreamNonBlocking) ||
        !io_.args.alloc(sizeof(DFlashArgs)) || !io_.drafts.alloc(S * sizeof(int32_t)) ||
        !io_.probs.alloc(S * sizeof(float))) {
        err = std::string(kWhat) + "its buffers (" + std::to_string((count.used + ring) >> 20) + " MiB) do not fit";
        return false;
    }
    vram_ += count.used + ring;
    Bump real;
    real.base = arena_.as<uint8_t>();
    carve(real);
    for (uint64_t l = 0; l < L; ++l) {
        layers_[l].ring_k = ring_.as<uint16_t>() + (2 * l) * kRing * KVW;
        layers_[l].ring_v = ring_.as<uint16_t>() + (2 * l + 1) * kRing * KVW;
    }
    // the block's tokens after its anchor: the mask's
    const std::vector<int32_t> masks((size_t) R, mask_);
    cudaError_t e = cudaMemset(arena_, 0, count.used);
    if (e == cudaSuccess) e = cudaMemset(ring_, 0, ring);
    if (e == cudaSuccess) e = cudaMemcpy(tok_, masks.data(), R * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        err = std::string(kWhat) + "the buffers' setup: " + cudaGetErrorString(e);
        return false;
    }
    ptaps_.layers = taps_;
    ptaps_.rows = rows16_;
    ptaps_.cap = window_;
    return true;
}

bool DFlashDrafter::bind(const NativeEmbed& embed, const NativeHead& head, std::string& err) {
    if (!head.loaded() || head.rows() != n_vocab_ || !lamina::kernels::native_mmvq_supported(head.type())) {
        err = std::string(kWhat) + "the drafter scores every token: it needs the model's whole head on its GPU (" +
              std::to_string(head.rows()) + " of " + std::to_string(n_vocab_) + " rows there)";
        return false;
    }
    embed_ = &embed;
    head_ = &head;
    return true;
}

// ---------------------------------------------------------------------------------------------------- the graphs
void DFlashDrafter::quantize(const float* x, int64_t n_in, int cols, cudaStream_t cs) const {
    if (cols >= 2) lamina::kernels::native_quantize_q8_1_il(x, xq_, xil_, (int) n_in, cols, cs);
    else lamina::kernels::native_quantize_q8_1(x, xq_, (int) n_in, cols, cs);
}

void DFlashDrafter::mm(const Proj& p, float* y, int64_t n_in, int64_t n_out, int cols, cudaStream_t cs) const {
    if (cols >= 2) lamina::kernels::native_mmvq_il(p.type, p.w, xq_, xil_, y, (int) n_in, (int) n_out, cols, cs);
    else lamina::kernels::native_mmvq(p.type, p.w, xq_, y, (int) n_in, (int) n_out, cols, cs);
}

void DFlashDrafter::mm_jobs(std::initializer_list<Product> jobs, int64_t n_in, int cols, cudaStream_t cs) const {
    using namespace lamina::kernels;
    if (cols >= 2 && jobs.size() <= (size_t) kMmvqJobs &&
        std::all_of(jobs.begin(), jobs.end(), [](const Product& j) { return j.p->type == (int) GgmlType::Q8_0; })) {
        MmvqJob mj[kMmvqJobs];
        int n = 0;
        for (const Product& j : jobs) mj[n++] = {j.p->w, xq_, j.y, (int) j.n_out, xil_};
        if (native_mmvq_il_jobs((int) GgmlType::Q8_0, mj, n, (int) n_in, cols, cs)) return;
    }
    for (const Product& j : jobs) mm(*j.p, j.y, n_in, j.n_out, cols, cs);
}

void DFlashDrafter::mm_wide(const Proj& p, float* y, int64_t n_in, int64_t n_out, int cols, cudaStream_t cs) const {
    using namespace lamina::kernels;
    const MmaJob job{p.w, xil_, y, (int) n_out};
    if (cols >= 2 && p.type == (int) GgmlType::Q8_0 && native_mma_q8_0(&job, 1, (int) n_in, cols, cs)) return;
    mm(p, y, n_in, n_out, cols, cs);
}

void DFlashDrafter::record_inject(int T, cudaStream_t cs) {
    using namespace lamina::kernels;
    const int64_t N = N_, TN = (int64_t) taps_.size() * N, KVW = NKV_ * kDFlashHeadDim;
    const int L = (int) layers_.size();
    quantize(feat_, TN, T, cs);
    mm(fc_, g_, TN, N, T, cs);
    native_gr_rms_norm_weighted_repeat(g_, enc_norm_, gn_, (int) N, T, 1, eps_, cs);
    quantize(gn_, N, T, cs);
    DFlashKv kv;
    for (int l = 0; l < L; ++l) {
        const Layer& y = layers_[(size_t) l];
        mm_jobs({{&y.k, kc_ + (size_t) l * T * KVW, KVW}, {&y.v, vc_ + (size_t) l * T * KVW, KVW}}, N, T, cs);
        kv.k_norm[l] = y.k_norm;
        kv.k[l] = y.ring_k;
        kv.v[l] = y.ring_v;
    }
    dflash_kv_store(kc_, vc_, L, T, (int) NKV_, kv, eps_, &args_->inject, (int) kRing, theta_scale_, cs);
}

bool DFlashDrafter::record_block(cudaStream_t cs, std::string& err) {
    using namespace lamina::kernels;
    const int64_t N = N_, QW = NH_ * kDFlashHeadDim, KVW = NKV_ * kDFlashHeadDim, DYN = 2 * taps_k_ * (N_ / group_);
    const int R = R_, S = R_ - 1, K = (int) taps_k_, G = (int) group_;
    const float scale = 1.0f / std::sqrt((float) kDFlashHeadDim);
    if (!embed_rows(*embed_, tok_, R, x_, cs, err)) return false;
    for (const Layer& y : layers_) {
        // the attention half: its input's convolution, the block's own K/V, the attention, the output's convolution
        native_gr_rms_norm_weighted_repeat(x_, y.attn_norm, h_, (int) N, R, 1, eps_, cs);
        quantize(h_, N, R, cs);
        mm(y.attn_conv, dyn_, N, DYN, R, cs);
        dflash_conv(h_, dyn_, y.attn_base, 0, K, G, R, (int) N, hc_, false, cs);
        quantize(hc_, N, R, cs);
        mm_jobs({{&y.q, q_, QW}, {&y.k, kb_, KVW}, {&y.v, vb_, KVW}}, N, R, cs);
        dflash_q_norm_rope(q_, R, (int) NH_, y.q_norm, eps_, &args_->n, theta_scale_, cs);
        DFlashKv blk;
        blk.k_norm[0] = y.k_norm;
        blk.k[0] = blk_k_;
        blk.v[0] = blk_v_;
        dflash_kv_store(kb_, vb_, 1, R, (int) NKV_, blk, eps_, &args_->n, 0, theta_scale_, cs);
        dflash_attention(q_, y.ring_k, y.ring_v, blk_k_, blk_v_, args_, R, (int) NH_, (int) NKV_, (int) kRing,
                         (int) window_, scale, attn_scratch_, att_, cs);
        quantize(att_, QW, R, cs);
        mm(y.o, o_, QW, N, R, cs);
        dflash_conv(o_, dyn_, y.attn_base, 1, K, G, R, (int) N, x_, true, cs);
        // the FFN half, the same convolutions around it
        native_gr_rms_norm_weighted_repeat(x_, y.ffn_norm, h_, (int) N, R, 1, eps_, cs);
        quantize(h_, N, R, cs);
        mm(y.ffn_conv, dyn_, N, DYN, R, cs);
        dflash_conv(h_, dyn_, y.ffn_base, 0, K, G, R, (int) N, hc_, false, cs);
        quantize(hc_, N, R, cs);
        mm_jobs({{&y.gate, gt_, FF_}, {&y.up, up_, FF_}}, N, R, cs);
        native_swiglu_quantize_q8_1(gt_, up_, xq_, (int) FF_, R, cs);
        native_q8_1_il_from(xq_, xil_, (int) FF_, R, cs);
        mm_wide(y.down, o_, FF_, N, R, cs);
        dflash_conv(o_, dyn_, y.ffn_base, 1, K, G, R, (int) N, x_, true, cs);
    }
    // the rows after the anchor: the head, the selector's gate, the candidates and the walk
    native_gr_rms_norm_weighted_repeat(x_ + N, out_norm_, h_, (int) N, S, 1, eps_, cs);
    quantize(h_, N, S, cs);
    mm({head_->type(), head_->weights()}, logits_, N, n_vocab_, S, cs);
    mm(sel_hidden_, gate_, N, kDFlashRank, S, cs);
    dflash_top_k(logits_, S, (int) n_vocab_, top_scratch_, cand_, cand_v_, cs);
    dflash_walk(table_type_, pred_, succ_, gate_, cand_, cand_v_, args_, S, (int) n_vocab_, logit_scale_, io_.drafts.d,
                io_.probs.d, cs);
    return true;
}

bool DFlashDrafter::capture_round(int T, std::string& err) {
    if (round_exec_[T]) return true;
    using namespace lamina::kernels;
    return capture_graph(cs_, round_exec_[T], "dflash: a round of " + std::to_string(T) + " rows", err, [&] {
        const MappedCopy in[2] = {{args_, io_.args.d, kDFlashArgsWords}, {tok_, &io_.args.d->anchor, 1}};
        copy_from_mapped_multi(in, 2, cs_);
        record_inject(T, cs_);
        return record_block(cs_, err);
    });
}

bool DFlashDrafter::capture_inject(int T, std::string& err) {
    if (inject_exec_[T]) return true;
    using namespace lamina::kernels;
    return capture_graph(cs_, inject_exec_[T], "dflash: a catch-up of " + std::to_string(T) + " rows", err, [&] {
        const MappedCopy in[1] = {{args_, io_.args.d, kDFlashArgsWords}};
        copy_from_mapped_multi(in, 1, cs_);
        record_inject(T, cs_);
        return true;
    });
}

bool DFlashDrafter::capture_prompt(int T, std::string& err) {
    if (prompt_exec_[T]) return true;
    using namespace lamina::kernels;
    return capture_graph(cs_, prompt_exec_[T], "dflash: " + std::to_string(T) + " prompt rows", err, [&] {
        const MappedCopy in[1] = {{args_, io_.args.d, kDFlashArgsWords}};
        copy_from_mapped_multi(in, 1, cs_);
        dflash_rows_from_f16(rows16_, args_, (int64_t) taps_.size() * N_, T, feat_, cs_);
        record_inject(T, cs_);
        return true;
    });
}

bool DFlashDrafter::capture_all(std::string& err) {
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_round(T, err) || !capture_inject(T, err) || !capture_prompt(T, err)) return false;
    return true;
}

bool DFlashDrafter::launch(GraphExec& g, const char* what, std::string& err) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaGraphLaunch(g, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string(kWhat) + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------- the context
void DFlashDrafter::wrote(int64_t p, int64_t T) {
    if (p > hi_ || p < lo_) lo_ = p;   // a gap before it (or a start before the ring's): its positions alone
    hi_ = p + T;
    lo_ = std::max(lo_, hi_ - kRing);
}

void DFlashDrafter::set_prompt(const int64_t* ids, int64_t reused, int64_t n) {
    // the ring's positions the prompt shares with the conversation it holds: its tokens the same up to there (a
    // parked conversation the prompt cache brought back shares only what its tokens share)
    int64_t same = 0;
    const int64_t upto = std::min<int64_t>({hi_, n, (int64_t) ctx_.size()});
    while (same < upto && ctx_[(size_t) same] == (int32_t) ids[same]) ++same;
    hi_ = std::min({hi_, same, reused});
    lo_ = std::min(lo_, hi_);
    ctx_.resize((size_t) n);
    for (int64_t i = 0; i < n; ++i) ctx_[(size_t) i] = (int32_t) ids[i];
    // the batched prompt path's rows: the positions the first block's window reaches, those this request computes
    ptaps_.first = std::max(reused, n - window_);
}

bool DFlashDrafter::inject_prompt(int64_t end, std::string& err) {
    for (int64_t p = std::max(ptaps_.first, hi_); p < end;) {
        const int T = (int) std::min<int64_t>(max_t_, end - p);
        if (!capture_prompt(T, err)) return false;
        io_.args.h->inject = (int32_t) p;
        io_.args.h->row0 = (int32_t) (p - ptaps_.first);
        if (!launch(prompt_exec_[T], "the prompt's rows", err)) return false;
        wrote(p, T);
        p += T;
    }
    return true;
}

bool DFlashDrafter::catch_up(const int32_t*, int64_t p, int T, std::string& err) {
    if (T < 1 || T > max_t_) {
        err = std::string(kWhat) + "a catch-up's rows are out of range";
        return false;
    }
    if (!capture_inject(T, err)) return false;
    io_.args.h->inject = (int32_t) p;
    if (!launch(inject_exec_[T], "a catch-up", err)) return false;
    wrote(p, T);
    return true;
}

int DFlashDrafter::draft(const Round& r, int32_t* drafts, float* probs, std::string& err) {
    const int a = r.a, T = a + 1;
    if (a < 0 || a >= max_t_) {
        err = std::string(kWhat) + "a draft round's accepted row is out of range";
        return -1;
    }
    // the accepted rows' tokens (row t's pick is the token at p + t + 1; the last, the anchor, is the block's first)
    const int64_t n = r.p + T;
    if ((int64_t) ctx_.size() < n + 1) ctx_.resize((size_t) (n + 1));
    for (int t = 0; t < T; ++t) ctx_[(size_t) (r.p + 1 + t)] = r.tokens[t];
    if (r.lookup) {   // the lookup's drafts go next: the rows alone
        if (!catch_up(r.tokens, r.p, T, err)) return -1;
        return 0;
    }
    if (!capture_round(T, err)) return -1;
    const Clock::time_point t0 = Clock::now();
    lamina::kernels::DFlashArgs& args = *io_.args.h;
    args.inject = (int32_t) r.p;
    args.n = (int32_t) n;
    wrote(r.p, T);
    args.lo = (int32_t) lo_;
    args.anchor = r.tokens[a];
    if (!launch(round_exec_[T], "a round", err)) return -1;
    // the drafts kept: those up to the first below the floor (or outside the vocabulary: a non-finite row's)
    const int limit = r.max_drafts > 0 ? std::min(r.max_drafts, R_ - 1) : R_ - 1;
    int kept = 0;
    bool going = true;
    for (int j = 0; j < R_ - 1; ++j) {
        const int32_t d = ((volatile int32_t*) io_.drafts.h)[j];
        const float q = ((volatile float*) io_.probs.h)[j];
        going = going && j < limit && d >= 0 && d < n_vocab_ && q >= r.min_p;
        drafts[j] = going ? d : 0;
        if (probs) probs[j] = going ? q : 0.0f;
        if (going) {
            ++kept;
            if (on_draft) on_draft(j, d, true);
        }
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return kept;
}

}   // namespace lamina::core
