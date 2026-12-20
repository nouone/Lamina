// include/lamina/core/family_layout.hpp - per model family: the geometry read from a GGUF's metadata, and the
// tensor layout table (every tensor of a layer, by name and GGUF shape) checked against a model file's directory.
//
// Header-only and GPU-free: the engine, the tools and the unit tests (tests/core/model_family_test.cpp) share it.
//
//   * geometry_from_gguf: fills core::ModelGeometry from "<arch>.*" keys: a qwen4exp file's through read_geometry
//     (the Flash-Next path's reader); for qwen35moe and qwen35 (a dense FFN: no experts) every key is required
//     (check_architecture_qwen35) but nextn_predict_layers: absent, the file holds no MTP block (in any family an MTP
//     block inside the file, after the trunk, is counted in n_mtp_layers), and rope.dimension_count: 64 where absent,
//     the file's an even slice of the head; its pairs within the M-RoPE sections the rotary kernels take.
//   * layer_tensors / global_tensors: the layout tables.  Names are GGUF names (blk.N.<suffix>), shapes are in
//     GGUF order (dim 0 contiguous), as tools/gguf_reader.py prints them.
//   * check_gguf_layout: every table entry present with its shape, inside its file, of a type with a known block
//     size; and, for a family whose table is complete (qwen35moe, qwen35), no blk.* tensor the table does not name.
//     An MTP block's tensors are wanted where the table holds its rows (qwen35moe, qwen35): a qwen4exp block (its
//     hyper-connection head) is the drafter's load's to check (core/mtp.cpp's load_nextn, flash_mtp_problem).
//     Flash-Next's file check (model_check.cpp) holds its files to the qwen4exp rows.
#pragma once

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/artifact/model_family.hpp"
#include "lamina/core/geometry.hpp"

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace lamina::core {

/// The most a geometry key may say (no model comes near): the products of three keys the geometry and its layout
/// tables form stay within int64.
inline constexpr int64_t kGeometryKeyMax = int64_t(1) << 24;

/// Fills `g` from the metadata shard `meta`.  False with `err` when the architecture guard refuses the file or a key
/// has an impossible value.
inline bool geometry_from_gguf(const lamina::GgufFile& meta, ModelGeometry& g, std::string& err) {
    err = lamina::check_architecture(meta);
    if (!err.empty()) return false;
    const lamina::ModelFamily family = lamina::model_family(meta);
    if (family == lamina::ModelFamily::Qwen4Exp) {   // (the guard read it so already)
        err = lamina::read_geometry(meta, g);
        return err.empty();
    }
    const std::string p = lamina::architecture(meta) + ".";
    g = ModelGeometry{};
    g.family = family;
    auto bad = [&](const char* what) {
        err = meta.path() + ": " + what;
        return false;
    };
    // a key the file carries replaces the default; `required` keys were checked present by the guard; one past
    // kGeometryKeyMax (a negative one too) is refused before any product is formed of it
    std::string past;
    auto num = [&](const char* key, int64_t& dst) {
        if (const lamina::MetaValue* v = meta.get(p + key); v != nullptr && v->is_int()) {
            if (v->u <= (uint64_t) kGeometryKeyMax) dst = (int64_t) v->u;
            else if (past.empty()) past = p + key;
        }
    };
    int64_t block_count = g.n_layers, key_length = g.head_dim, value_length = -1;
    num("block_count", block_count);
    num("embedding_length", g.n_embd);
    num("attention.head_count", g.n_head);
    num("attention.head_count_kv", g.n_head_kv);
    num("attention.key_length", key_length);
    num("attention.value_length", value_length);
    num("expert_count", g.n_expert);
    num("expert_used_count", g.n_expert_used);
    num("expert_feed_forward_length", g.n_ff);
    num("expert_shared_feed_forward_length", g.n_ff_shexp);
    num("ssm.conv_kernel", g.ssm_d_conv);
    num("ssm.state_size", g.ssm_state_size);
    num("ssm.group_count", g.ssm_k_heads);
    num("ssm.time_step_rank", g.ssm_v_heads);
    num("ssm.inner_size", g.ssm_value_dim);
    num("full_attention_interval", g.qsa_interval);
    num("rope.dimension_count", g.n_rot);
    g.head_dim = key_length;
    const bool dense = family == lamina::ModelFamily::Qwen35;
    if (dense) {   // a dense FFN of feed_forward_length in every layer, no experts
        g.n_expert = 0;
        g.n_ff_shexp = 0;
        g.n_expert_used = 0;
        num("feed_forward_length", g.n_ff);
    }
    num("nextn_predict_layers", g.n_mtp_layers);   // an MTP block inside the file, after the trunk
    g.hc = g.hc_lr = 0;                            // a plain pre-norm residual
    g.idx_q_heads = g.idx_key_dim = 0;             // dense attention, no sparse indexer
    if (!past.empty()) return bad((past + " is out of range").c_str());
    g.n_layers = block_count - g.n_mtp_layers;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (const lamina::MetaValue* v = meta.get("tokenizer.ggml.tokens"))
        if (v->type == lamina::MetaType::ARRAY && v->count > 0) g.n_vocab = (int64_t) v->count;

    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 ||
        (!dense && (g.n_expert <= 0 || g.n_expert_used <= 0 || g.n_expert_used > g.n_expert)) || g.n_ff <= 0 ||
        g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 || g.ssm_v_heads <= 0 || g.ssm_d_conv <= 0 || g.qsa_interval < 2)
        return bad("a geometry key is zero or out of range");
    if (value_length >= 0 && value_length != key_length) return bad("attention.key_length != attention.value_length");
    if (g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads)
        return bad("ssm.inner_size != ssm.state_size * ssm.time_step_rank");
    if (g.ssm_v_heads % g.ssm_k_heads) return bad("ssm.time_step_rank is not a multiple of ssm.group_count");
    if (g.n_head % g.n_head_kv) return bad("attention.head_count is not a multiple of attention.head_count_kv");
    if (g.n_layers % g.qsa_interval) return bad("the layer count is not a multiple of full_attention_interval");
    if (meta.get(p + "rope.dimension_count") != nullptr && (g.n_rot <= 0 || g.n_rot > g.head_dim || g.n_rot % 2))
        return bad("rope.dimension_count is not an even slice of the head width");
    if (const std::string e = lamina::imrope_sections_problem(meta, p, g.n_rot); !e.empty()) return bad(e.c_str());
    return true;
}

enum class LayerKind { Gdn, Attention, Mtp };

inline LayerKind layer_kind(const ModelGeometry& g, int64_t layer) {
    if (layer >= g.n_layers) return LayerKind::Mtp;
    return is_qsa_layer(g, layer) ? LayerKind::Attention : LayerKind::Gdn;
}

/// One tensor of the layout table: its name (a blk.N. suffix for a layer's, the full name for a global one) and
/// its GGUF shape.
using lamina::TensorWant;

/// Every tensor of layer `layer` (kind from `layer_kind`), by family.
inline std::vector<TensorWant> layer_tensors(const ModelGeometry& g, int64_t layer) {
    const LayerKind kind = layer_kind(g, layer);
    const int64_t N = g.n_embd, NE = g.n_expert, FF = g.n_ff, FS = g.n_ff_shexp;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    if (NE > 0) {   // MoE, every layer (the MTP block's too)
        add("ffn_gate_inp.weight", {N, NE});
        add("ffn_gate_inp_shexp.weight", {N});
        add("ffn_gate_shexp.weight", {N, FS});
        add("ffn_up_shexp.weight", {N, FS});
        add("ffn_down_shexp.weight", {FS, N});
        add("ffn_gate_exps.weight", {N, FF, NE});
        add("ffn_up_exps.weight", {N, FF, NE});
        add("ffn_down_exps.weight", {FF, N, NE});
    } else {   // a dense FFN (qwen35)
        add("ffn_gate.weight", {N, FF});
        add("ffn_up.weight", {N, FF});
        add("ffn_down.weight", {FF, N});
    }
    if (g.has_hyper_connections()) {
        // gated residual (Flash-Next): the read (kernels/fused_gr.hpp) takes
        // both projections in the file's orientation, [hc_dim, hc_lr] / [hc_lr, hc_dim]
        const int64_t H = g.hc_dim();
        add("hc_attn_down.weight", {H, g.hc_lr});
        add("hc_attn_up.weight", {g.hc_lr, H});
        add("hc_attn_inject.weight", {H, g.hc});
        add("hc_attn_norm.weight", {H});
        add("hc_ffn_down.weight", {H, g.hc_lr});
        add("hc_ffn_up.weight", {g.hc_lr, H});
        add("hc_ffn_inject.weight", {H, g.hc});
        add("hc_ffn_norm.weight", {H});
    } else {
        // plain pre-norm residual (qwen35moe): x += mixer(rms(x)); x += moe(rms(x))
        add("attn_norm.weight", {N});
        add("post_attention_norm.weight", {N});
    }
    if (kind == LayerKind::Gdn) {
        add("attn_qkv.weight", {N, g.ssm_conv_channels});
        add("attn_gate.weight", {N, g.ssm_value_dim});
        add("ssm_out.weight", {g.ssm_value_dim, N});
        add("ssm_conv1d.weight", {g.ssm_d_conv, g.ssm_conv_channels});
        add("ssm_alpha.weight", {N, g.ssm_v_heads});
        add("ssm_beta.weight", {N, g.ssm_v_heads});
        add("ssm_a", {g.ssm_v_heads});
        add("ssm_dt.bias", {g.ssm_v_heads});
        add("ssm_norm.weight", {g.ssm_state_size});
    } else {
        // attention (query + output gate in attn_q), also the MTP block's
        add("attn_q.weight", {N, 2 * g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        if (g.has_indexer() && kind == LayerKind::Attention) {
            // `q_proj` is the QUERY count, `k_proj` the KEY width (they are different numbers)
            add("indexer.q_proj.weight", {N, g.idx_q_heads * g.idx_key_dim});
            add("indexer.k_proj.weight", {N, g.idx_key_dim});
            add("indexer.q_norm.weight", {g.idx_key_dim});
            add("indexer.k_norm.weight", {g.idx_key_dim});
        }
    }
    if (kind == LayerKind::Mtp) {
        // the GGUF-native MTP block: eh_proj over concat(enorm(embedding), hnorm(hidden))
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        add("nextn.hnorm.weight", {N});
        add("nextn.shared_head_norm.weight", {N});
    }
    return t;
}

/// The tensors outside the layers, by family.  (Flash-Next's output_norm, PLE and n-gram tables are not listed:
/// the published files place them differently, and their loaders check them.)
inline std::vector<TensorWant> global_tensors(const ModelGeometry& g) {
    std::vector<TensorWant> t;
    t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
    t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
    if (g.has_hyper_connections()) {
        t.push_back({"output_hc_down.weight", {g.hc_dim(), g.hc_lr}});
        t.push_back({"output_hc_up.weight", {g.hc_lr, g.hc_dim()}});
        t.push_back({"output_hc_norm.weight", {g.hc_dim()}});
    } else {
        t.push_back({"output_norm.weight", {g.n_embd}});
    }
    return t;
}

/// Whether the family's table names every blk.* tensor its files carry (then an unnamed one is an error).
inline bool layout_table_complete(const ModelGeometry& g) {
    return g.family == lamina::ModelFamily::Qwen35Moe || g.family == lamina::ModelFamily::Qwen35;
}

/// Checks the model `m` (all shards) against the layout table of `g`.  `checked` counts the tensors found.
inline bool check_gguf_layout(const lamina::GgufModel& m, const ModelGeometry& g, std::string& err,
                              size_t* checked = nullptr) {
    std::vector<TensorWant> want = global_tensors(g);
    // the MTP block's tensors where the table holds them (the qwen35 families'): a qwen4exp block is its drafter's
    const int64_t layers = g.n_layers + (g.family == lamina::ModelFamily::Qwen4Exp ? 0 : g.n_mtp_layers);
    for (int64_t l = 0; l < layers; ++l)
        for (TensorWant& w : layer_tensors(g, l)) want.push_back({lamina::block_name(l, w.name), w.shape});
    err = lamina::check_tensor_table(m, want, "the " + std::string(lamina::model_family_title(g.family)) + " layout",
                                     layout_table_complete(g), checked);
    return err.empty();
}

}   // namespace lamina::core
