// include/lamina/core/layout.hpp - a Flash-Next layer's tensors, bound by name once.
#pragma once

#include "lamina/core/geometry.hpp"
#include "lamina/core/weights.hpp"

#include <cstdint>
#include <string>

namespace lamina::core {

/// One half of a Flash-Next layer's hyper-connection read: the mixer's (hc_attn_*) or the FFN's (hc_ffn_*).
struct HcWeights {
    const WeightRef *norm = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr;
};

/// A Flash-Next layer's tensors, bound by name once (bind_flash_layer): what the verify window and the prompt path
/// read of it.  A GDN layer's QSA members stay null and the other way round.  The rows are the table's: it must
/// outlive the binding and keep its names.
struct FlashLayer {
    int64_t layer = -1;
    bool qsa = false;
    HcWeights hc[2];   // the mixer's read, the FFN's
    const WeightRef* router = nullptr;
    // the shared expert: its gate's router, its gate, up and down projections
    const WeightRef *sh_router = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr;
    // a GDN layer's
    const WeightRef *qkv = nullptr, *gate = nullptr, *ssm_out = nullptr, *alpha = nullptr, *beta = nullptr,
                    *conv = nullptr, *ssm_norm = nullptr, *dt = nullptr, *ssm_a = nullptr;
    // a QSA layer's
    const WeightRef *q = nullptr, *k = nullptr, *v = nullptr, *attn_out = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                    *idx_k = nullptr, *idx_q = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    // a control vector after the layer's FFN write (control_vector.hpp), or null
    const WeightRef* cvec = nullptr;

    /// A bound member's tensor name, blk.<layer>.<suffix> (`slot`: the member itself, e.g. `L.qkv`), for messages.
    std::string name(const WeightRef* const& slot) const;
};

/// Calls f(suffix, slot) for each tensor a Flash-Next layer holds (blk.<l>.<suffix>; the QSA layer's when `qsa`), the
/// slot the member of `L` it binds: bind_flash_layer resolves them, lamina check looks for them in the file.  `L` a
/// FlashLayer or a const one.
template <class Layer, class F> void for_each_flash_tensor(Layer& L, bool qsa, F&& f) {
    static constexpr const char* kHc[2][4] = {
        {"hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"},
        {"hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight"}};
    for (int h = 0; h < 2; ++h) {
        f(kHc[h][0], L.hc[h].norm);
        f(kHc[h][1], L.hc[h].down);
        f(kHc[h][2], L.hc[h].up);
        f(kHc[h][3], L.hc[h].inject);
    }
    f("ffn_gate_inp.weight", L.router);
    f("ffn_gate_inp_shexp.weight", L.sh_router);
    f("ffn_gate_shexp.weight", L.sh_gate);
    f("ffn_up_shexp.weight", L.sh_up);
    f("ffn_down_shexp.weight", L.sh_down);
    if (qsa) {
        f("attn_q.weight", L.q);
        f("attn_k.weight", L.k);
        f("attn_v.weight", L.v);
        f("attn_output.weight", L.attn_out);
        f("attn_q_norm.weight", L.q_norm);
        f("attn_k_norm.weight", L.k_norm);
        f("indexer.k_proj.weight", L.idx_k);
        f("indexer.q_proj.weight", L.idx_q);
        f("indexer.q_norm.weight", L.idx_q_norm);
        f("indexer.k_norm.weight", L.idx_k_norm);
    } else {
        f("attn_qkv.weight", L.qkv);
        f("attn_gate.weight", L.gate);
        f("ssm_out.weight", L.ssm_out);
        f("ssm_alpha.weight", L.alpha);
        f("ssm_beta.weight", L.beta);
        f("ssm_conv1d.weight", L.conv);
        f("ssm_norm.weight", L.ssm_norm);
        f("ssm_dt.bias", L.dt);
        f("ssm_a", L.ssm_a);
    }
}

/// Layer l's tensors (for_each_flash_tensor's) and its control vector bound from `wt` into `L`; false with
/// "<name> is missing" for the first the table lacks.
bool bind_flash_layer(const WeightTable& wt, const ModelGeometry& g, int64_t l, FlashLayer& L, std::string& err);

}   // namespace lamina::core
