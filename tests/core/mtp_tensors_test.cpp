// tests/core/mtp_tensors_test.cpp - the draft layer's dense tensors against what the drafter reads
// (mtp_tensors_problem, MtpDrafter::load's check after its loaders), no file and no GPU: Qwen3.8-Flash-Next's draft
// layer file as published (its tensors' shapes, the indexer's it does not read among them) and Qwen4-35B-A3B's MTP
// block in the layer's forms pass; one tensor missing, of another kind or shorter is refused, named.
#include "lamina/core/geometry.hpp"
#include "lamina/core/mtp.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {
using lamina::core::MtpTensor;

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct Shape {
    const char *name, *kind;
    int64_t rows, cols;
};

/// A layer's dense tensors by their shapes
std::vector<MtpTensor> layer(const std::vector<Shape>& shapes) {
    std::vector<MtpTensor> t;
    for (const Shape& s : shapes) {
        MtpTensor m;
        m.name = s.name;
        m.kind = s.kind;
        m.rows = s.rows;
        m.cols = s.cols;
        t.push_back(m);
    }
    return t;
}

/// Lamina-Qwen3.8-Flash-Next-MTP.gguf's dense tensors (the experts and the draft vocabulary are not dense)
std::vector<MtpTensor> flash_next() {
    return layer({{"fc_embedding.weight", "q8_0", 2560, 2560},
                  {"fc_hidden.weight", "q8_0", 2560, 2560},
                  {"hyper_connection_mixer.hc_norm.weight", "f32", 1, 10240},
                  {"hyper_connection_mixer.input_mix_weight_down.weight", "bf16", 320, 10240},
                  {"hyper_connection_mixer.input_mix_weight_up.weight", "bf16", 10240, 320},
                  {"attn_hyper_connection.block_inject_weight.weight", "bf16", 4, 10240},
                  {"attn_hyper_connection.hc_norm.weight", "f32", 1, 10240},
                  {"attn_hyper_connection.input_mix_weight_down.weight", "bf16", 320, 10240},
                  {"attn_hyper_connection.input_mix_weight_up.weight", "bf16", 10240, 320},
                  {"mlp.gate.weight", "bf16", 512, 2560},
                  {"mlp.shared_expert.down_proj.weight", "q8_0", 2560, 640},
                  {"mlp.shared_expert.gate_proj.weight", "q8_0", 640, 2560},
                  {"mlp.shared_expert.up_proj.weight", "q8_0", 640, 2560},
                  {"mlp.shared_expert_gate.weight", "bf16", 1, 2560},
                  {"mlp_hyper_connection.block_inject_weight.weight", "bf16", 4, 10240},
                  {"mlp_hyper_connection.hc_norm.weight", "f32", 1, 10240},
                  {"mlp_hyper_connection.input_mix_weight_down.weight", "bf16", 320, 10240},
                  {"mlp_hyper_connection.input_mix_weight_up.weight", "bf16", 10240, 320},
                  {"self_attn.indexer.index_qk_proj.weight", "q8_0", 640, 2560},
                  {"self_attn.indexer.k_layernorm.weight", "f32", 1, 128},
                  {"self_attn.indexer.q_layernorm.weight", "f32", 1, 128},
                  {"self_attn.k_norm.weight", "f32", 1, 256},
                  {"self_attn.k_proj.weight", "q8_0", 512, 2560},
                  {"self_attn.o_proj.weight", "q8_0", 2560, 6144},
                  {"self_attn.q_norm.weight", "f32", 1, 256},
                  {"self_attn.q_proj.weight", "q8_0", 12288, 2560},
                  {"self_attn.v_proj.weight", "q8_0", 512, 2560},
                  {"pre_fc_norm_embedding.weight", "f32", 1, 2560},
                  {"pre_fc_norm_hidden.weight", "f32", 1, 10240}});
}

/// Qwen4-35B-A3B's MTP block (blk.40) as load_nextn leaves it: its shapes, the projections as Q8_0
std::vector<MtpTensor> qwen4() {
    return layer({{"fc_embedding.weight", "q8_0", 2048, 2048},
                  {"fc_hidden.weight", "q8_0", 2048, 2048},
                  {"pre_fc_norm_embedding.weight", "f32", 1, 2048},
                  {"pre_fc_norm_hidden.weight", "f32", 1, 8192},
                  {"self_attn.q_proj.weight", "q8_0", 8192, 2048},
                  {"self_attn.k_proj.weight", "q8_0", 512, 2048},
                  {"self_attn.v_proj.weight", "q8_0", 512, 2048},
                  {"self_attn.o_proj.weight", "q8_0", 2048, 4096},
                  {"self_attn.q_norm.weight", "f32", 1, 256},
                  {"self_attn.k_norm.weight", "f32", 1, 256},
                  {"attn_hyper_connection.hc_norm.weight", "f32", 1, 8192},
                  {"attn_hyper_connection.input_mix_weight_down.weight", "bf16", 256, 8192},
                  {"attn_hyper_connection.input_mix_weight_up.weight", "bf16", 8192, 256},
                  {"attn_hyper_connection.block_inject_weight.weight", "bf16", 4, 8192},
                  {"mlp_hyper_connection.hc_norm.weight", "f32", 1, 8192},
                  {"mlp_hyper_connection.input_mix_weight_down.weight", "bf16", 256, 8192},
                  {"mlp_hyper_connection.input_mix_weight_up.weight", "bf16", 8192, 256},
                  {"mlp_hyper_connection.block_inject_weight.weight", "bf16", 4, 8192},
                  {"hyper_connection_mixer.hc_norm.weight", "f32", 1, 8192},
                  {"hyper_connection_mixer.input_mix_weight_down.weight", "bf16", 256, 8192},
                  {"hyper_connection_mixer.input_mix_weight_up.weight", "bf16", 8192, 256},
                  {"mlp.gate.weight", "bf16", 256, 2048},
                  {"mlp.shared_expert_gate.weight", "bf16", 1, 2048},
                  {"mlp.shared_expert.gate_proj.weight", "q8_0", 512, 2048},
                  {"mlp.shared_expert.up_proj.weight", "q8_0", 512, 2048},
                  {"mlp.shared_expert.down_proj.weight", "q8_0", 2048, 512}});
}

/// `t` with `name` changed by `edit` (removed where `edit` is null)
std::vector<MtpTensor> with(std::vector<MtpTensor> t, const std::string& name,
                            const std::function<void(MtpTensor&)>& edit) {
    const auto it = std::find_if(t.begin(), t.end(), [&](const MtpTensor& x) { return x.name == name; });
    if (it == t.end()) return t;
    if (edit) edit(*it);
    else t.erase(it);
    return t;
}

}   // namespace

int main() {
    using lamina::core::mtp_tensors_problem;
    const lamina::core::ModelGeometry fn{}, q4 = lamina::core::qwen4_a3b_geometry();
    std::string e = mtp_tensors_problem(flash_next(), fn);
    check(e.empty(), "Flash-Next's draft layer file: taken (" + e + ")");
    e = mtp_tensors_problem(qwen4(), q4);
    check(e.empty(), "Qwen4-35B-A3B's MTP block: taken (" + e + ")");
    e = mtp_tensors_problem(qwen4(), fn);
    check(e == "fc_embedding.weight is q8_0 2048 x 2048, the layer reads q8_0 2560 x 2560",
          "Qwen4-35B-A3B's block at Flash-Next's geometry: refused (" + e + ")");

    struct Case {
        const char* what;
        const char* name;
        std::function<void(MtpTensor&)> edit;
        const char* says;
    };
    const Case cases[] = {
        {"the MLP hyper-connection's norm missing (the graph's kernel ended the process)",
         "mlp_hyper_connection.hc_norm.weight", nullptr, "mlp_hyper_connection.hc_norm.weight is missing"},
        {"the attention's injection missing (skipped without a word)",
         "attn_hyper_connection.block_inject_weight.weight", nullptr,
         "attn_hyper_connection.block_inject_weight.weight is missing"},
        {"the final mixer's norm missing", "hyper_connection_mixer.hc_norm.weight", nullptr,
         "hyper_connection_mixer.hc_norm.weight is missing"},
        {"the router missing", "mlp.gate.weight", nullptr, "mlp.gate.weight is missing"},
        {"a short q projection (read past its end)", "self_attn.q_proj.weight", [](MtpTensor& t) { t.rows = 6144; },
         "self_attn.q_proj.weight is q8_0 6144 x 2560, the layer reads q8_0 12288 x 2560"},
        {"a norm in BF16", "attn_hyper_connection.hc_norm.weight", [](MtpTensor& t) { t.kind = "bf16"; },
         "attn_hyper_connection.hc_norm.weight is bf16 1 x 10240, the layer reads f32 1 x 10240"},
        {"the shared expert's down projection transposed", "mlp.shared_expert.down_proj.weight",
         [](MtpTensor& t) { std::swap(t.rows, t.cols); },
         "mlp.shared_expert.down_proj.weight is q8_0 640 x 2560, the layer reads q8_0 2560 x 640"},
    };
    for (const Case& c : cases) {
        e = mtp_tensors_problem(with(flash_next(), c.name, c.edit), fn);
        check(e == c.says, std::string(c.what) + ": refused (" + (e.empty() ? "taken" : e) + ")");
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
