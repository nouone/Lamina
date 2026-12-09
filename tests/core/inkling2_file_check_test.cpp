// tests/core/inkling2_file_check_test.cpp - Inkling 2's file check (inkling2_file_problem: the engine's load and
// lamina check) on synthetic GGUFs, no model and no GPU: a small two-layer file (a window layer, a full one) at widths
// the path's kernels take passes, with its experts' optional scales in F32 too; a scale of a type the load cannot read
// as floats (I32) is refused, as the load refuses it; so is a matrix of a type the path's kernels do not read.
#include "gguf_fixture.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/inkling2/geometry.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path =
            fs::temp_directory_path() / ("lamina-inkling2-file-check-test-" +
                                         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// widths the kernels take (kernel_limits: a head of 128 values, rows of whole 256 values), everything else small
constexpr uint64_t kEmbd = 256, kHeads = 2, kHeadsKv = 1, kHeadDim = 128, kExperts = 4, kTopK = 2, kFf = 256;
constexpr uint64_t kVocab = 32, kWindow = 32, kRel = 16, kRelExtent = 32, kConv = 4, kResBlock = 2;

/// unsloth's layout (inkling2) of two layers: a window layer, then a full one; no loop
std::vector<fixture::Kv> metadata() {
    using namespace fixture;
    const std::string p = "inkling2.";
    return {str("general.architecture", "inkling2"),
            u32(p + "block_count", 2),
            u32(p + "embedding_length", kEmbd),
            u32(p + "vocab_size", kVocab),
            u32(p + "vocab_size_unpadded", kVocab),
            f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
            u32(p + "attention.head_count", kHeads),
            u32(p + "attention.head_count_kv", kHeadsKv),
            u32(p + "attention.key_length", kHeadDim),
            u32(p + "attention.value_length", kHeadDim),
            u32s(p + "attention.sliding_window_pattern", {1, 0}),
            u32(p + "attention.sliding_window", kWindow),
            u32(p + "attention.relative_length", kRel),
            u32(p + "attention.relative_extent", kRelExtent),
            f32(p + "attention.qk_clip", 22.63f),
            f32(p + "attention.relative_clip", 8.0f),
            u32(p + "attention.log_scale_floor", 8192),
            f32(p + "attention.log_scale_alpha", 0.1f),
            u32(p + "shortconv.l_cache", kConv),
            u32(p + "attn_res.block_size", kResBlock),
            u32(p + "expert_count", kExperts),
            u32(p + "expert_used_count", kTopK),
            u32(p + "expert_feed_forward_length", kFf),
            f32(p + "expert_weights_scale", 8.0f),
            f32(p + "activation.situ_beta", 4.0f),
            f32(p + "activation.situ_linear_beta", 25.0f)};
}

/// The tensors the layout table names, of the types the check takes: the attention's matrices, the head and the
/// experts Q8_0, the rest F32; an optional one (the experts' scales) only where `types` names it, `types` overriding
/// any tensor's type.
std::vector<fixture::Tensor> tensors_of(const lamina::inkling2::Geometry& g,
                                        const std::map<std::string, uint32_t>& types) {
    static const char* const q8[] = {"attn_q.weight",      "attn_k.weight",           "attn_v.weight",
                                     "attn_output.weight", "attn_gate.weight",        "attn_rel.weight",
                                     "output.weight",      "ffn_gate_up_exps.weight", "ffn_down_exps.weight"};
    std::vector<fixture::Tensor> ts;
    uint8_t seed = 1;
    auto add = [&](const lamina::TensorWant& w) {
        const auto it = types.find(w.name);
        if (w.optional && it == types.end()) return;
        const std::string base = w.name.rfind("blk.", 0) == 0 ? w.name.substr(w.name.find('.', 4) + 1) : w.name;
        uint32_t type = lamina::GgmlType::F32;
        for (const char* n : q8)
            if (base == n) type = lamina::GgmlType::Q8_0;
        if (it != types.end()) type = it->second;
        ts.push_back({w.name, std::vector<uint64_t>(w.shape.begin(), w.shape.end()), type, seed++});
    };
    for (const auto& w : lamina::inkling2::global_tensors(g)) add(w);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (const auto& w : lamina::inkling2::layer_tensors(g, l)) add(w);
    return ts;
}

/// inkling2_file_problem of the file, its tensors' types as tensors_of sets them
std::string problem(const fs::path& dir, const std::map<std::string, uint32_t>& types = {}) {
    const fs::path meta = dir / "meta.gguf", file = dir / "inkling2.gguf";
    const std::vector<fixture::Kv> kv = metadata();
    fixture::write(meta, kv, {});
    lamina::inkling2::Geometry g;
    if (std::string e = lamina::inkling2::read_geometry(lamina::GgufFile(meta.string()), g); !e.empty())
        return "geometry: " + e;
    fixture::write(file, kv, tensors_of(g, types));
    return lamina::core::inkling2_file_problem(lamina::GgufModel::open(file.string()), {});
}
}   // namespace

int main() {
    TempDir dir;
    std::printf("inkling2_file_check_test\n");
    using lamina::GgmlType;
    {
        const std::string e = problem(dir.path);
        check(e.empty(), "a file at the kernels' widths passes" + (e.empty() ? "" : " (" + e + ")"));
    }
    const std::string gu = "blk.1.ffn_gate_up_exps.scale", dn = "blk.1.ffn_down_exps.scale";
    {
        const std::string e = problem(dir.path, {{gu, GgmlType::F32}, {dn, GgmlType::F32}});
        check(e.empty(), "the experts' scales in F32 pass" + (e.empty() ? "" : " (" + e + ")"));
    }
    for (const std::string& s : {gu, dn}) {
        const std::string e = problem(dir.path, {{s, GgmlType::I32}});
        check(e.find(s) != std::string::npos && e.find("no dequantizer") != std::string::npos,
              "an experts' scale in I32 (" + s + ") refused" + (e.empty() ? " (accepted)" : " (" + e + ")"));
    }
    {
        const std::string q = "blk.0.attn_q.weight";
        const std::string e = problem(dir.path, {{q, GgmlType::I32}});
        check(e.find(q) != std::string::npos, "a matrix in I32 refused" + (e.empty() ? " (accepted)" : " (" + e + ")"));
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
