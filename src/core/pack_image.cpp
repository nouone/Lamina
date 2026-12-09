// src/core/pack_image.cpp - the native pack, computed from the model's GGUF at load.  See the header.
//
// In order: the shards and their tensors' sizes, the expert table, then the index rows and dense.bin's pieces with
// their conversions.
#include "lamina/core/pack_image.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/tq_cpu.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/artifact/gguf_split.hpp"
#include "lamina/core/ggml_floats.hpp"
#include "lamina/core/native_dense.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include "ggml.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

namespace lamina::core {
namespace {

using lamina::kernels::cpu::ExpertTable;

constexpr uint64_t kAlign = 64;   // ALIGN: every dense.bin piece and every arena row starts on 64 B
// elements converted at a time by `read`: a multiple of every block size, so only a range's ends split a block
constexpr uint64_t kChunk = 1ull << 20;

/// Elements and bytes per block (the reader's block_geometry): false for a type it cannot size.
bool block_of(uint32_t type, uint64_t& elems, uint64_t& bytes) {
    int be = 0, bb = 0;
    if (!lamina::block_geometry(type, be, bb)) return false;
    elems = (uint64_t) be;
    bytes = (uint64_t) bb;
    return true;
}

/// A type's name for the messages: ggml_type_name's, its id where it has none
std::string type_str(uint32_t t) {
    const char* name = lamina::ggml_type_name(t);
    return std::strcmp(name, "?") != 0 ? std::string(name) : "type" + std::to_string(t);
}

bool is_float(uint32_t t) { return t == GgmlType::F32 || t == GgmlType::F16 || t == GgmlType::BF16; }

template <size_t N> bool one_of(uint32_t t, const uint32_t (&set)[N]) { return std::find(set, set + N, t) != set + N; }

bool starts_with(const std::string& s, const char* p) { return s.compare(0, std::strlen(p), p) == 0; }
bool ends_with(const std::string& s, const char* p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}

/// is_expert: the routed experts, which the expert table describes and the engine reads from the GGUF.
bool is_expert(const std::string& name) { return starts_with(name, "blk.") && ends_with(name, "_exps.weight"); }

/// prism.hadamard's transform as this engine applies it: version 1, blocks of kHadamardBlock values, the normalized
/// Sylvester transform along the input dimension, no rotated embedding; its sign mode into `mode`.  "" or the refusal.
std::string hadamard_transform_problem(const lamina::GgufFile& meta, std::string& mode) {
    if (meta.get("prism.hadamard.version")->num() != 1.0) return "prism.hadamard: an unknown version";
    // the block size compared as read (a cast to int of a value past int's range is undefined): the kernels' registers
    // and warps are cut for one
    const lamina::MetaValue* blk = meta.get("prism.hadamard.block_size");
    const double read_block = blk != nullptr ? blk->num() : 0.0;
    const int block = kernels::cpu::kHadamardBlock;
    if (read_block != block) {
        char got[32];
        std::snprintf(got, sizeof got, "%g", read_block);
        return std::string("prism.hadamard: a block of ") + got + " values; this engine rotates " +
               std::to_string(block);
    }
    if (lamina::meta_string(meta, "prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard" ||
        lamina::meta_string(meta, "prism.hadamard.axis") != "input-last-dimension")
        return "prism.hadamard: an unknown transform or axis";
    if (meta.get("prism.hadamard.inverse_weight_names") != nullptr)
        return "prism.hadamard: a rotated token embedding, which this engine does not read";
    mode = lamina::meta_string(meta, "prism.hadamard.sign_mode");
    if (mode != "identity" && mode != "explicit") return "prism.hadamard: an unknown sign mode";
    return {};
}

/// The trunk's folded weights (prism.hadamard.weight_names) as `h.roles`: the routed experts' alone, each once, gate
/// and up together.  "" or the refusal.
std::string hadamard_roles_problem(const lamina::GgufFile& meta, int64_t n_layers,
                                   lamina::kernels::cpu::HadamardSpec& h) {
    const lamina::MetaValue* names = meta.get("prism.hadamard.weight_names");
    if (names == nullptr || names->type != lamina::MetaType::ARRAY || names->items.size() != names->count ||
        names->count == 0)
        return "prism.hadamard: no list of folded weights";
    static const struct {
        const char* suffix;
        uint8_t bit;
    } roles[] = {{".ffn_gate_exps.weight", 1}, {".ffn_up_exps.weight", 2}, {".ffn_down_exps.weight", 4}};
    h.roles.assign((size_t) n_layers, 0);
    for (const lamina::MetaValue& n : names->items) {
        if (past_trunk(n.s, n_layers)) continue;   // an in-file MTP block's experts, which the trunk does not read
        uint8_t bit = 0;
        for (const auto& r : roles)
            if (ends_with(n.s, r.suffix)) bit = r.bit;
        const int64_t l = lamina::block_layer(n.s);
        if (bit == 0 || l < 0 || l >= n_layers || (h.roles[(size_t) l] & bit) != 0)
            return "prism.hadamard folds " + n.s + "; this engine rotates the routed experts' inputs only, once each";
        h.roles[(size_t) l] |= bit;
    }
    for (int64_t l = 0; l < n_layers; ++l)
        if (((h.roles[(size_t) l] & 1) != 0) != ((h.roles[(size_t) l] & 2) != 0))
            return "layer " + std::to_string(l) +
                   ": prism.hadamard folds only one of gate and up, which share an input";
    return {};
}

/// prism.hadamard's explicit sign vectors as `h.signs`: whole blocks a width, each width once, +1 and -1 alone, every
/// value taken.  "" or the refusal.
std::string hadamard_signs_problem(const lamina::GgufFile& meta, lamina::kernels::cpu::HadamardSpec& h) {
    const lamina::MetaValue* sw = meta.get("prism.hadamard.sign_widths");
    const lamina::MetaValue* sv = meta.get("prism.hadamard.sign_values");
    if (sw == nullptr || sv == nullptr || sw->type != lamina::MetaType::ARRAY || sv->type != lamina::MetaType::ARRAY ||
        sv->items.size() != sv->count)
        return "prism.hadamard: no sign vectors";
    const std::string unfit = "prism.hadamard: sign widths and values that do not fit";
    uint64_t at = 0;
    for (const lamina::MetaValue& w : sw->items) {
        const uint64_t width = w.u;
        // (what is left of the values bounds it, so no sum wraps and a width taken is an int: the values are an array
        // the reader kept, of kMetaArrayKept at most)
        if (width == 0 || width % (uint64_t) kernels::cpu::kHadamardBlock != 0 || width > sv->count - at ||
            h.signs.count((int) width) != 0)
            return unfit;
        std::vector<float>& v = h.signs[(int) width];
        v.resize((size_t) width);
        for (uint64_t i = 0; i < width; ++i) {
            const int64_t sign = (int64_t) sv->items[(size_t) (at + i)].u;
            if (sign != 1 && sign != -1) return "prism.hadamard: a sign that is not +1 or -1";
            v[(size_t) i] = (float) sign;
        }
        at += width;
    }
    return at == sv->count ? std::string() : unfit;
}

/// prism.hadamard.*, what a Hadamard-folded file says of its experts (hadamard.hpp): into `h` (block 0 without the
/// metadata), or false with the reason.  What this engine cannot apply is refused: a folded weight run unrotated
/// computes plausible garbage.  Identity signs become +1s of the experts' input widths, `n_embd` (gate and up) and
/// `n_ff` (down): every user of a fold then rotates with a sign vector (the prompt path's quantizers rotate only where
/// given one).
bool read_hadamard(const lamina::GgufFile& meta, int64_t n_layers, uint64_t n_embd, uint64_t n_ff,
                   lamina::kernels::cpu::HadamardSpec& h, std::string& err) {
    if (meta.get("prism.hadamard.version") == nullptr) return true;
    std::string mode;
    err = hadamard_transform_problem(meta, mode);
    if (err.empty()) err = hadamard_roles_problem(meta, n_layers, h);
    if (err.empty() && mode == "explicit") err = hadamard_signs_problem(meta, h);
    if (!err.empty()) return false;
    if (mode != "explicit")
        for (const uint64_t width : {n_embd, n_ff}) h.signs[(int) width].assign((size_t) width, 1.0f);
    h.block = kernels::cpu::kHadamardBlock;
    return true;
}

/// FORM: the float form the engine reads a pack tensor in (name without `blk.N.`); -1 = none, served from the
/// GGUF when quantized, written as stored when a float.
int form_of(const std::string& name) {
    struct F {
        const char* suffix;
        uint32_t type;
    };
    static const F forms[] = {
        {"ffn_gate_inp.weight", GgmlType::BF16},   {"ffn_gate_inp_shexp.weight", GgmlType::BF16},
        {"hc_attn_down.weight", GgmlType::BF16},   {"hc_attn_up.weight", GgmlType::BF16},
        {"hc_attn_inject.weight", GgmlType::BF16}, {"hc_ffn_down.weight", GgmlType::BF16},
        {"hc_ffn_up.weight", GgmlType::BF16},      {"hc_ffn_inject.weight", GgmlType::BF16},
        {"output_hc_down.weight", GgmlType::BF16}, {"output_hc_up.weight", GgmlType::BF16},
        {"indexer.k_proj.weight", GgmlType::BF16}, {"indexer.q_proj.weight", GgmlType::BF16},
        {"ssm_alpha.weight", GgmlType::BF16},      {"ssm_beta.weight", GgmlType::BF16},
        {"ple_key.weight", GgmlType::BF16},        {"ple_value.weight", GgmlType::BF16},
        {"ple_conv1d.weight", GgmlType::F16},      {"attn_q_norm.weight", GgmlType::F32},
        {"attn_k_norm.weight", GgmlType::F32},     {"hc_attn_norm.weight", GgmlType::F32},
        {"hc_ffn_norm.weight", GgmlType::F32},     {"output_hc_norm.weight", GgmlType::F32},
        {"indexer.q_norm.weight", GgmlType::F32},  {"indexer.k_norm.weight", GgmlType::F32},
        {"ple_norm_conv.weight", GgmlType::F32},   {"ple_norm_key.weight", GgmlType::F32},
        {"ple_norm_query.weight", GgmlType::F32},  {"ssm_a", GgmlType::F32},
        {"ssm_conv1d.weight", GgmlType::F32},      {"ssm_dt.bias", GgmlType::F32},
        {"ssm_norm.weight", GgmlType::F32},
    };
    std::string_view rest;   // (the name without its blk.N.)
    const std::string s = lamina::block_layer(name, &rest) >= 0 ? std::string(rest) : name;
    for (const F& f : forms)
        if (s == f.suffix) return (int) f.type;
    return -1;
}

/// The types NativeHead and NativeDense read (native_mmvq_supported; NativeDense a BF16 projection too): the dense
/// projections' and the PLE key's the engine serves from the GGUF (the prefill dequantizes each of them, dequant_f16)
bool mmvq_type(uint32_t type) { return lamina::kernels::native_mmvq_supported((int) type); }

/// native_problem: why the engine cannot serve the quantized tensor `name` of a model of `n_layers` trunk layers from
/// the GGUF, or "".  The embedding's types are NativeEmbed's (iq_supported, as model_check's).
std::string native_problem(const std::string& name, uint32_t type, int64_t n_layers) {
    bool served = false;
    if (name == "token_embd.weight") {
        if (lamina::kernels::iq_supported((int) type)) return {};
        served = true;
    } else if (name == "output.weight") {
        if (mmvq_type(type)) return {};
        served = true;
    } else if (native_dense_name(name, true, n_layers)) {
        if (native_dense_served(name, type, true, n_layers)) return {};
        served = true;
    }
    return served ? name + " is " + type_str(type) + ", a type the engine has no kernels for"
                  : name + " is " + type_str(type) + ": the engine reads it neither from the GGUF nor in a float form";
}

/// `n` values in the piece's engine form at `out` (BF16 and F16 round to nearest-even, as gguf-py's quantize(BF16)
/// and numpy's astype(float16) do), or false with the refusal.
bool encode(const PackImage::Piece& p, const float* v, size_t n, uint8_t* out, std::string& err) {
    switch (p.conv) {
        case PackImage::Conv::ToBf16: {
            // the refusal is decided after the loop, so the loop vectorizes (an exit inside it took 2.2x as long)
            unsigned nonfinite = 0;
            for (size_t i = 0; i < n; ++i) {
                nonfinite |= !(std::fabs(v[i]) <= FLT_MAX);
                const uint16_t h = lamina::kernels::bf16_from_f32(v[i]);
                std::memcpy(out + i * 2, &h, 2);
            }
            if (nonfinite) {
                err = p.type == GgmlType::F32 ? p.name + " is F32 with non-finite values; refused rather than converted"
                                              : p.name + ": cannot convert non-finite weights to BF16";
                return false;
            }
            return true;
        }
        case PackImage::Conv::ToF16:
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(v[i])) {
                    err = p.name + ": cannot convert non-finite weights to F16";
                    return false;
                }
                const uint16_t h = lamina::kernels::f16_from_f32(v[i]);
                if ((h & 0x7FFFu) == 0x7C00u) {
                    err = p.name + ": a value is beyond F16's range, which the engine reads it as";
                    return false;
                }
                std::memcpy(out + i * 2, &h, 2);
            }
            return true;
        case PackImage::Conv::ToF32: std::memcpy(out, v, n * 4); return true;
        case PackImage::Conv::Copy: break;
    }
    return false;
}

bool read_shard(const std::vector<std::string>& shards, std::vector<std::FILE*>& files, size_t s, uint64_t off,
                void* dst, size_t n, std::string& err) {
    std::FILE*& f = files[s];
    if (f == nullptr && (f = std::fopen(shards[s].c_str(), "rb")) == nullptr) {
        err = "cannot open " + shards[s];
        return false;
    }
#if defined(_WIN32)
    const bool sought = _fseeki64(f, (long long) off, SEEK_SET) == 0;
#else
    const bool sought = fseeko(f, (off_t) off, SEEK_SET) == 0;
#endif
    if (!sought) {
        err = shards[s] + ": seek failed";
        return false;
    }
    if (std::fread(dst, 1, n, f) != n) {
        err = shards[s] + ": short read";
        return false;
    }
    return true;
}

/// Bytes [rel, rel + n) of piece `p` in dense.bin into `out`: a copy, or the elements that cover them converted
/// (their source blocks read whole, a chunk at a time).
bool piece_bytes(const PackImage::Piece& p, const std::vector<std::string>& shards, std::vector<std::FILE*>& files,
                 uint64_t rel, size_t n, uint8_t* out, std::string& err) {
    if (p.conv == PackImage::Conv::Copy) return read_shard(shards, files, p.shard, p.src_off + rel, out, n, err);
    const uint64_t dsz = p.conv == PackImage::Conv::ToF32 ? 4 : 2;
    uint64_t be = 1, bb = 4;
    block_of(p.type, be, bb);
    const uint64_t e_end = (rel + n + dsz - 1) / dsz;
    std::vector<uint8_t> src, part;
    std::vector<float> vals;
    for (uint64_t c0 = rel / dsz; c0 < e_end;) {
        const uint64_t c1 = std::min<uint64_t>(e_end, (c0 / kChunk + 1) * kChunk);
        const uint64_t b0 = c0 / be, b1 = (c1 + be - 1) / be;
        src.resize((size_t) ((b1 - b0) * bb));
        vals.resize((size_t) ((b1 - b0) * be));
        if (!read_shard(shards, files, p.shard, p.src_off + b0 * bb, src.data(), src.size(), err)) return false;
        read_floats(p.type, src.data(), vals.size(), vals.data());   // (a type build() took: floats_readable)
        const float* v = vals.data() + (c0 - b0 * be);
        // the bytes of elements [c0, c1) that the range asks for: all of them but at its two ends
        const uint64_t lo = std::max<uint64_t>(c0 * dsz, rel), hi = std::min<uint64_t>(c1 * dsz, rel + n);
        if (lo == c0 * dsz && hi == c1 * dsz) {
            if (!encode(p, v, (size_t) (c1 - c0), out + (lo - rel), err)) return false;
        } else {
            part.resize((size_t) ((c1 - c0) * dsz));
            if (!encode(p, v, (size_t) (c1 - c0), part.data(), err)) return false;
            std::memcpy(out + (lo - rel), part.data() + (lo - c0 * dsz), (size_t) (hi - lo));
        }
        c0 = c1;
    }
    return true;
}

std::string file_name(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

/// Every tensor of the trunk inside its shard (an in-file MTP block after the trunk is the draft layer's, core/mtp.hpp)
bool tensors_in_bounds(const lamina::GgufModel& model, int64_t trunk, std::string& err) {
    for (size_t s = 0; s < model.size(); ++s) {
        const GgufFile& g = model.shard(s);
        for (const TensorInfo& t : g.tensors()) {
            if (past_trunk(t.name, trunk)) continue;
            if (!g.in_bounds(t)) {
                err = file_name(g.path()) + ": unsupported or truncated tensor " + t.name;
                return false;
            }
        }
    }
    return true;
}

/// The routed experts' layers: one past the highest layer number their tensors name
bool expert_layers(const lamina::GgufModel& model, int64_t trunk, int64_t& n_layers, std::string& err) {
    bool experts = false;
    n_layers = 0;
    for (size_t s = 0; s < model.size(); ++s)
        for (const TensorInfo& t : model.shard(s).tensors()) {
            if (!is_expert(t.name) || past_trunk(t.name, trunk)) continue;
            const size_t dot = t.name.find('.', 4);
            const std::string num = t.name.substr(4, dot - 4);
            if (num.empty() || num.size() > 6 || num.find_first_not_of("0123456789") != std::string::npos) {
                err = t.name + ": an expert tensor without a layer number";
                return false;
            }
            experts = true;
            n_layers = std::max<int64_t>(n_layers, std::atoll(num.c_str()) + 1);
        }
    if (!experts) err = "the model has no expert tensors (blk.N.ffn_{gate,up,down}_exps.weight)";
    return experts;
}

/// The experts each layer's router keeps (pruned models ship fewer than 512): the same in every layer
bool router_experts(const lamina::GgufModel& model, int64_t n_layers, int64_t& n_expert, std::string& err) {
    n_expert = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        const std::string name = lamina::block_name(l, "ffn_gate_inp.weight");
        const TensorInfo* r = model.find(name);
        if (r == nullptr || r->shape.size() < 2 || r->shape[1] == 0) {
            err = "layer " + std::to_string(l) + ": " +
                  (r == nullptr ? "missing " + name : name + " is not [n_embd, n_expert]") + " (the router)";
            return false;
        }
        if (l == 0) n_expert = (int64_t) r->shape[1];
        if ((int64_t) r->shape[1] != n_expert) {
            err = "the routers disagree on the expert count; a per-layer pruned model cannot be packed";
            return false;
        }
    }
    return true;
}

/// Layer l's experts into `out`: gate, up and down [*, *, n_expert] of whole blocks, gate and up alike, [n_embd, n_ff]
/// and a down projection back as layer 0's (whose widths set `n_embd` and `n_ff`), in a type the engine has kernels
/// for and whose scales the pack's layout holds
bool expert_layer(const lamina::GgufModel& model, int64_t l, int64_t n_expert, int64_t& n_embd, int64_t& n_ff,
                  ExpertTable::Layer& out, std::string& err) {
    static const char* const roles[3] = {"gate", "up", "down"};
    const std::string at = "layer " + std::to_string(l) + ": ";
    const TensorInfo* ts[3] = {};
    std::string missing;
    for (int r = 0; r < 3; ++r) {
        const std::string name = lamina::block_name(l, std::string("ffn_") + roles[r] + "_exps.weight");
        if ((ts[r] = model.find(name)) == nullptr) missing += (missing.empty() ? "" : ", ") + name;
    }
    if (!missing.empty()) {
        err = at + "missing " + missing;
        return false;
    }
    uint64_t per[3] = {};
    for (int r = 0; r < 3; ++r) {
        const uint64_t bytes = tensor_payload_bytes(*ts[r]);
        if (bytes == 0 || ts[r]->shape.size() != 3 || (int64_t) ts[r]->shape[2] != n_expert) {
            err = at + "an expert tensor is not [*, *, " + std::to_string(n_expert) + "] of whole blocks";
            return false;
        }
        per[r] = bytes / (uint64_t) n_expert;
    }
    if (ts[0]->type != ts[1]->type) {   // (their widths: below)
        err = at + "gate and up differ in type";
        return false;
    }
    if (l == 0) {
        n_embd = (int64_t) ts[0]->shape[0];
        n_ff = (int64_t) ts[0]->shape[1];
    }
    const uint64_t E = (uint64_t) n_embd, F = (uint64_t) n_ff;
    if (ts[0]->shape[0] != E || ts[1]->shape[0] != E || ts[2]->shape[1] != E || ts[0]->shape[1] != F ||
        ts[1]->shape[1] != F || ts[2]->shape[0] != F) {
        err = at + "its experts are not [" + std::to_string(n_embd) + ", " + std::to_string(n_ff) +
              "] gate and up and a down projection back, as layer 0's";
        return false;
    }
    if (ts[0]->type == GgmlType::NVFP4 || ts[2]->type == GgmlType::NVFP4) {
        // (the GGUF keeps these experts' scales beside their blobs, which the pack's layout has no room for)
        err = at + "NVFP4 experts, whose scales this path's pack does not take";
        return false;
    }
    // past Q2_0, the last of ggml's types the expert kernels may take (F8_E4M3, MXFP8 and the forks' ids after it),
    // only where the engine has kernels: its trellis types
    for (int r = 0; r < 3; ++r)
        if (ts[r]->type > GgmlType::Q2_0 && !lamina::kernels::cpu::tq_supported((int) ts[r]->type)) {
            err = at + "experts in " + type_str(ts[r]->type) + ", a type this engine has no kernels for";
            return false;
        }
    out.gu_type = (int) ts[0]->type;
    out.d_type = (int) ts[2]->type;
    out.blob = per[0] + per[1] + per[2];
    return true;
}

/// The routed experts' table: their layers, count and widths, each layer's formats and blob
bool expert_table(const lamina::GgufModel& model, int64_t trunk, ExpertTable& out, std::string& err) {
    int64_t n_layers = 0;
    if (!expert_layers(model, trunk, n_layers, err) || !router_experts(model, n_layers, out.n_expert, err))
        return false;
    out.layers.assign((size_t) n_layers, {});
    for (int64_t l = 0; l < n_layers; ++l)
        if (!expert_layer(model, l, out.n_expert, out.n_embd, out.n_ff, out.layers[(size_t) l], err)) return false;
    return true;
}

/// The rotation the kernels take: the trellis experts rotated, and only they, at Flash-Next's widths, with sign
/// vectors of those widths
bool rotation_fits(const ExpertTable& table, const lamina::kernels::cpu::HadamardSpec& h, std::string& err) {
    namespace C = lamina::kernels::cpu;
    for (int64_t l = 0; l < (int64_t) table.layers.size(); ++l) {
        const ExpertTable::Layer& e = table.layers[(size_t) l];
        if (C::tq_supported(e.gu_type) != h.gu(l) || C::tq_supported(e.d_type) != h.down(l)) {
            err = "layer " + std::to_string(l) + ": " + type_str((uint32_t) e.gu_type) + " / " +
                  type_str((uint32_t) e.d_type) + " experts" +
                  (h.any() ? " folded otherwise than their formats" : " without prism.hadamard's rotation") +
                  "; this engine rotates the trellis formats, and only them";
            return false;
        }
    }
    if (!h.any()) return true;
    if (table.n_embd != C::H || table.n_ff != C::FF) {
        err = "prism.hadamard: this engine rotates experts of Flash-Next's widths (" + std::to_string(C::H) + ", " +
              std::to_string(C::FF) + ") alone, and these are " + std::to_string(table.n_embd) + " and " +
              std::to_string(table.n_ff);
        return false;
    }
    if (h.signs.count((int) C::H) == 0 || h.signs.count((int) C::FF) == 0) {
        err = "prism.hadamard: this engine's rotation takes sign vectors of the experts' widths";
        return false;
    }
    return true;
}

/// A non-expert tensor of the index: its shard, whether the engine serves it from the GGUF, the float form it reads
struct IndexTensor {
    const TensorInfo* t;
    size_t shard;
    bool native;
    int form;
};

/// The index's tensors: every non-expert one of the trunk in the shards' order but the PLE table, each a native
/// tensor or one in a float form.  Refused before anything is read: a tensor of more than two dimensions, and the
/// ones the engine has neither kernels nor a float form for (the first eight named).
bool index_tensors(const lamina::GgufModel& model, int64_t trunk, std::vector<IndexTensor>& out, std::string& err) {
    std::vector<std::string> problems;
    for (size_t s = 0; s < model.size(); ++s)
        for (const TensorInfo& t : model.shard(s).tensors()) {
            if (is_expert(t.name) || t.name == "per_layer_token_embd.weight" || past_trunk(t.name, trunk))
                continue;   // the PLE table, an in-file MTP block
            if (t.shape.size() > 2) {
                err =
                    "tensor " + t.name + " has " + std::to_string(t.shape.size()) + " dimensions; the index holds two";
                return false;
            }
            const int form = form_of(t.name);
            // a BF16 projection too: NativeDense serves it from the GGUF
            const bool native =
                (!is_float(t.type) && (form < 0 || (ends_with(t.name, ".ple_key.weight") &&
                                                    starts_with(t.name, "blk.") && mmvq_type(t.type)))) ||
                (form < 0 && native_dense_served(t.name, t.type, false, trunk));
            if (native) {
                std::string why = native_problem(t.name, t.type, trunk);
                if (!why.empty()) problems.push_back(std::move(why));
            } else if (!floats_readable(t.type)) {
                problems.push_back(t.name + " is " + type_str(t.type) +
                                   ", which this engine cannot dequantize to the " + type_str((uint32_t) form) +
                                   " it reads");
            }
            out.push_back({&t, s, native, form});
        }
    if (problems.empty()) return true;
    for (size_t i = 0; i < problems.size() && i < 8; ++i) err += (i ? "; " : "") + problems[i];
    if (problems.size() > 8) err += "; ... and " + std::to_string(problems.size() - 8) + " more";
    return false;
}

/// The index: a row a tensor of `index_tensors`.  Quantized ones the engine reads from the GGUF are rows of their
/// shape; the floats it reads from the pack go into dense.bin in the form it reads them (FORM), converted where stored
/// otherwise - dequantized and rounded too, the only form an ordinary quant's quantized projections have for this
/// engine.  dense.bin's pieces at the arena's alignment: its rows' offsets are the arena's.
void dense_index(const lamina::GgufModel& model, const std::vector<IndexTensor>& tensors, PackIndex& index,
                 std::vector<PackImage::Piece>& pieces) {
    using Conv = PackImage::Conv;
    index.align = kAlign;
    index.pool = 0;
    for (const IndexTensor& d : tensors) {
        const TensorInfo& t = *d.t;
        IndexRow row;
        row.name = t.name;
        row.ne0 = (int64_t) t.shape[0];
        row.ne1 = t.shape.size() > 1 ? (int64_t) t.shape[1] : 0;
        row.dst_off = index.pool;
        if (d.native) {   // its shape alone
            index.rows.push_back(std::move(row));
            continue;
        }
        // as stored when that is the form (or there is none), else converted to the form; the row's kind is the form's
        PackImage::Piece p;
        p.name = t.name;
        p.shard = d.shard;
        p.type = t.type;
        p.src_bytes = tensor_payload_bytes(t);
        p.src_off = model.shard(d.shard).data_start() + t.offset;
        p.off = index.pool;
        const uint32_t to = d.form < 0 ? t.type : (uint32_t) d.form;
        p.conv = to == t.type           ? Conv::Copy
                 : to == GgmlType::BF16 ? Conv::ToBf16
                 : to == GgmlType::F16  ? Conv::ToF16
                                        : Conv::ToF32;
        p.bytes = p.conv == Conv::Copy ? p.src_bytes : t.elements() * (p.conv == Conv::ToF32 ? 4 : 2);
        row.kind = to == GgmlType::BF16 ? WeightKind::Bf16 : to == GgmlType::F16 ? WeightKind::F16 : WeightKind::F32;
        row.src_off = p.off;
        row.src_bytes = row.dst_bytes = p.bytes;
        index.pool += (p.bytes + kAlign - 1) / kAlign * kAlign;
        index.rows.push_back(std::move(row));
        pieces.push_back(std::move(p));
    }
}

}   // namespace

bool PackImage::build(const std::vector<std::string>& shards, PackImage& out, std::string& err) {
    if (shards.empty()) {
        err = "the pack: no model file";
        return false;
    }
    PackImage img;
    img.source_ = file_name(shards.front());
    img.shards_ = shards;
    try {
        const lamina::GgufModel model(img.shards_);
        // the trunk's layers: an in-file MTP block after them is the draft layer's (core/mtp.hpp), not the pack's
        const int64_t trunk = trunk_layers(model.meta());
        // the expert table first, so a model that cannot be packed is refused before the rest
        ExpertTable& ex = img.experts_;
        std::vector<IndexTensor> tensors;
        if (!tensors_in_bounds(model, trunk, err) || !expert_table(model, trunk, ex, err) ||
            !read_hadamard(model.meta(), (int64_t) ex.layers.size(), (uint64_t) ex.n_embd, (uint64_t) ex.n_ff,
                           img.hadamard_, err) ||
            !rotation_fits(ex, img.hadamard_, err) || !index_tensors(model, trunk, tensors, err))
            return false;
        dense_index(model, tensors, img.index_, img.pieces_);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    for (const IndexRow& r : img.index_.rows) img.served_ += r.kind == WeightKind::Native;
    out = std::move(img);
    return true;
}

bool PackImage::read(uint64_t offset, size_t n, void* dst, std::string& err) const {
    const uint64_t dense = dense_bytes();
    if (offset > dense || n > dense - offset) {
        err = where() + ": dense.bin bytes " + std::to_string(offset) + " + " + std::to_string(n) +
              " are past its end (" + std::to_string(dense) + " B)";
        return false;
    }
    std::vector<std::FILE*> files(shards_.size(), nullptr);
    struct Closer {
        std::vector<std::FILE*>& f;
        ~Closer() {
            for (std::FILE* x : f)
                if (x) std::fclose(x);
        }
    } closer{files};
    uint8_t* o = (uint8_t*) dst;
    uint64_t at = offset;
    size_t left = n;
    // the first piece that ends past `offset`; between pieces (and after the last) the padding is zeros
    auto it =
        std::partition_point(pieces_.begin(), pieces_.end(), [&](const Piece& p) { return p.off + p.bytes <= offset; });
    while (left > 0) {
        if (it == pieces_.end() || at < it->off) {
            const size_t z = (size_t) std::min<uint64_t>(left, (it == pieces_.end() ? dense : it->off) - at);
            std::memset(o, 0, z);
            o += z;
            at += z;
            left -= z;
            continue;
        }
        const size_t take = (size_t) std::min<uint64_t>(left, it->bytes - (at - it->off));
        if (!piece_bytes(*it, shards_, files, at - it->off, take, o, err)) return false;
        o += take;
        at += take;
        left -= take;
        ++it;
    }
    return true;
}

}   // namespace lamina::core
