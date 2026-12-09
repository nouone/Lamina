// tests/core/pack_hadamard_test.cpp - the pack's reading of prism.hadamard, the trellis experts' rotation (PackImage::
// build): identity signs (read as +1s of the experts' input widths, a vector for every user of the fold) and explicit
// ones of those widths build, an explicit set that lacks a width or holds none is refused, and so are widths whose sum
// wraps past 2^64 and a block size other than 128 (one past int's range too); a fold that lists an MTP block's weights
// (a layer past the trunk) is the drafter's refusal (mtp_fold_problem).  A one-layer model of two TQP5 experts at
// Flash-Next's widths, its three expert tensors folded (synthetic GGUFs, CPU only).
#include "gguf_fixture.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/pack_image.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace {

namespace K = lamina::kernels::cpu;

constexpr uint64_t kExperts = 2;
constexpr uint32_t kI32 = 5;   // a GGUF value type: int32

/// An int32 array's metadata value (the fixture writes u32 and string arrays alone)
fixture::Kv i32s(const std::string& key, const std::vector<int32_t>& v) {
    std::vector<uint8_t> b(4 + 8 + 4 * v.size());
    const uint64_t n = v.size();
    std::memcpy(b.data(), &kI32, 4);
    std::memcpy(b.data() + 4, &n, 8);
    std::memcpy(b.data() + 12, v.data(), 4 * v.size());
    return fixture::raw(key, 9, b);
}

constexpr uint32_t kU64 = 10;   // a GGUF value type: uint64

/// A uint64 metadata value (the fixture writes 32-bit integers alone)
fixture::Kv u64(const std::string& key, uint64_t v) {
    std::vector<uint8_t> b(8);
    std::memcpy(b.data(), &v, 8);
    return fixture::raw(key, kU64, b);
}

/// A uint64 array's metadata value
fixture::Kv u64s(const std::string& key, const std::vector<uint64_t>& v) {
    std::vector<uint8_t> b(4 + 8 + 8 * v.size());
    const uint64_t n = v.size();
    std::memcpy(b.data(), &kU64, 4);
    std::memcpy(b.data() + 4, &n, 8);
    std::memcpy(b.data() + 12, v.data(), 8 * v.size());
    return fixture::raw(key, 9, b);
}

/// prism.hadamard's keys: `mode` its sign mode, `widths` the widths of its sign vectors (explicit), each +1 and -1 in
/// turn; its block size `block`
std::vector<fixture::Kv> rotation(const std::string& mode, const std::vector<uint64_t>& widths,
                                  uint64_t block = K::kHadamardBlock) {
    std::vector<fixture::Kv> kv{
        fixture::u32("prism.hadamard.version", 1),
        u64("prism.hadamard.block_size", block),
        fixture::str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard"),
        fixture::str("prism.hadamard.axis", "input-last-dimension"),
        fixture::str("prism.hadamard.sign_mode", mode),
        fixture::strs("prism.hadamard.weight_names",
                      {"blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"})};
    if (mode == "explicit") {
        std::vector<int32_t> values;
        for (const uint64_t w : widths)
            for (uint64_t i = 0; i < w; ++i) values.push_back(i % 2 == 0 ? 1 : -1);
        kv.push_back(fixture::u32s("prism.hadamard.sign_widths", widths));
        kv.push_back(i32s("prism.hadamard.sign_values", values));
    }
    return kv;
}

/// The pack's refusal of the model with these keys ("" when it builds); `signs` the sign vectors it read
std::string pack_error(const std::filesystem::path& p, const std::vector<fixture::Kv>& kv,
                       std::map<int, std::vector<float>>& signs) {
    const uint64_t H = K::H, FF = K::FF;
    const struct {
        const char* name;
        std::vector<uint64_t> shape;
        uint32_t type;
    } ts[] = {{"token_embd.weight", {H, 4}, lamina::GgmlType::Q8_0},
              {"blk.0.ffn_gate_inp.weight", {H, kExperts}, lamina::GgmlType::F32},
              {"blk.0.ffn_gate_exps.weight", {H, FF, kExperts}, lamina::GgmlType::TQP5},
              {"blk.0.ffn_up_exps.weight", {H, FF, kExperts}, lamina::GgmlType::TQP5},
              {"blk.0.ffn_down_exps.weight", {FF, H, kExperts}, lamina::GgmlType::TQP5}};
    std::vector<fixture::Tensor> tensors;
    for (const auto& t : ts) {
        fixture::Tensor f;
        f.name = t.name;
        f.shape = t.shape;
        f.type = t.type;
        tensors.push_back(f);
    }
    fixture::write(p, kv, tensors);
    lamina::core::PackImage img;
    std::string err;
    signs.clear();
    if (!lamina::core::PackImage::build({p.string()}, img, err))
        return err.empty() ? "(refused without a reason)" : err;
    signs = img.hadamard().signs;
    return {};
}

}   // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "lamina_pack_hadamard_test";
    std::filesystem::create_directories(dir);
    const std::filesystem::path p = dir / "model.gguf";
    int bad = 0;
    auto expect = [&](const char* what, const std::string& err, const char* refusal) {
        const bool ok = refusal == nullptr ? err.empty() : err.find(refusal) != std::string::npos;
        if (!ok) {
            std::printf("FAIL: %s: %s\n", what, err.empty() ? "built" : err.c_str());
            ++bad;
        }
    };
    std::map<int, std::vector<float>> signs;
    // a vector of each width the experts take, +1s alone or not
    auto read_as = [&](const char* what, bool ones) {
        bool ok = signs.size() == 2;
        for (const int w : {K::H, K::FF}) {
            const auto it = signs.find(w);
            ok = ok && it != signs.end() && it->second.size() == (size_t) w &&
                 (std::count(it->second.begin(), it->second.end(), 1.0f) == w) == ones;
        }
        if (!ok) {
            std::printf("FAIL: %s read as %zu sign vectors, not %s of n_embd's and n_ff's widths\n", what, signs.size(),
                        ones ? "+1s" : "the file's");
            ++bad;
        }
    };
    // identity: +1s of each width
    expect("identity signs", pack_error(p, rotation("identity", {}), signs), nullptr);
    read_as("identity signs", true);
    // explicit: one vector a width the experts take (Gyro-L's widths, its order)
    expect("explicit signs", pack_error(p, rotation("explicit", {K::FF, K::H}), signs), nullptr);
    read_as("explicit signs", false);
    // an explicit set without the down projection's width, or with none at all
    expect("explicit signs without n_ff's", pack_error(p, rotation("explicit", {K::H}), signs), "sign vectors");
    expect("explicit signs, none given", pack_error(p, rotation("explicit", {}), signs), "sign vectors");
    expect("an unknown sign mode", pack_error(p, rotation("random", {}), signs), "an unknown sign mode");
    // widths whose sum wraps past 2^64 (one block, then 2^64 less one block): refused as not fitting the values
    std::vector<fixture::Kv> wrap = rotation("explicit", {K::kHadamardBlock});
    for (fixture::Kv& k : wrap)
        if (k.key == "prism.hadamard.sign_widths")
            k = u64s(k.key, {(uint64_t) K::kHadamardBlock, 0 - (uint64_t) K::kHadamardBlock});
    expect("sign widths whose sum wraps", pack_error(p, wrap, signs), "sign widths and values that do not fit");
    // a block size past int's range (its cast was undefined), and one of 64
    expect("a block of 2^40", pack_error(p, rotation("identity", {}, uint64_t(1) << 40), signs),
           "a block of 1.09951e+12");
    expect("a block of 64", pack_error(p, rotation("identity", {}, 64), signs), "a block of 64 values");
    // the drafter of a one-layer trunk's MTP block (blk.1): refused where the fold lists its weights, not otherwise
    auto fold_problem = [&](const std::vector<fixture::Kv>& kv) {
        fixture::write(p, kv, {});
        return lamina::core::mtp_fold_problem(lamina::GgufFile(p.string()), 1);
    };
    std::vector<fixture::Kv> block = rotation("identity", {});
    for (fixture::Kv& k : block)
        if (k.key == "prism.hadamard.weight_names")
            k = fixture::strs(k.key, {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                      "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight"});
    expect("a fold of the MTP block's experts", fold_problem(block), "blk.1.ffn_gate_exps.weight is Hadamard-folded");
    expect("a fold of the trunk's alone", fold_problem(rotation("identity", {})), nullptr);
    block.erase(block.begin());   // (prism.hadamard.version: no fold)
    expect("names without a fold", fold_problem(block), nullptr);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf(bad == 0 ? "pack_hadamard_test: ok\n" : "pack_hadamard_test: %d failed\n", bad);
    return bad == 0 ? 0 : 1;
}
