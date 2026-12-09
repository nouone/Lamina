// tests/core/gguf_fixture.hpp - synthetic GGUF v3 files for the loader tests (no gguf-py, no model, no GPU).
//
// A file is a header, metadata (strings, integers, f32, and arrays of u32 or strings), a tensor directory whose offsets
// are 32-byte aligned in the data section, and the tensors'
// payloads, each filled with a pattern the test can recognise.
#pragma once

#include "lamina/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fixture {

struct Kv {
    std::string key;
    uint32_t type = 8;   ///< GGUF value type: 8 string, 2 u16, 4 u32, 5 i32, 6 f32, 9 array
    std::string s;
    uint64_t u = 0;
    float f = 0;
    uint32_t elem = 4;   ///< arrays: 4 u32 (`arr`) or 8 string (`sarr`)
    std::vector<uint64_t> arr;
    std::vector<std::string> sarr;
    std::vector<uint8_t> raw;   ///< any type's value as its bytes, written as they are (`raw`)
};
// fields set by name: a braced Kv{...} that stops short warns under -Wmissing-field-initializers (clang -Wextra)
inline Kv make_kv(const std::string& k, uint32_t type) {
    Kv r;
    r.key = k;
    r.type = type;
    return r;
}
inline Kv str(const std::string& k, const std::string& v) {
    Kv r = make_kv(k, 8);
    r.s = v;
    return r;
}
inline Kv u16(const std::string& k, uint64_t v) {
    Kv r = make_kv(k, 2);
    r.u = v;
    return r;
}
inline Kv i32(const std::string& k, uint64_t v) {
    Kv r = make_kv(k, 5);
    r.u = v;
    return r;
}
inline Kv u32(const std::string& k, uint64_t v) {
    Kv r = make_kv(k, 4);
    r.u = v;
    return r;
}
inline Kv f32(const std::string& k, float v) {
    Kv r = make_kv(k, 6);
    r.f = v;
    return r;
}
inline Kv u32s(const std::string& k, std::vector<uint64_t> v) {
    Kv r = make_kv(k, 9);
    r.arr = std::move(v);
    return r;
}
inline Kv strs(const std::string& k, std::vector<std::string> v) {
    Kv r = make_kv(k, 9);
    r.elem = 8;
    r.sarr = std::move(v);
    return r;
}
inline Kv str_array(const std::string& k, std::vector<std::string> v) { return strs(k, std::move(v)); }
/// A value of any type, `bytes` its encoding (an array's: its element type, its count, its elements)
inline Kv raw(const std::string& k, uint32_t type, std::vector<uint8_t> bytes) {
    Kv r = make_kv(k, type);
    r.raw = std::move(bytes);
    return r;
}

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;   ///< GGUF order: dim 0 varies fastest
    uint32_t type = 0;
    uint8_t seed = 1;   ///< payload byte i is (seed * 131 + i * 7 + i / 4093) & 0xff
};

inline uint8_t pattern(uint8_t seed, uint64_t i) { return (uint8_t) ((seed * 131u + i * 7u + i / 4093u) & 0xffu); }

/// The split keys llama.cpp's gguf-split writes (u16 split.no / split.count, i32 split.tensors.count).
inline std::vector<Kv> split_keys(uint64_t no, uint64_t count, uint64_t tensors) {
    return {u16("split.no", no), u16("split.count", count), i32("split.tensors.count", tensors)};
}

struct Written {
    uint64_t data_start = 0;
    std::vector<uint64_t> offsets;   ///< per tensor, from data_start
    uint64_t size = 0;
};

/// Where write() puts the tensors, where it is not the default: each one's offset in the data section and its payload's
/// bytes (default: packed in their order, each at a multiple of `alignment`, the data section's start too; a payload
/// its type's size)
struct Layout {
    std::vector<uint64_t> offsets, sizes;
    uint64_t alignment = 32;
};

/// A model's dimensions as its GGUF metadata carries them (qwen35moe's and qwen4exp's keys)
struct Dims {
    uint64_t block_count, embd, heads, heads_kv, key_len, experts, used, ff, ff_sh, conv, state, groups, v_heads, inner,
        interval, nextn, hc, hc_lr, idx_heads, idx_key;
};
// Qwen3.6-35B-A3B (unsloth/Qwen3.6-35B-A3B-MTP-GGUF, every quant) and Qwen3.8-Flash-Next, as their files say
inline constexpr Dims kQwen36 = {41, 2048, 16, 2, 256, 256, 8, 512, 512, 4, 128, 16, 32, 4096, 4, 1, 0, 0, 0, 0};
inline constexpr Dims kFlashNext = {48,  2560, 24, 2,    256, 512, 10, 640, 640, 4,
                                    128, 16,   48, 6144, 4,   0,   4,  320, 4,   128};
// a `nextn` the metadata does not carry (qwen35moe: no nextn_predict_layers key)
inline constexpr uint64_t kNoKey = ~0ull;

/// `arch`'s metadata of `d` and a vocabulary of `vocab` tokens
inline std::vector<Kv> metadata(const char* arch, const Dims& d, uint64_t vocab) {
    const std::string p = std::string(arch) + ".";
    std::vector<Kv> kv = {str("general.architecture", arch),
                          u32(p + "block_count", d.block_count),
                          u32(p + "embedding_length", d.embd),
                          u32(p + "attention.head_count", d.heads),
                          u32(p + "attention.head_count_kv", d.heads_kv),
                          u32(p + "attention.key_length", d.key_len),
                          u32(p + "attention.value_length", d.key_len),
                          u32(p + "expert_count", d.experts),
                          u32(p + "expert_used_count", d.used),
                          u32(p + "expert_feed_forward_length", d.ff),
                          u32(p + "expert_shared_feed_forward_length", d.ff_sh),
                          u32(p + "ssm.conv_kernel", d.conv),
                          u32(p + "ssm.state_size", d.state),
                          u32(p + "ssm.group_count", d.groups),
                          u32(p + "ssm.time_step_rank", d.v_heads),
                          u32(p + "ssm.inner_size", d.inner),
                          u32(p + "full_attention_interval", d.interval)};
    if (std::string(arch) == "qwen35moe") {
        if (d.nextn != kNoKey) kv.push_back(u32(p + "nextn_predict_layers", d.nextn));
    } else {
        kv.push_back(u32(p + "hyper_connection.count", d.hc));
        kv.push_back(u32(p + "hyper_connection.low_rank", d.hc_lr));
        kv.push_back(u32(p + "attention.indexer.head_count", d.idx_heads));
        kv.push_back(u32(p + "attention.indexer.key_length", d.idx_key));
    }
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

/// Writes `path`; `cut` bytes are dropped from the end (a truncated download).
inline Written write(const std::filesystem::path& path, const std::vector<Kv>& kv, const std::vector<Tensor>& ts,
                     uint64_t cut = 0, const Layout& layout = {}) {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) {
        put64(s.size());
        put(s.data(), s.size());
    };
    put32(0x46554747u);
    put32(3);
    put64(ts.size());
    put64(kv.size());
    for (const auto& k : kv) {
        puts(k.key);
        put32(k.type);
        if (!k.raw.empty()) put(k.raw.data(), k.raw.size());
        else if (k.type == 8) puts(k.s);
        else if (k.type == 2) {
            const uint16_t v = (uint16_t) k.u;
            put(&v, 2);
        } else if (k.type == 4 || k.type == 5) {
            const uint32_t v = (uint32_t) k.u;
            put(&v, 4);
        } else if (k.type == 6) put(&k.f, 4);
        else if (k.type == 9 && k.elem == 4) {
            put32(4);
            put64(k.arr.size());
            for (uint64_t x : k.arr) put32((uint32_t) x);
        } else if (k.type == 9 && k.elem == 8) {
            put32(8);
            put64(k.sarr.size());
            for (const auto& x : k.sarr) puts(x);
        } else throw std::runtime_error("fixture: unsupported metadata type");
    }
    Written w;
    std::vector<uint64_t> bytes;
    const uint64_t align = layout.alignment;
    uint64_t at = 0, end = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const Tensor& t = ts[i];
        lamina::TensorInfo info;
        info.shape = t.shape.empty() ? std::vector<uint64_t>{1} : t.shape;   // no dimensions: a scalar, one value
        info.type = t.type;
        const uint64_t n = layout.sizes.empty() ? lamina::tensor_payload_bytes(info) : layout.sizes[i];
        const bool none = std::find(info.shape.begin(), info.shape.end(), 0) != info.shape.end();   // no values
        if (n == 0 && !none) throw std::runtime_error("fixture: " + t.name + " has no whole-block byte count");
        const uint64_t off = layout.offsets.empty() ? at : layout.offsets[i];
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32(t.type);
        put64(off);
        w.offsets.push_back(off);
        bytes.push_back(n);
        at = (at + n + align - 1) / align * align;
        end = std::max(end, off + n);
    }
    w.data_start = (b.size() + align - 1) / align * align;
    b.resize((size_t) (w.data_start + end), 0);
    for (size_t i = 0; i < ts.size(); ++i)
        for (uint64_t j = 0; j < bytes[i]; ++j) b[(size_t) (w.data_start + w.offsets[i] + j)] = pattern(ts[i].seed, j);
    if (cut > b.size()) cut = b.size();
    b.resize(b.size() - (size_t) cut);
    w.size = b.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) b.data(), (std::streamsize) b.size());
    if (!f) throw std::runtime_error("fixture: cannot write " + path.string());
    return w;
}

}   // namespace fixture
