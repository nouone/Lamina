// tests/core/gguf_reader_test.cpp - the GGUF reader (lamina/artifact/gguf_reader.hpp) on synthetic files: no model,
// no GPU.
//
//   * the type table: every id ggml knows named and sized as ggml_type_name, ggml_blck_size and ggml_type_size say
//     (with LAMINA_GGUF_TEST_GGML: the build's ggml), the forks' ids too; the ids ggml removed named and unsized
//   * a layer's tensor names (block_name.hpp): built, and taken apart as blk., digits and a dot alone
//   * the errors name the file: a bad magic, a truncated header, an empty file, a missing one, a split model's bad
//     shard; a header read without a file (gguf_header_length) names none
//   * the header's refusals as llama.cpp's gguf: a key twice
//   * a tensor of no dimensions (a 0-d array gguf-py wrote) read as ggml reads it: one value
//   * the offsets: in any order and with gaps, each a multiple of the alignment, no two payloads sharing a byte
//   * type 43: F8_E4M3, or MXFP8 where unsloth's Inkling fork wrote that as 43, told apart by the bytes as the fork
//     tells them apart
//   * what a header's values take: an array of more than 8,192 keeps none (read from the file), the header's arrays
//     keep 2^18 values at most however many and however nested, and 65,536 keys at most; an array not kept is walked
//     past (the key after it read, a header cut inside it and values nested too deep refused as in one kept)
//   * the metadata's numbers: signed values as signed, a float not read as an integer's 0 (MetaNumbers, the end ids,
//     the split keys, the guard's refusal of a float eos_token_id)
//   * a split model's shards: a lone later shard named by its number, a split named with .GGUF, a later shard of
//     another architecture refused
//   * a qwen4exp file's merged weights listed by their halves (split_merged), a later shard's by the first's rows
#include "gguf_fixture.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/ggml_type.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#ifdef LAMINA_GGUF_TEST_GGML
#include "ggml.h"
#endif

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path =
            fs::temp_directory_path() /
            ("lamina-gguf-reader-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;

std::vector<uint8_t> bytes_of(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
void write_bytes(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write((const char*) b.data(), (std::streamsize) b.size());
}
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
/// What opening `p` throws, "" where it opens
std::string open_error(const fs::path& p) {
    try {
        const lamina::GgufFile f(p.string());
        return {};
    } catch (const std::exception& e) {
        return e.what();
    }
}
/// A file of one key and one F32 tensor
fs::path small_file(const fs::path& dir, const std::string& name, std::vector<Kv> kv = {},
                    std::vector<Tensor> ts = {{"t.weight", {32}, 0, 1}}) {
    kv.insert(kv.begin(), fixture::str("general.architecture", "test"));
    const fs::path p = dir / name;
    fixture::write(p, kv, ts);
    return p;
}

#ifdef LAMINA_GGUF_TEST_GGML
std::string upper(std::string s) {
    for (char& c : s) c = (char) std::toupper((unsigned char) c);
    return s;
}
#endif

void type_table() {
    std::printf("the type table\n");
    using T = lamina::GgmlType;
    // every id GgmlType holds but ggml's removed ones: a name and a block size
    const int ids[] = {T::F32,     T::F16,   T::Q4_0,   T::Q4_1,    T::Q5_0,  T::Q5_1,   T::Q8_0,    T::Q8_1,
                       T::Q2_K,    T::Q3_K,  T::Q4_K,   T::Q5_K,    T::Q6_K,  T::Q8_K,   T::IQ2_XXS, T::IQ2_XS,
                       T::IQ3_XXS, T::IQ1_S, T::IQ4_NL, T::IQ3_S,   T::IQ2_S, T::IQ4_XS, T::I8,      T::I16,
                       T::I32,     T::I64,   T::F64,    T::IQ1_M,   T::BF16,  T::TQ1_0,  T::TQ2_0,   T::MXFP4,
                       T::NVFP4,   T::Q1_0,  T::Q2_0,   T::F8_E4M3, T::MXFP8, T::PTQ1_0, T::TQ2_T,   T::TQK6,
                       T::TQK7,    T::TQP5,  T::TQP6,   T::TQP7};
    std::string unnamed, unsized;
    for (const int id : ids) {
        int el = 0, by = 0;
        if (std::string(lamina::ggml_type_name((uint32_t) id)) == "?") unnamed += " " + std::to_string(id);
        if (!lamina::block_geometry((uint32_t) id, el, by)) unsized += " " + std::to_string(id);
    }
    check(unnamed.empty(), "every GgmlType id has a name" + (unnamed.empty() ? "" : ", not:" + unnamed));
    check(unsized.empty(), "every GgmlType id has a block size" + (unsized.empty() ? "" : ", not:" + unsized));
    // ggml's removed ids: named as llama.cpp's tools name them, of no block size
    const std::pair<int, const char*> removed[] = {{T::Q4_2, "Q4_2"},
                                                   {T::Q4_3, "Q4_3"},
                                                   {T::Q4_0_4_4, "Q4_0_4_4"},
                                                   {T::Q4_0_4_8, "Q4_0_4_8"},
                                                   {T::Q4_0_8_8, "Q4_0_8_8"},
                                                   {T::IQ4_NL_4_4, "IQ4_NL_4_4"},
                                                   {T::IQ4_NL_4_8, "IQ4_NL_4_8"},
                                                   {T::IQ4_NL_8_8, "IQ4_NL_8_8"}};
    std::string off;
    for (const auto& [id, name] : removed) {
        int el = 0, by = 0;
        if (std::string(lamina::ggml_type_name((uint32_t) id)) != name || lamina::block_geometry((uint32_t) id, el, by))
            off += " " + std::to_string(id);
    }
    check(off.empty(), "ggml's removed ids named, unsized" + (off.empty() ? "" : ", not:" + off));
#ifdef LAMINA_GGUF_TEST_GGML
    // ggml's own table: each id it sizes, named and sized alike
    std::string differ;
    int compared = 0;
    for (int id = 0; id < GGML_TYPE_COUNT; ++id) {
        const int64_t blck = ggml_blck_size((ggml_type) id);
        const size_t size = ggml_type_size((ggml_type) id);
        if (blck <= 0 || size == 0) continue;   // an id ggml no longer has
        ++compared;
        int el = 0, by = 0;
        const bool sized = lamina::block_geometry((uint32_t) id, el, by);
        if (!sized || el != blck || (size_t) by != size ||
            upper(lamina::ggml_type_name((uint32_t) id)) != upper(ggml_type_name((ggml_type) id)))
            differ += " " + std::string(ggml_type_name((ggml_type) id));
    }
    check(compared > 30 && differ.empty(), "ggml's " + std::to_string(compared) +
                                               " types named and sized as ggml does" +
                                               (differ.empty() ? "" : ", not:" + differ));
#endif
}

void block_names() {
    std::printf("a layer's tensor names\n");
    std::string_view rest;
    check(lamina::block_name(12, "attn_q.weight") == "blk.12.attn_q.weight" &&
              lamina::block_layer("blk.12.attn_q.weight", &rest) == 12 && rest == "attn_q.weight",
          "blk.12.attn_q.weight built and taken apart");
    bool refused = true;
    for (const char* name : {"blk.5x.attn_q.weight", "blk.-1.attn_q.weight", "blk..attn_q.weight", "blk.5",
                             "blk.99999999999999999999.attn_q.weight", "output.weight", "xblk.5.attn_q.weight"})
        refused = refused && lamina::block_layer(name) == -1;
    check(refused, "no layer in blk.5x., blk.-1., blk.., blk.5 alone, a number past int64, output.weight, xblk.5.");
}

void errors_name_the_file(const fs::path& dir) {
    std::printf("the errors name the file\n");
    const fs::path good = small_file(dir, "good.gguf");
    check(open_error(good).empty(), "a good file opens");
    const std::vector<uint8_t> b = bytes_of(good);
    auto broken = [&](const char* name, std::vector<uint8_t> bytes) {
        write_bytes(dir / name, bytes);
        return std::make_pair((dir / name).string(), open_error(dir / name));
    };
    std::vector<uint8_t> magic = b;
    magic[0] = 'X';
    const auto [p1, e1] = broken("magic.gguf", magic);
    check(has(e1, p1) && has(e1, "bad magic"), "a bad magic names the file: " + e1);
    const auto [p2, e2] = broken("cut.gguf", std::vector<uint8_t>(b.begin(), b.begin() + 30));
    check(has(e2, p2) && has(e2, "end of file"), "a header cut short names the file: " + e2);
    const auto [p3, e3] = broken("empty.gguf", {});
    check(has(e3, p3) && has(e3, "empty"), "an empty file is said so, by its name: " + e3);
    const std::string e4 = open_error(dir / "none.gguf");
    check(has(e4, (dir / "none.gguf").string()) && has(e4, "cannot open"), "a missing file names it: " + e4);
    // the header alone, as the remote check reads it: no file to name, and no " in " left hanging
    const fs::path twice = small_file(dir, "twice.gguf", {}, {{"a.weight", {32}, 0, 1}, {"a.weight", {32}, 0, 2}});
    const std::vector<uint8_t> t = bytes_of(twice);
    std::string e5;
    try {
        lamina::gguf_header_length(t.data(), t.size());
    } catch (const std::exception& e) {
        e5 = e.what();
    }
    check(has(e5, "duplicate tensor name 'a.weight'") && !has(e5, " in"), "a header without a file names none: " + e5);
    // a split model's bad shard, by its name
    const fs::path s1 = small_file(dir, "split-00001-of-00002.gguf", fixture::split_keys(0, 2, 2));
    const fs::path s2 = dir / "split-00002-of-00002.gguf";
    fixture::write(s2, fixture::split_keys(1, 2, 2), {{"u.weight", {32}, 0, 3}});
    std::vector<uint8_t> b2 = bytes_of(s2);
    b2[1] = 'X';
    write_bytes(s2, b2);
    std::string e6;
    try {
        const lamina::GgufModel m({s1.string(), s2.string()});
    } catch (const std::exception& e) {
        e6 = e.what();
    }
    check(has(e6, s2.string()), "a split model's bad shard is named: " + e6);
}

void header_refusals(const fs::path& dir) {
    std::printf("the header's refusals\n");
    const fs::path twice = small_file(dir, "key-twice.gguf", {fixture::str("general.architecture", "other")});
    const std::string e = open_error(twice);
    check(has(e, "duplicate key 'general.architecture'") && has(e, twice.string()),
          "a key twice is refused, by its name: " + e);
}

void scalar_tensor(const fs::path& dir) {
    std::printf("a tensor of no dimensions\n");
    const fs::path p = small_file(dir, "scalar.gguf", {}, {{"s.weight", {}, 0, 5}, {"t.weight", {32}, 0, 1}});
    try {
        const lamina::GgufModel m({p.string()});
        size_t s = 0;
        const lamina::TensorInfo* t = m.find("s.weight", &s);
        const uint8_t* d = t ? m.shard(s).tensor_data(*t) : nullptr;
        check(t && t->shape == std::vector<uint64_t>{1} && t->elements() == 1 &&
                  lamina::tensor_payload_bytes(*t) == 4 && m.in_bounds(*t, s) && d[0] == fixture::pattern(5, 0) &&
                  d[3] == fixture::pattern(5, 3),
              "a scalar reads as one value of shape [1], its 4 bytes inside the file");
    } catch (const std::exception& e) {
        check(false, std::string("a scalar reads as one value: ") + e.what());
    }
}

void offsets(const fs::path& dir) {
    std::printf("the tensors' offsets\n");
    const std::vector<Tensor> two = {{"a.weight", {64}, 0, 1}, {"b.weight", {32}, 0, 2}};   // 256 and 128 bytes
    auto at = [&](const char* name, std::vector<uint64_t> offs, uint64_t alignment = 32) {
        const fs::path p = dir / name;
        std::vector<Kv> kv = {fixture::str("general.architecture", "test")};
        if (alignment != 32) kv.push_back(fixture::u32("general.alignment", alignment));
        fixture::Layout lay;
        lay.offsets = std::move(offs);
        lay.alignment = alignment;
        fixture::write(p, kv, two, 0, lay);
        return open_error(p);
    };
    check(at("packed.gguf", {0, 256}).empty(), "packed in order: read");
    check(at("apart.gguf", {512, 0}).empty(), "in another order, with a gap: read");
    check(at("wide.gguf", {0, 256}, 256).empty(), "at a 256-byte alignment: read");
    const std::string e1 = at("unaligned.gguf", {0, 272});
    check(has(e1, "b.weight's offset 272 is not a multiple of the alignment, 32"),
          "an offset off the alignment: " + e1);
    const std::string e2 = at("unaligned-wide.gguf", {0, 288}, 64);
    check(has(e2, "b.weight's offset 288 is not a multiple of the alignment, 64"),
          "an offset off general.alignment: " + e2);
    const std::string e3 = at("overlap.gguf", {0, 224});
    check(has(e3, "a.weight (256 bytes at 0) runs into b.weight (at 224)"), "two payloads sharing bytes: " + e3);
    const std::string e4 = at("same.gguf", {64, 64});
    check(has(e4, "runs into"), "two payloads at one offset: " + e4);
}

void type43(const fs::path& dir) {
    std::printf("type 43: F8_E4M3, or MXFP8 as unsloth's Inkling fork wrote it\n");
    using T = lamina::GgmlType;
    const Tensor rows = {"m.weight", {64, 2}, T::F8_E4M3, 1};   // 128 values: F8_E4M3 128 bytes, MXFP8 132
    const Tensor small = {"s.weight", {32}, T::F8_E4M3, 2};     // 32 values: 32 bytes or 33
    const Tensor after = {"n.weight", {32}, T::F32, 3};
    // the type each type-43 tensor reads as, or the refusal
    auto read = [&](const char* name, std::vector<Tensor> ts, std::vector<uint64_t> sizes, uint64_t alignment,
                    std::vector<Kv> kv = {}) -> std::string {
        kv.insert(kv.begin(), fixture::str("general.architecture", "test"));
        if (alignment != 32) kv.push_back(fixture::u32("general.alignment", alignment));
        fixture::Layout lay;
        lay.sizes = std::move(sizes);
        lay.alignment = alignment;
        fixture::write(dir / name, kv, ts, 0, lay);
        try {
            const lamina::GgufModel m({(dir / name).string()});
            std::string types;
            for (const lamina::TensorInfo& t : m.shard(0).tensors())
                if (t.type != T::F32)
                    types += (types.empty() ? "" : " ") + std::string(t.type_name()) + " " +
                             std::to_string(lamina::tensor_payload_bytes(t)) + (m.in_bounds(t, 0) ? "" : " out");
            return types;
        } catch (const std::exception& e) {
            return e.what();
        }
    };
    check(read("mx.gguf", {rows, after}, {132, 128}, 32) == "MXFP8 132", "MXFP8's bytes before the next tensor: MXFP8");
    check(read("f8.gguf", {rows, after}, {128, 128}, 32) == "F8_E4M3 128", "F8_E4M3's bytes: F8_E4M3");
    check(read("mx-last.gguf", {after, rows}, {128, 132}, 32) == "MXFP8 132", "MXFP8's bytes at the file's end: MXFP8");
    check(read("f8-last.gguf", {after, rows}, {128, 128}, 32) == "F8_E4M3 128", "F8_E4M3's at the file's end: F8_E4M3");
    // 32 values at a 64-byte alignment pad to 64 bytes either way: the rest of the file decides, or nothing does
    const std::string both = read("both.gguf", {small, after}, {32, 128}, 64);
    check(has(both, "s.weight has type 43, and its bytes fit both"), "bytes that fit both, nothing else: refused");
    check(read("both-ftype.gguf", {small, after}, {32, 128}, 64, {fixture::u32("general.file_type", 42)}) ==
              "F8_E4M3 32",
          "bytes that fit both in a MOSTLY_F8_E4M3 file: F8_E4M3");
    check(read("both-old.gguf", {small, rows, after}, {33, 132, 128}, 64) == "MXFP8 33 MXFP8 132",
          "bytes that fit both beside a tensor MXFP8 alone fits: MXFP8");
}

/// An array value's encoding: its element type, its count, `n` elements of `size` bytes each holding `byte`
std::vector<uint8_t> array_bytes(uint32_t elem, uint64_t n, size_t size, uint8_t byte = 7) {
    std::vector<uint8_t> b(12 + (size_t) n * size, byte);
    std::memcpy(b.data(), &elem, 4);
    std::memcpy(b.data() + 4, &n, 8);
    return b;
}
/// The values a metadata value keeps, itself counted
uint64_t kept(const lamina::MetaValue& v) {
    uint64_t n = 1;
    for (const lamina::MetaValue& e : v.items) n += kept(e);
    return n;
}

void metadata_room(const fs::path& dir) {
    std::printf("what a header's values take\n");
    const uint64_t room = uint64_t{1} << 18;   // the values the header's arrays keep, at most
    const uint32_t U8 = 0, U32 = 4, ARRAY = 9;
    try {
        const fs::path p = small_file(dir, "arrays.gguf",
                                      {fixture::raw("long", ARRAY, array_bytes(U8, 8193, 1)),
                                       fixture::raw("short", ARRAY, array_bytes(U32, 8192, 4))});
        const lamina::GgufFile f(p.string());
        std::vector<uint64_t> values;
        check(f.get("long")->count == 8193 && f.get("long")->items.empty() && f.numbers("long", &values) &&
                  values.size() == 8193 && values.back() == 7,
              "an array of 8,193 keeps none of its values, and numbers() reads them all from the file");
        check(f.get("short")->items.size() == 8192, "an array of 8,192 keeps them");
    } catch (const std::exception& e) {
        check(false, std::string("arrays: ") + e.what());
    }
    // an array of strings not kept (a vocabulary) is walked past: the key after it reads, its strings are found in the
    // file, and a header cut inside it is refused
    {
        std::vector<std::string> words;
        for (int i = 0; i < 9000; ++i) words.push_back("w" + std::to_string(i));
        const fs::path p =
            small_file(dir, "words.gguf", {fixture::strs("tokenizer.ggml.tokens", words), fixture::u32("after", 42)});
        try {
            const lamina::GgufFile f(p.string());
            check(f.get("tokenizer.ggml.tokens")->items.empty() && f.get("after") != nullptr &&
                      f.get("after")->u == 42 && f.token_id("w8999") == 8999,
                  "an array of 9,000 strings keeps none: the key after it reads, its last string is found in the file");
        } catch (const std::exception& e) {
            check(false, std::string("strings: ") + e.what());
        }
        const std::vector<uint8_t> b = bytes_of(p);
        write_bytes(dir / "words-cut.gguf", std::vector<uint8_t>(b.begin(), b.begin() + (std::ptrdiff_t) b.size() / 2));
        const std::string e = open_error(dir / "words-cut.gguf");
        check(has(e, "end of file"), "a header cut inside an array of strings not kept is refused: " + e);
    }
    // values nested three arrays deep are refused in an array kept and in one not
    for (const uint64_t n : {uint64_t{1}, uint64_t{8193}}) {
        std::vector<uint8_t> deep = array_bytes(ARRAY, n, 0);   // n arrays, the first holding an array of one U8
        const uint64_t one = 1;
        for (const uint32_t elem : {ARRAY, U8}) {
            deep.insert(deep.end(), (const uint8_t*) &elem, (const uint8_t*) &elem + 4);
            deep.insert(deep.end(), (const uint8_t*) &one, (const uint8_t*) &one + 8);
        }
        deep.push_back(7);
        const std::string e = open_error(small_file(dir, "deep.gguf", {fixture::raw("deep", ARRAY, deep)}));
        check(has(e, "nesting too deep"),
              "values nested three arrays deep in an array of " + std::to_string(n) + " are refused: " + e);
    }
    // 1,000 arrays of 8,192 one-byte values (8 MB of header): ~100 bytes a value kept
    try {
        std::vector<Kv> kv;
        for (int i = 0; i < 1000; ++i)
            kv.push_back(fixture::raw("a" + std::to_string(i), ARRAY, array_bytes(U8, 8192, 1)));
        const fs::path p = small_file(dir, "many.gguf", kv);
        const lamina::GgufFile f(p.string());
        uint64_t n = 0;
        for (const auto& [key, v] : f.metadata()) n += kept(v) - 1;
        std::vector<uint64_t> last;
        check(n <= room && f.numbers("a999", &last) && last.size() == 8192,
              "1,000 arrays of 8,192 keep " + std::to_string(n) + " values (" +
                  std::to_string(n * sizeof(lamina::MetaValue) >> 20) + " MiB), and the last is read whole");
    } catch (const std::exception& e) {
        check(false, std::string("1,000 arrays: ") + e.what());
    }
    // an array of 40 arrays of 8,192
    try {
        std::vector<uint8_t> nest = array_bytes(ARRAY, 40, 0);
        for (int i = 0; i < 40; ++i) {
            const std::vector<uint8_t> inner = array_bytes(U8, 8192, 1);
            nest.insert(nest.end(), inner.begin(), inner.end());
        }
        const fs::path p = small_file(dir, "nested.gguf", {fixture::raw("nest", ARRAY, nest)});
        const lamina::GgufFile f(p.string());
        const uint64_t n = kept(*f.get("nest")) - 1;
        check(n <= room, "an array of 40 arrays of 8,192 keeps " + std::to_string(n) + " values");
    } catch (const std::exception& e) {
        check(false, std::string("nested arrays: ") + e.what());
    }
    std::vector<Kv> keys;
    for (int i = 0; i < 65537; ++i) keys.push_back(fixture::u32("k" + std::to_string(i), (uint64_t) i));
    const std::string e = open_error(small_file(dir, "keys.gguf", keys));
    check(has(e, "65538 keys, more than 65536"), "a header of 65,538 keys is refused: " + e);
}

void numbers(const fs::path& dir) {
    std::printf("the metadata's numbers\n");
    try {
        const fs::path p =
            small_file(dir, "numbers.gguf",
                       {fixture::raw("test.minus_one", 1, {0xFF}), fixture::i32("test.minus_five", (uint64_t) -5),
                        fixture::f32("test.width", 2.0f), fixture::f32("tokenizer.ggml.eos_token_id", 2.0f)});
        const lamina::GgufFile f(p.string());
        check(f.get("test.minus_one")->num() == -1.0 && f.get("test.minus_five")->num() == -5.0,
              "an I8 of -1 and an I32 of -5 are -1 and -5");
        lamina::MetaNumbers m{f, "test.", {}};
        double five = 0;
        int64_t width = 7;
        m.real("minus_five", five);
        check(five == -5.0 && m.err.empty(), "MetaNumbers::real takes the I32 of -5 as -5");
        m.i64("width", width);
        check(width == 7 && m.err == "test.width is not an integer",
              "MetaNumbers::i64 refuses an F32 and leaves its target: " + m.err);
        const std::vector<int64_t> ends = f.end_ids();
        check(f.eos_id() == -1 && std::find(ends.begin(), ends.end(), 0) == ends.end(),
              "an F32 eos_token_id is no token 0 (eos_id, end_ids)");
        const std::string e = lamina::check_architecture(f);
        check(e == "tokenizer.ggml.eos_token_id is not an integer", "and the guard refuses the file: " + e);
    } catch (const std::exception& e) {
        check(false, std::string("numbers: ") + e.what());
    }
    // a split key of another type
    const fs::path s1 = small_file(dir, "fsplit-00001-of-00002.gguf", fixture::split_keys(0, 2, 2));
    const fs::path s2 = dir / "fsplit-00002-of-00002.gguf";
    fixture::write(
        s2, {fixture::f32("split.no", 1.0f), fixture::u16("split.count", 2), fixture::i32("split.tensors.count", 2)},
        {{"u.weight", {32}, 0, 3}});
    std::string e2;
    try {
        const lamina::GgufModel m({s1.string(), s2.string()});
    } catch (const std::exception& ex) {
        e2 = ex.what();
    }
    check(has(e2, "split.no is not an integer"), "a split.no of F32 is refused as one: " + e2);
}

void split_names(const fs::path& dir) {
    std::printf("a split model's shards\n");
    // a later shard under a name without its split suffix, opened as a whole model: its own number in the refusal
    const fs::path lone = dir / "lone.gguf";
    fixture::write(lone, fixture::split_keys(1, 3, 3), {{"u.weight", {32}, 0, 3}});
    std::string e;
    try {
        const lamina::GgufModel m({lone.string()});
    } catch (const std::exception& ex) {
        e = ex.what();
    }
    check(has(e, "is shard 2 of 3, but it was opened as a whole model"), "a lone later shard says its number: " + e);
    // the extension in capitals: still the split's shards, in their order
    const fs::path u1 = small_file(dir, "upper-00001-of-00002.GGUF", fixture::split_keys(0, 2, 2));
    const fs::path u2 = dir / "upper-00002-of-00002.GGUF";
    fixture::write(u2, fixture::split_keys(1, 2, 2), {{"u.weight", {32}, 0, 3}});
    const std::vector<std::string> paths = lamina::gguf_split_paths(u2.string());
    check(paths.size() == 2 && paths[0] == u1.string() && paths[1] == u2.string(),
          ".GGUF names are a split's shards (" + std::to_string(paths.size()) + " found)");
    // without its per-layer embedding table's shard (--ple-gguf names the table's file, llama.cpp's --ple): taken with
    // table_apart where the missing shard held that table alone, else refused
    auto opens = [](const std::vector<std::string>& p) {
        try {
            const lamina::GgufModel m(p);
            return std::string();
        } catch (const std::exception& ex) {
            return std::string(ex.what());
        }
    };
    const fs::path t1 = small_file(dir, "apart-00001-of-00003.gguf", fixture::split_keys(0, 3, 3));
    fixture::write(dir / "apart-00002-of-00003.gguf", fixture::split_keys(1, 3, 3), {{"u.weight", {32}, 0, 3}});
    std::string e3;
    try {
        (void) lamina::gguf_split_paths(t1.string());
    } catch (const std::exception& ex) {
        e3 = ex.what();
    }
    check(has(e3, "missing model shard"), "a missing shard is still refused by default: " + e3);
    const std::vector<std::string> apart = lamina::gguf_split_paths(t1.string(), true);
    check(apart.size() == 2 && opens(apart).empty(),
          "the table's shard left out, the two others taken: " + std::to_string(apart.size()) + " " + opens(apart));
    // the missing shard held another tensor: the table in a shard present
    const fs::path o1 = small_file(dir, "other-00001-of-00003.gguf", fixture::split_keys(0, 3, 3));
    fixture::write(dir / "other-00003-of-00003.gguf", fixture::split_keys(2, 3, 3),
                   {{"per_layer_token_embd.weight", {32}, 0, 3}});
    const std::string e4 = opens(lamina::gguf_split_paths(o1.string(), true));
    check(has(e4, "hold more than its per-layer embedding table"), "another missing shard is refused: " + e4);
    // the missing shard held more than one tensor
    const fs::path m1 = small_file(dir, "more-00001-of-00002.gguf", fixture::split_keys(0, 2, 3));
    const std::string e5 = opens(lamina::gguf_split_paths(m1.string(), true));
    check(has(e5, "hold more than its per-layer embedding table"), "a missing shard of two tensors is refused: " + e5);
    // a later shard naming an architecture (a re-split repeats it on every shard): the first's, or refused
    const fs::path a1 = small_file(dir, "arch-00001-of-00002.gguf", fixture::split_keys(0, 2, 2));
    std::vector<Kv> same = fixture::split_keys(1, 2, 2), other = same;
    same.insert(same.begin(), fixture::str("general.architecture", "test"));
    other.insert(other.begin(), fixture::str("general.architecture", "llama"));
    fixture::write(dir / "arch-00002-of-00002.gguf", same, {{"u.weight", {32}, 0, 3}});
    const std::string e6 = opens(lamina::gguf_split_paths(a1.string()));
    fixture::write(dir / "arch-00002-of-00002.gguf", other, {{"u.weight", {32}, 0, 3}});
    const std::string e7 = opens(lamina::gguf_split_paths(a1.string()));
    check(e6.empty() && has(e7, "is a shard of a llama model"),
          "a later shard of the first's architecture taken, of another refused: " + e6 + e7);
}

void merged_weights(const fs::path& dir) {
    std::printf("a qwen4exp file's merged weights, listed by their halves\n");
    using T = lamina::GgmlType;
    const std::vector<Kv> meta = {fixture::str("general.architecture", "qwen4exp"),
                                  fixture::u32("qwen4exp.hyper_connection.count", 4),
                                  fixture::u32("qwen4exp.ssm.inner_size", 64)};
    const std::vector<Tensor> ts = {{"blk.0.hc_attn_down_inject.weight", {32, 6}, T::Q8_0, 1},   // 2 + 4 rows
                                    {"blk.0.attn_qkv_gate.weight", {32, 100}, T::F32, 2},        // 36 + 64
                                    {"blk.0.ssm_beta_alpha.weight", {32, 4}, T::F32, 3},         // 2 + 2
                                    {"blk.3.attn_q.weight", {32, 8}, T::F32, 4}};
    const fs::path one = dir / "merged.gguf";
    fixture::write(one, meta, ts);
    try {
        const lamina::GgufFile f(one.string());
        const lamina::TensorInfo* m = f.find("blk.0.hc_attn_down_inject.weight");
        const lamina::TensorInfo *down = f.find("blk.0.hc_attn_down.weight"),
                                 *inj = f.find("blk.0.hc_attn_inject.weight"), *qkv = f.find("blk.0.attn_qkv.weight"),
                                 *gate = f.find("blk.0.attn_gate.weight"), *beta = f.find("blk.0.ssm_beta.weight"),
                                 *alpha = f.find("blk.0.ssm_alpha.weight");
        check(m == nullptr && f.tensors().size() == 7 && f.stored_tensors() == 4,
              "the three merged weights are listed by their six halves, the directory's count kept");
        check(down && inj && down->shape == std::vector<uint64_t>{32, 2} &&
                  inj->shape == std::vector<uint64_t>{32, 4} && inj->offset == down->offset + 2 * 34 &&
                  down->type == T::Q8_0,
              "hc_attn_down_inject: the down projection's rows, then hc_attn_inject's 4 (hyper_connection.count)");
        check(qkv && gate && qkv->shape[1] == 36 && gate->shape[1] == 64 && gate->offset == qkv->offset + 36 * 32 * 4,
              "attn_qkv_gate: attn_qkv's rows, then attn_gate's 64 (ssm.inner_size)");
        check(beta && alpha && beta->shape[1] == 2 && alpha->shape[1] == 2 &&
                  alpha->offset == beta->offset + 2 * 32 * 4,
              "ssm_beta_alpha: beta's half, then alpha's");
        const uint8_t* d = inj ? f.tensor_data(*inj) : nullptr;
        check(d && d[0] == fixture::pattern(1, 68) && d[135] == fixture::pattern(1, 203),
              "a half's bytes are the merged weight's rows, in place");
    } catch (const std::exception& e) {
        check(false, std::string("merged weights: ") + e.what());
    }
    // another architecture's tensors of those names stay as they are
    const fs::path other = dir / "merged-other.gguf";
    std::vector<Kv> meta2 = meta;
    meta2[0] = fixture::str("general.architecture", "test");
    fixture::write(other, meta2, ts);
    try {
        const lamina::GgufFile f(other.string());
        check(f.tensors().size() == 4 && f.find("blk.0.attn_qkv_gate.weight") != nullptr,
              "another architecture's file: as stored");
    } catch (const std::exception& e) {
        check(false, std::string("merged weights, another architecture: ") + e.what());
    }
    // a later shard holds no metadata: the model splits it with the first shard's rows, its count still the split's
    const fs::path s1 = dir / "msplit-00001-of-00002.gguf", s2 = dir / "msplit-00002-of-00002.gguf";
    std::vector<Kv> k1 = meta;
    for (const Kv& k : fixture::split_keys(0, 2, 2)) k1.push_back(k);
    fixture::write(s1, k1, {{"blk.3.attn_q.weight", {32, 8}, T::F32, 4}});
    fixture::write(s2, fixture::split_keys(1, 2, 2), {{"blk.0.hc_ffn_down_inject.weight", {32, 6}, T::Q8_0, 5}});
    try {
        const lamina::GgufFile lone(s2.string());
        const lamina::GgufModel m(lamina::gguf_split_paths(s1.string()));
        const lamina::TensorInfo* inj = m.find("blk.0.hc_ffn_inject.weight");
        check(lone.find("blk.0.hc_ffn_down_inject.weight") != nullptr &&
                  m.find("blk.0.hc_ffn_down.weight") != nullptr && inj && inj->shape[1] == 4,
              "a later shard: as stored alone, by its halves in the model");
    } catch (const std::exception& e) {
        check(false, std::string("merged weights in a later shard: ") + e.what());
    }
}
}   // namespace

int main() {
    TempDir dir;
    type_table();
    block_names();
    errors_name_the_file(dir.path);
    header_refusals(dir.path);
    scalar_tensor(dir.path);
    offsets(dir.path);
    type43(dir.path);
    metadata_room(dir.path);
    numbers(dir.path);
    split_names(dir.path);
    merged_weights(dir.path);
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
