// tests/core/native_head_test.cpp - NativeHead (native_head.hpp) over a synthetic Flash-Next GGUF: output.weight's
// blocks on the device as the file holds them, its rows and their bytes; keep_rows keeping the first rows' bytes and
// refusing a count it cannot keep; a second load, a head of another shape, a width not of whole 256-value rows, a
// file cut short and a head of no rows refused, by load() and by problem() (lamina check's).  A GPU, well under a
// second; no device: skipped (77).
#include "gguf_fixture.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/native_head.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using lamina::GgmlType;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr uint64_t kVocab = 16, kKept = 10;
constexpr uint8_t kSeed = 9;

/// The head's bytes on the device, `n` of them
std::vector<uint8_t> device_bytes(const void* d, uint64_t n) {
    std::vector<uint8_t> h((size_t) n);
    if (cudaMemcpy(h.data(), d, (size_t) n, cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
    return h;
}

}   // namespace

int main() {
    std::printf("native_head_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) / "lamina-native-head-test";
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const uint64_t n_in = fixture::kFlashNext.embd;
    const uint64_t row = n_in / 32 * lamina::kQ8_0Bytes;   // a Q8_0 row's bytes
    const auto meta = fixture::metadata("qwen4exp", fixture::kFlashNext, kVocab);
    const std::vector<fixture::Tensor> head = {{"output.weight", {n_in, kVocab}, GgmlType::Q8_0, kSeed}};
    const fs::path path = dir / "model.gguf", cut = dir / "cut.gguf", none = dir / "none.gguf";
    fixture::write(path, meta, head);
    fixture::write(cut, meta, head, row);
    fixture::write(none, meta, {{"output.weight", {n_in, 0}, GgmlType::Q8_0, kSeed}});
    std::vector<uint8_t> file((size_t) (row * kVocab));
    for (size_t i = 0; i < file.size(); ++i) file[i] = fixture::pattern(kSeed, i);
    {
        lamina::core::NativeHead h;
        std::string err;
        const bool loaded = h.load({path.string()}, (int64_t) n_in, kVocab, err);
        check(loaded && h.loaded() && h.type() == GgmlType::Q8_0 && h.rows() == (int64_t) kVocab &&
                  h.row_bytes() == row && h.weight_bytes() == row * kVocab,
              "loaded: its type, rows and bytes" + (err.empty() ? "" : " (" + err + ")"));
        check(loaded && device_bytes(h.weights(), row * kVocab) == file, "its blocks as the file holds them");
        err.clear();
        check(!h.load({path.string()}, (int64_t) n_in, kVocab, err) && !err.empty(), "a second load: " + err);
        err.clear();
        check(!h.keep_rows((int64_t) kVocab, err) && !h.keep_rows(0, err), "keep_rows of every row, or none: refused");
        err.clear();
        const bool kept = h.keep_rows((int64_t) kKept, err);
        const std::vector<uint8_t> first(file.begin(), file.begin() + (long) (row * kKept));
        check(kept && h.rows() == (int64_t) kKept && h.weight_bytes() == row * kKept &&
                  device_bytes(h.weights(), row * kKept) == first,
              "keep_rows: the first rows' bytes" + (err.empty() ? "" : " (" + err + ")"));
    }
    struct Refusal {
        const char* name;
        fs::path file;
        uint64_t in, out;
    };
    const Refusal refused[] = {{"a head of another shape", path, n_in, kVocab + 1},
                               {"a width not of whole 256-value rows", path, n_in + 32, kVocab},
                               {"a file cut short", cut, n_in, kVocab},
                               {"a head of no rows", none, n_in, 0}};
    for (const Refusal& r : refused) {
        lamina::core::NativeHead h;
        std::string err;
        const bool loaded = h.load({r.file.string()}, (int64_t) r.in, (int64_t) r.out, err);
        check(!loaded && !h.loaded() && !err.empty(), std::string(r.name) + ": " + err);
    }
    for (const fs::path& f : {cut, none}) {   // lamina check's (the file's reader may refuse it first)
        std::string e;
        try {
            e = lamina::core::NativeHead::problem(lamina::GgufModel::open(f.string()), (int64_t) n_in);
        } catch (const std::exception& x) {
            e = std::string("the reader: ") + x.what();
        }
        check(!e.empty(), "problem(), " + f.filename().string() + ": " + e);
    }
    check(lamina::core::NativeHead::problem(lamina::GgufModel::open(path.string()), (int64_t) n_in).empty(),
          "problem(), the whole file: none");
    // a head left in F16 (llama-quantize's --leave-output-tensor): its type named
    const fs::path f16 = dir / "f16.gguf";
    fixture::write(f16, meta, {{"output.weight", {n_in, kVocab}, GgmlType::F16, kSeed}});
    const std::string f16_why =
        lamina::core::NativeHead::problem(lamina::GgufModel::open(f16.string()), (int64_t) n_in);
    check(f16_why.find("F16") != std::string::npos, "problem(), an F16 head: " + f16_why);
    fs::remove_all(dir, ec);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
