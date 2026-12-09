// tests/core/arena_read_test.cpp - the expert arena's reads of the model's own file (ArenaExpertSource::read_file_blob)
// against its blobs, a synthetic GGUF of one layer of three Q8_0 experts (256 x 64), opened as the engine opens a model
// (CPU only: without a GPU the arena's layers stay in pageable memory):
//
//   1. every expert in the arena: each blob holds its expert's slices of the three tensors, and the file gives the same
//      bytes for each (LAMINA_LOAD_VERIFY's check after --arena-place moves a blob);
//   2. one expert only in VRAM: the arena leaves it out (no blob, the others in their places), and the file still
//      gives its bytes (the GPU that keeps it reads them so);
//   3. the arena read past the file cache (--no-file-cache): the file's reads too, unbuffered at offsets no sector
//      starts at (an expert's slice of a tensor), give each expert's bytes.
#include "gguf_fixture.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace C = lamina::kernels::cpu;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr int64_t kEmbd = 256, kFf = 64, kExperts = 3;
constexpr uint8_t kSeed[3] = {11, 22, 33};   // the gate's, the up's and the down's payloads

/// Expert `e`'s blob as the arena lays it out: its slice of the gate tensor, of the up tensor, of the down tensor
std::vector<uint8_t> want(const C::NativeFmt& f, int64_t e) {
    const uint64_t per[3] = {f.up_off, f.up_off, f.bytes - f.down_off};
    std::vector<uint8_t> b;
    for (int r = 0; r < 3; ++r)
        for (uint64_t i = 0; i < per[r]; ++i) b.push_back(fixture::pattern(kSeed[r], (uint64_t) e * per[r] + i));
    return b;
}

}   // namespace

int main() {
    // unbuffered, and each step said before it runs: a crash on a CI runner shows the step it reached (a pipe's
    // buffered output is lost with the process)
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("arena_read_test\n");
    std::string err;
    C::NativeFmt f;
    std::printf("  .. the experts' layout (native_fmt: ggml-cpu's init and its Q5_K probe)\n");
    if (!C::native_fmt(lamina::GgmlType::Q8_0, lamina::GgmlType::Q8_0, kEmbd, kFf, f, err)) {
        std::printf("FAIL the layout: %s\n", err.c_str());
        return 1;
    }
    C::ExpertLayout lay;
    lay.n_layers = 1;
    lay.n_expert = kExperts;
    lay.fmt = {f};
    lay.offset = {0};
    lay.bytes = {f.bytes};
    lay.max_blob = f.bytes;
    lay.total = f.bytes * (uint64_t) kExperts;

    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "lamina-arena-read-test";
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path path = dir / "experts.gguf";
    const auto u8 = path.u8string();
    const std::string file(u8.begin(), u8.end());
    std::printf("  .. the model file\n");
    {
        const uint64_t E = (uint64_t) kExperts, N = (uint64_t) kEmbd, F = (uint64_t) kFf;
        std::vector<fixture::Tensor> ts(3);
        const char* names[3] = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"};
        for (int r = 0; r < 3; ++r) {
            ts[(size_t) r].name = names[r];
            ts[(size_t) r].shape = r < 2 ? std::vector<uint64_t>{N, F, E} : std::vector<uint64_t>{F, N, E};
            ts[(size_t) r].type = lamina::GgmlType::Q8_0;
            ts[(size_t) r].seed = kSeed[r];
        }
        fixture::write(path, {}, ts);
    }

    std::vector<uint8_t> got((size_t) f.bytes);
    {   // 1. every expert in the arena
        lamina::core::ArenaExpertSource src;
        src.set_layout(lay);
        src.set_gguf({file});
        std::printf("  .. the arena opened (the CUDA runtime's host allocation, else pageable memory; the reads)\n");
        const bool open = src.open(1, kExperts, 2, err);
        check(open, "the arena opens (" + (open ? src.note() : err) + ")");
        for (int64_t e = 0; open && e < kExperts; ++e) {
            const std::vector<uint8_t> w = want(f, e);
            const uint8_t* b = src.blob(0, e);
            check(b != nullptr && std::memcmp(b, w.data(), w.size()) == 0,
                  "expert " + std::to_string(e) + "'s blob holds its slices");
            std::fill(got.begin(), got.end(), 0);
            const bool read = src.read_file_blob(0, e, got.data(), err);
            check(read && got == w, "expert " + std::to_string(e) + " read from the model's file" +
                                        (read ? std::string() : " (" + err + ")"));
        }
    }
    {   // 2. expert 1 only in VRAM
        lamina::core::ArenaExpertSource src;
        src.set_layout(lay);
        src.set_gguf({file});
        src.set_vram_only({0, 1, 0});
        std::printf("  .. the first arena closed; the second opened\n");
        const bool open = src.open(1, kExperts, 2, err);
        check(open, "the arena opens with expert 1 only in VRAM" + (open ? std::string() : " (" + err + ")"));
        if (open) {
            check(src.blob(0, 1) == nullptr && !src.in_ram(0, 1), "it holds no blob of expert 1");
            for (const int64_t e : {0, 2}) {
                const std::vector<uint8_t> w = want(f, e);
                const uint8_t* b = src.blob(0, e);
                check(b != nullptr && std::memcmp(b, w.data(), w.size()) == 0,
                      "expert " + std::to_string(e) + "'s blob holds its slices");
            }
            std::fill(got.begin(), got.end(), 0);
            const bool read = src.read_file_blob(0, 1, got.data(), err);
            check(read && got == want(f, 1),
                  "expert 1 read from the model's file" + (read ? std::string() : " (" + err + ")"));
        }
    }
    {   // 3. past the file cache
        lamina::core::ArenaExpertSource src;
        src.set_layout(lay);
        src.set_gguf({file});
        src.set_uncached(true);
        std::printf("  .. the second arena closed; the third opened past the file cache\n");
        const bool open = src.open(1, kExperts, 2, err);
        check(open, "the arena opens past the file cache" + (open ? std::string() : " (" + err + ")"));
        for (int64_t e = 0; open && e < kExperts; ++e) {
            std::fill(got.begin(), got.end(), 0);
            const bool read = src.read_file_blob(0, e, got.data(), err);
            check(read && got == want(f, e), "expert " + std::to_string(e) + " read past the file cache" +
                                                 (read ? std::string() : " (" + err + ")"));
        }
    }
    std::filesystem::remove_all(dir, ec);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
