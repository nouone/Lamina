// tests/core/gguf_loader_test.cpp - gguf_loader.hpp over a synthetic GGUF: a tensor found by name (a missing one ends
// the run: Fatal), its bytes from the mapping and from the read-ahead alike (a second one dropping the first's), its
// values as floats (F32 as stored, BF16 and F16 widened, Q8_0 scaled; another type refused), an expert's stride in
// whole blocks of both its types; with a GPU its bytes on the device with kWeightPad zero bytes after them, and
// upload_parallel's copies, the weights one after another in the arena's range (WeightArena, where the device has
// virtual memory management); upload_parallel's and upload_filled's copies through pinned staging and through pageable
// staging (LAMINA_UPLOAD_PAGEABLE: as where the driver pins no more), a fill's refusal and a fill that throws,
// upload_files' pieces of a file and its refusal past the file's end; the default stream's zeros written first
// (cudaMemset, dzero) landing before an upload's bytes or a non-blocking stream's copy.  CPU only without a GPU (that
// part skipped); under a second.
#include "gguf_fixture.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/platform/slice_read.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <new>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using lamina::GgmlType;
using lamina::kWeightPad;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr uint64_t kValues = 64;   // each float tensor's values: two Q8_0 blocks
constexpr uint64_t kQ4K = 256;     // a Q4_K tensor's: one block

/// IEEE half to float, written out here (the loader's f16_bits is what is checked)
float half_ref(uint16_t h) {
    const int sign = h >> 15, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    float v;
    if (exp == 0) v = std::ldexp((float) man, -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp((float) (man | 0x400), exp - 25);
    return sign ? -v : v;
}
float bf16_ref(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
/// Equal as floats, NaN to NaN (a pattern's bytes make some)
bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

/// The fixture's payload of `seed`, `n` bytes
std::vector<uint8_t> payload(uint8_t seed, uint64_t n) {
    std::vector<uint8_t> b((size_t) n);
    for (uint64_t i = 0; i < n; ++i) b[(size_t) i] = fixture::pattern(seed, i);
    return b;
}

/// Byte j of piece i in the uploads' checks
uint8_t piece_byte(size_t i, uint64_t j) { return (uint8_t) ((i * 31 + j * 7) & 0xff); }

/// On the current device: upload_parallel's copy of more than two of its pieces (the last one short), upload_filled's
/// pieces (several on each of its threads) read back the same, and a fill's refusal stopping it with its reason
void check_uploads(const std::string& how) {
    using lamina::core::upload_filled;
    using lamina::core::upload_parallel;
    std::string err;
    const uint64_t big = (17ull << 20) + 3;
    std::vector<uint8_t> src((size_t) big), back((size_t) big, 0);
    for (uint64_t j = 0; j < big; ++j) src[(size_t) j] = piece_byte(7, j);
    void* d = nullptr;
    bool ok = cudaMalloc(&d, (size_t) big) == cudaSuccess && upload_parallel({{d, src.data(), big}}, "a copy", err) &&
              cudaMemcpy(back.data(), d, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess && back == src;
    check(ok, how + ": upload_parallel's bytes" + (err.empty() ? "" : " (" + err + ")"));
    constexpr size_t kPieces = 37;
    constexpr uint64_t kBytes = 70001;
    std::vector<uint8_t> want((size_t) (kPieces * kBytes)), got(want.size(), 0);
    for (size_t i = 0; i < kPieces; ++i)
        for (uint64_t j = 0; j < kBytes; ++j) want[(size_t) (i * kBytes + j)] = piece_byte(i, j);
    const auto fill = [](size_t i, uint8_t* stage, std::string&) {
        for (uint64_t j = 0; j < kBytes; ++j) stage[j] = piece_byte(i, j);
        return true;
    };
    ok = d != nullptr && upload_filled(d, kPieces, kBytes, fill, "the pieces", err) &&
         cudaMemcpy(got.data(), d, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess && got == want;
    check(ok, how + ": upload_filled's pieces" + (err.empty() ? "" : " (" + err + ")"));
    err.clear();
    const auto refuse = [](size_t i, uint8_t*, std::string& why) {
        if (i != 5) return true;
        why = "piece 5 refused";
        return false;
    };
    check(d != nullptr && !upload_filled(d, kPieces, kBytes, refuse, "the pieces", err) && err == "piece 5 refused",
          how + ": a fill's refusal stops upload_filled with its reason");
    // a fill that throws (a conversion's bad_alloc) on one piece of many small ones: refused with what it threw, the
    // other threads stopped soon after, nothing thrown out of the upload
    constexpr size_t kMany = 4096;
    constexpr uint64_t kSmall = 4096;
    std::atomic<size_t> filled{0};
    const auto throws = [&](size_t i, uint8_t*, std::string&) {
        if (i == 5) throw std::bad_alloc();
        ++filled;
        return true;
    };
    err.clear();
    bool threw = false, uploaded = true;
    try {
        uploaded = d != nullptr && upload_filled(d, kMany, kSmall, throws, "the pieces", err);
    } catch (const std::exception&) {
        threw = true;
    }
    check(!threw && !uploaded && err.find("the pieces") != std::string::npos && filled < kMany / 2,
          how + ": a fill that throws stops upload_filled (" + std::to_string(filled) + " of " + std::to_string(kMany) +
              " filled" + (threw ? ", thrown out" : ", " + err) + ")");
    cudaFree(d);
}

/// upload_files on the current device: a file's bytes from an offset in pieces (17 MiB and 3 bytes) back as written,
/// and a job past the file's end refused with the reader's reason
void check_file_uploads(const fs::path& dir, const std::string& how) {
    using lamina::core::FileUpload;
    using lamina::core::upload_files;
    constexpr uint64_t kAt = 5, kBig = (17ull << 20) + 3;
    std::vector<uint8_t> bytes((size_t) (kAt + kBig)), back((size_t) kBig, 0);
    for (uint64_t j = 0; j < bytes.size(); ++j) bytes[(size_t) j] = piece_byte(9, j);
    const fs::path path = dir / "pieces.bin";
    if (std::FILE* f = std::fopen(path.string().c_str(), "wb")) {
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
    }
    std::string err;
    lamina::platform::FileAt file;
    void* d = nullptr;
    bool ok = file.open(path.string(), false, err) && cudaMalloc(&d, (size_t) kBig) == cudaSuccess &&
              upload_files({{d, &file, kAt, kBig}}, "the file's pieces", err) &&
              cudaMemcpy(back.data(), d, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
              std::memcmp(back.data(), bytes.data() + kAt, (size_t) kBig) == 0;
    check(ok, how + ": upload_files' bytes" + (err.empty() ? "" : " (" + err + ")"));
    err.clear();
    const bool refused = d != nullptr && !upload_files({{d, &file, kAt + 1, kBig}}, "the file's pieces", err);
    check(refused && !err.empty(), how + ": upload_files refuses a job past the file's end (" + err + ")");
    file.close();
    cudaFree(d);
}

/// On the current device: a buffer zeroed on the legacy stream (cudaMemset, dzero: a few times over, the last of the
/// zeroes its own), then a few MiB at its end written at once on other streams (upload_parallel's, a non-blocking
/// one's): what is read back is what was written, not the zeros, in each of a few rounds
void check_order() {
    using lamina::core::upload_parallel;
    constexpr uint64_t kBig = 256ull << 20, kEnd = 4ull << 20;
    constexpr int kZeroings = 4, kRounds = 4;
    std::vector<uint8_t> src((size_t) kEnd), back((size_t) kEnd);
    for (uint64_t j = 0; j < kEnd; ++j) src[(size_t) j] = (uint8_t) (piece_byte(3, j) | 1);   // (never zero)
    std::string err;
    void* d = nullptr;
    bool ok = cudaMalloc(&d, (size_t) kBig) == cudaSuccess;
    int same = 0;
    for (int r = 0; ok && r < kRounds; ++r) {
        for (int z = 0; ok && z < kZeroings; ++z) ok = cudaMemset(d, 0, (size_t) kBig) == cudaSuccess;
        uint8_t* end = (uint8_t*) d + kBig - kEnd;
        ok = ok && upload_parallel({{end, src.data(), kEnd}}, "the end", err) &&
             cudaMemcpy(back.data(), end, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
        same += ok && back == src ? 1 : 0;
    }
    check(ok && same == kRounds, "upload_parallel after zeros on the legacy stream: its bytes in " +
                                     std::to_string(same) + " of " + std::to_string(kRounds) + " rounds" +
                                     (err.empty() ? "" : " (" + err + ")"));
    cudaFree(d);
    cudaStream_t s = nullptr;
    ok = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
    same = 0;
    for (int r = 0; ok && r < kRounds; ++r) {
        uint8_t* z = nullptr;
        for (int k = 0; k < kZeroings; ++k) {   // (the earlier ones given back: only the last one's zeros are read)
            if (z != nullptr) lamina::core::dfree(z);
            z = lamina::core::dzero<uint8_t>((size_t) kBig);
        }
        uint8_t* end = z + kBig - kEnd;
        ok = cudaMemcpyAsync(end, src.data(), (size_t) kEnd, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess &&
             cudaMemcpy(back.data(), end, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
        same += ok && back == src ? 1 : 0;
        lamina::core::dfree(z);
    }
    check(ok && same == kRounds, "a non-blocking stream's copy into dzero's buffer: its bytes in " +
                                     std::to_string(same) + " of " + std::to_string(kRounds) + " rounds");
    if (s != nullptr) cudaStreamDestroy(s);
}

/// What `floats` should give for a payload of `type`
std::vector<float> expected(uint32_t type, const std::vector<uint8_t>& p) {
    std::vector<float> v((size_t) kValues);
    for (uint64_t i = 0; i < kValues; ++i) {
        const uint16_t h = (uint16_t) (p[(size_t) (2 * i)] | (p[(size_t) (2 * i + 1)] << 8));
        if (type == GgmlType::F32) std::memcpy(&v[(size_t) i], p.data() + 4 * i, 4);
        else if (type == GgmlType::F16) v[(size_t) i] = half_ref(h);
        else if (type == GgmlType::BF16) v[(size_t) i] = bf16_ref(h);
    }
    if (type == GgmlType::Q8_0)
        for (uint64_t b = 0; b < kValues / 32; ++b) {
            const uint8_t* blk = p.data() + b * lamina::kQ8_0Bytes;
            const float d = half_ref((uint16_t) (blk[0] | (blk[1] << 8)));
            for (int i = 0; i < 32; ++i) v[(size_t) (b * 32 + i)] = d * (float) (int8_t) blk[2 + i];
        }
    return v;
}

struct Named {
    const char* name;
    uint32_t type;
    uint8_t seed;
    uint64_t values;
};
constexpr Named kTensors[] = {{"f32.weight", GgmlType::F32, 1, kValues},
                              {"f16.weight", GgmlType::F16, 2, kValues},
                              {"bf16.weight", GgmlType::BF16, 3, kValues},
                              {"q8.weight", GgmlType::Q8_0, 4, kValues},
                              {"q4k.weight", GgmlType::Q4_K, 5, kQ4K}};

uint64_t bytes_of(const Named& t) {
    lamina::TensorInfo info;
    info.shape = {t.values};
    info.type = t.type;
    return lamina::tensor_payload_bytes(info);
}

}   // namespace

int main() {
    using namespace lamina::core;
    std::printf("gguf_loader_test\n");
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) / "lamina-gguf-loader-test";
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const fs::path path = dir / "model.gguf";
    std::vector<fixture::Tensor> ts;
    for (const Named& t : kTensors) ts.push_back({t.name, {t.values}, t.type, t.seed});
    fixture::write(path, {fixture::str("general.architecture", "test")}, ts);
    {
        const lamina::GgufModel model({path.string()});
        WeightArena weights;
        GgufLoader ld(model, weights);

        // by name
        const lamina::TensorInfo* t = ld.find("q8.weight");
        check(t != nullptr && t->type == GgmlType::Q8_0 && t->elements() == kValues, "a tensor found by name");
        check(ld.has("f16.weight") && !ld.has("none.weight"), "has: one there, one not");
        bool fatal = false;
        try {
            (void) ld.find("none.weight");
        } catch (const Fatal& f) {
            fatal = f.code == 1;
        }
        check(fatal, "a missing tensor ends the run (Fatal 1)");

        // bytes and floats, from the mapping, then from the read-ahead, then the mapping's again
        const auto bytes_and_floats = [&](const char* from) {
            for (const Named& n : kTensors) {
                const std::vector<uint8_t> p = payload(n.seed, bytes_of(n));
                const uint8_t* h = ld.host(n.name);
                check(h != nullptr && std::memcmp(h, p.data(), p.size()) == 0,
                      std::string(n.name) + ": its bytes, " + from);
            }
            for (const Named& n : kTensors) {
                if (n.type == GgmlType::Q4_K) continue;
                const std::vector<float> got = ld.floats(n.name), want = expected(n.type, payload(n.seed, bytes_of(n)));
                bool ok = got.size() == want.size();
                for (size_t i = 0; ok && i < got.size(); ++i) ok = same(got[i], want[i]);
                check(ok, std::string(n.name) + ": its values as floats, " + from);
            }
        };
        bytes_and_floats("from the mapping");
        std::string err;
        const bool ahead = ld.read_ahead([](const std::string& name) { return name != "f32.weight"; }, 2, false, err);
        check(ahead, "read ahead" + (err.empty() ? std::string() : ": " + err));
        const uint8_t* mapped = model.shard(0).tensor_data(*model.find("f16.weight"));
        check(ld.host("f16.weight") != mapped &&
                  ld.host("f32.weight") == model.shard(0).tensor_data(*model.find("f32.weight")),
              "a read-ahead tensor's bytes are its copy's, another's the mapping's");
        bytes_and_floats("from the read-ahead");
        // read ahead again, f16 left out: its bytes the mapping's, not the first read-ahead's (freed by the second)
        const bool again = ld.read_ahead([](const std::string& name) { return name == "q8.weight"; }, 2, false, err);
        check(again && ld.host("f16.weight") == mapped &&
                  ld.host("q8.weight") != model.shard(0).tensor_data(*model.find("q8.weight")),
              "read ahead again: the tensors it leaves out the mapping's, its own its copy's");
        ld.drop_ahead();
        check(ld.host("f16.weight") == mapped, "dropped: the mapping's again");

        // floats of another type refused
        std::vector<float> h;
        check(!tensor_floats(*model.find("q4k.weight"), ld.host("q4k.weight"), h), "Q4_K: no floats");

        // an expert's stride: whole blocks of both types (Q4_K 144 bytes, Q8_0 34) and the alignment
        check(expert_stride(GgmlType::Q4_K, GgmlType::Q8_0, 1000, 256) == 39168 &&
                  expert_stride(GgmlType::Q4_K, GgmlType::Q4_K, 1440, 16) == 1440 &&
                  expert_stride(GgmlType::Q4_K, GgmlType::Q4_K, 1441, 16) == 1584,
              "an expert's stride in whole blocks of both its types");

        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            (void) cudaGetLastError();
            std::printf("  (no CUDA device: the device part skipped)\n");
        } else {
            Owned owned;   // (the helpers' allocations, freed at its end)
            g_owned = &owned;
            const lamina::TensorInfo* ti = nullptr;
            const uint8_t* d = ld.device_bytes("q8.weight", &ti);
            const uint64_t n = lamina::tensor_payload_bytes(*ti);
            std::vector<uint8_t> back((size_t) (n + kWeightPad), 0xff);
            const bool copied = cudaMemcpy(back.data(), d, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
            const std::vector<uint8_t> p = payload(4, n);
            bool tail = true;
            for (size_t i = (size_t) n; i < back.size(); ++i) tail = tail && back[i] == 0;
            check(copied && std::memcmp(back.data(), p.data(), (size_t) n) == 0 && tail,
                  "device_bytes: the bytes, then kWeightPad zero bytes");
            std::vector<Upload> jobs;
            uint8_t* room = ld.device_room("bf16.weight", jobs);
            check(jobs.size() == 1 && upload_parallel(jobs, "the weight's upload", err),
                  "upload_parallel" + (err.empty() ? "" : ": " + err));
            const uint64_t nb = bytes_of(kTensors[2]);
            std::vector<uint8_t> b2((size_t) (nb + kWeightPad), 0xff);
            const bool c2 = cudaMemcpy(b2.data(), room, b2.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
            const std::vector<uint8_t> p2 = payload(3, nb);
            bool tail2 = true;
            for (size_t i = (size_t) nb; i < b2.size(); ++i) tail2 = tail2 && b2[i] == 0;
            check(c2 && std::memcmp(b2.data(), p2.data(), (size_t) nb) == 0 && tail2,
                  "device_room and upload_parallel: the bytes, then kWeightPad zero bytes");
            // the arena: each weight 256 bytes aligned, past the one before it and its tail
            const uint64_t past = (n + kWeightPad + 255) / 256 * 256;
            if (vmm_available())
                check(room == d + past, "the arena: the second weight 256-aligned past the first one's tail");
            else std::printf("  (no virtual memory management: a cudaMalloc a weight)\n");
            const std::vector<float> fh = ld.floats("f32.weight");
            const float* fd = ld.f32("f32.weight");
            std::vector<float> fb(fh.size(), -1.0f);
            check(((uintptr_t) fd & 255) == 0 &&
                      cudaMemcpy(fb.data(), fd, fb.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      std::memcmp(fb.data(), fh.data(), fh.size() * 4) == 0,
                  "f32: the values in the arena, 256 bytes aligned");
            check_order();
            check_uploads("pinned staging");
            check_file_uploads(dir, "pinned staging");
            lamina::platform::set_env("LAMINA_UPLOAD_PAGEABLE", "1");
            check_uploads("pageable staging (as where the driver pins no more)");
            check_file_uploads(dir, "pageable staging");
            lamina::platform::set_env("LAMINA_UPLOAD_PAGEABLE", "");
            g_owned = nullptr;
        }
    }
    fs::remove_all(dir, ec);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
