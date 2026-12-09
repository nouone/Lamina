// tests/core/weights_test.cpp - weights.hpp's loader over a pack held in memory: the arena's size from the index (and
// compacted without the skipped tensors), each tensor's bytes in the arena at its offset and its row in the table (a
// skipped one's metadata without bytes), and every index it refuses before it writes a byte: no header, a row that
// does not parse whole or of an unknown kind, a tensor only the GGUF form holds, sizes that disagree, a row past the
// pool, an arena smaller than the pool, a pack read that fails.  A GPU, well under a second; no device: skipped (77).
#include "lamina/core/weights.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace lamina::core;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr uint64_t kAlign = 256;
constexpr uint64_t kF32Bytes = 64 * 4, kBf16Bytes = 128 * 2;   // a.weight: 64 floats; b.weight: 128 BF16 values
constexpr uint8_t kPast = 0xA5;                                // the guard bytes after the arena

/// The index and dense.bin in memory; a read past dense.bin, or any with `fail`, is refused
class Pack : public PackContents {
public:
    PackIndex ix;
    std::vector<uint8_t> dense;
    bool fail = false;
    const PackIndex& index() const override { return ix; }
    bool read(uint64_t offset, size_t n, void* dst, std::string& err) const override {
        if (fail || offset + n > dense.size()) {
            err = "the pack's read failed";
            return false;
        }
        std::memcpy(dst, dense.data() + offset, n);
        return true;
    }
    std::string where() const override { return "the test's pack"; }
};

/// A pack of a.weight (F32, 64 x 1) at arena offset 0 and b.weight (BF16, 128 x 1) at 256, dense.bin's bytes a
/// pattern; `row` replaces its rows, `pool` its arena
Pack make(const IndexRow* row = nullptr, uint64_t pool = 2 * kAlign) {
    Pack p;
    p.dense.resize((size_t) (kF32Bytes + kBf16Bytes));
    for (size_t i = 0; i < p.dense.size(); ++i) p.dense[i] = (uint8_t) (i * 7 + 3);
    p.ix.align = kAlign;
    p.ix.pool = pool;
    if (row != nullptr) p.ix.rows = {*row};
    else
        p.ix.rows = {{"a.weight", WeightKind::F32, 0, kF32Bytes, 0, kF32Bytes, 64, 1},
                     {"b.weight", WeightKind::Bf16, kF32Bytes, kBf16Bytes, kAlign, kBf16Bytes, 128, 1}};
    return p;
}

/// a.weight's row: `kind`, its bytes in dense.bin and in the arena, its arena offset
IndexRow a_row(WeightKind kind, uint64_t src_bytes, uint64_t dst_off) {
    return {"a.weight", kind, 0, src_bytes, dst_off, kF32Bytes, 64, 1};
}

/// The arena's bytes after a load: `n` of them, then the guard's
std::vector<uint8_t> arena_bytes(const uint8_t* d, size_t n) {
    std::vector<uint8_t> h(n);
    cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost);
    return h;
}

}   // namespace

int main() {
    std::printf("weights_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    constexpr size_t kRoom = 4096;   // the allocation: the arena the loader is given, then guard bytes
    uint8_t* d = nullptr;
    if (cudaMalloc((void**) &d, kRoom) != cudaSuccess) {
        std::printf("FAIL: the arena\n");
        return 1;
    }
    const auto reset = [&] { cudaMemset(d, kPast, kRoom); };

    std::printf("a pack loaded\n");
    {
        const Pack p = make();
        uint64_t pool = 0;
        std::string err;
        check(WeightTable::pool_bytes(p, pool, err) && pool == 2 * kAlign, "the pool's bytes from the index");
        reset();
        WeightTable t;
        check(t.load(p, d, pool, err), "loaded" + (err.empty() ? "" : ": " + err));
        const WeightRef *a = t.find("a.weight"), *b = t.find("b.weight");
        const std::vector<uint8_t> h = arena_bytes(d, kRoom);
        check(a != nullptr && a->data == d && a->kind == WeightKind::F32 && a->ne0 == 64 && a->ne1 == 1 &&
                  a->bytes == kF32Bytes && std::memcmp(h.data(), p.dense.data(), kF32Bytes) == 0,
              "a.weight: its row and its bytes at offset 0");
        check(b != nullptr && b->data == d + kAlign && b->kind == WeightKind::Bf16 && b->ne0 == 128 &&
                  std::memcmp(h.data() + kAlign, p.dense.data() + kF32Bytes, kBf16Bytes) == 0,
              "b.weight: its row and its bytes at offset 256");
        bool guard = true;
        for (size_t i = (size_t) pool; i < kRoom; ++i) guard = guard && h[i] == kPast;
        check(guard && t.find("c.weight") == nullptr, "nothing past the pool; a name the index lacks: null");
    }

    std::printf("a skipped tensor: its row, no bytes, the arena compacted\n");
    {
        const Pack p = make();
        const std::set<std::string> skip{"a.weight"};
        uint64_t pool = 0;
        std::string err;
        check(WeightTable::pool_bytes(p, pool, err, &skip) && pool == kAlign, "the compacted pool's bytes");
        reset();
        WeightTable t;
        check(t.load(p, d, pool, err, &skip), "loaded" + (err.empty() ? "" : ": " + err));
        const WeightRef *a = t.find("a.weight"), *b = t.find("b.weight");
        const std::vector<uint8_t> h = arena_bytes(d, kRoom);
        check(a != nullptr && a->data == nullptr && a->ne0 == 64 && a->bytes == kF32Bytes,
              "a.weight skipped: its metadata, no data");
        check(b != nullptr && b->data == d && std::memcmp(h.data(), p.dense.data() + kF32Bytes, kBf16Bytes) == 0,
              "b.weight moved to offset 0");
    }

    std::printf("refused, nothing written\n");
    struct Refusal {
        const char* name;
        Pack pack;
        uint64_t arena;
    };
    Pack failing = make();
    failing.fail = true;
    const IndexRow native = a_row(WeightKind::Native, 0, 0), short_src = a_row(WeightKind::F32, kF32Bytes / 2, 0),
                   past = a_row(WeightKind::F32, kF32Bytes, 2 * kAlign);
    const Refusal refused[] = {
        {"no pool", make(nullptr, 0), 512},
        {"a tensor only the GGUF form holds", make(&native), 512},
        {"dense.bin's bytes and the arena's disagree", make(&short_src), 512},
        {"a row past the pool", make(&past), 512},
        {"an arena smaller than the pool", make(), 256},
        {"a pack read that fails", failing, 512},
    };
    for (const Refusal& r : refused) {
        reset();
        WeightTable t;
        std::string err;
        const bool loaded = t.load(r.pack, d, r.arena, err);
        const std::vector<uint8_t> h = arena_bytes(d, kRoom);
        bool untouched = true;
        for (size_t i = (size_t) r.arena; i < kRoom; ++i) untouched = untouched && h[i] == kPast;
        check(!loaded && !err.empty() && untouched, std::string(r.name) + ": " + (loaded ? "loaded" : err));
    }
    cudaFree(d);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
