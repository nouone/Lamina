// tests/core/kv_elastic_clear_test.cpp - the elastic K/V's growth (--kv-grow, layer.hpp) when a new chunk cannot be
// cleared (qsa_kv_elastic_fail_clear standing in for a failed cudaMemset), its chunks taken from a pool that hands back
// chunks holding other bytes (an expert's, another pool's cells: 0x5A here), as the expert cache's do: one QSA state of
// Flash-Next's shapes grown from 4,096 cells to 65,536 (a GPU with virtual memory management; skipped without one).
// The second new chunk's clear fails: the growth fails, and every cell the pools then say they hold is zero; a later
// growth is through, every cell zero again (a new sequence's).
#include "lamina/core/geometry.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace lamina::core;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// Chunks holding 0x5A, for the growths to take as they take the expert cache's slots
std::vector<VmmChunk> g_stale;
void make_stale(int64_t n) {
    const uint64_t G = vmm_granularity();
    VmmRange r;
    if (n <= 0 || !r.reserve((uint64_t) n * G) || !r.map_range(0, n, [] { return (VmmChunk) 0; })) return;
    cudaMemset(r.base(), 0x5A, (size_t) ((uint64_t) n * G));
    cudaDeviceSynchronize();
    for (int64_t i = 0; i < n; ++i) g_stale.push_back(r.unmap(i));
}
VmmChunk take_stale() {
    if (g_stale.empty()) return 0;
    const VmmChunk h = g_stale.back();
    g_stale.pop_back();
    return h;
}

/// Whether `bytes` of device memory at `d` are all zero
bool zero(const void* d, uint64_t bytes) {
    std::vector<uint8_t> h((size_t) bytes, 1);
    return bytes == 0 || (cudaMemcpy(h.data(), d, h.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          std::all_of(h.begin(), h.end(), [](uint8_t b) { return b == 0; }));
}

/// Whether every cell the elastic pools say they hold is as a new sequence's: the K/V arrays and the indexer's pooled
/// keys zero
bool cells_hold(const QsaState& st, const ModelGeometry& g, int64_t max_cells, int64_t& cells) {
    const lamina::kernels::QsaShapes sh = lamina::kernels::qsa_real_shapes();
    cells = std::min(qsa_kv_elastic_cells(), max_cells);
    const int64_t pages = (cells + sh.page_size - 1) / sh.page_size;
    bool ok = true;
    for (const KvArray& a : qsa_kv_arrays(st, g))
        ok = ok && zero(a.data, (uint64_t) pages * (uint64_t) g.n_head_kv * (uint64_t) sh.page_size * a.row_bytes);
    ok = ok && zero(st.idx_pooled, (uint64_t) (cells / sh.idx_block) * (uint64_t) g.idx_key_dim * sizeof(float));
    return ok;
}

}   // namespace

int main() {
    std::printf("kv_elastic_clear_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || cudaSetDevice(0) != cudaSuccess) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    if (!vmm_available()) {
        std::printf("no virtual memory management on this GPU: skipped\n");
        return 77;
    }
    const ModelGeometry g;
    constexpr int64_t kInit = 4096, kMax = 65536;
    qsa_set_kv_elastic(true, kInit);
    void* base = nullptr;
    QsaState st;
    if (cudaMalloc(&base, (size_t) qsa_state_bytes(g, kMax)) != cudaSuccess || qsa_state_init(g, kMax, base, st) == 0) {
        check(false, "the state");
    } else {
        const int64_t need = qsa_kv_elastic_need(kMax);
        make_stale(need);
        qsa_kv_elastic_fail_clear(2);
        const bool grew = qsa_kv_elastic_grow(kMax, take_stale);
        qsa_kv_elastic_fail_clear(0);
        int64_t cells = 0;
        check(!grew, "a K/V clear fails: the growth fails (" + std::to_string(need) + " new chunks)");
        bool held = cells_hold(st, g, kMax, cells);
        check(held, "every cell the pools hold then is a new sequence's (" + std::to_string(cells) + " cells)");
        make_stale(qsa_kv_elastic_need(kMax) - (int64_t) g_stale.size());
        const bool later = qsa_kv_elastic_grow(kMax, take_stale);
        check(later && qsa_kv_elastic_cells() >= kMax, "a later growth is through");
        held = cells_hold(st, g, kMax, cells);
        check(held, "every cell a new sequence's (" + std::to_string(cells) + " cells)");
    }
    qsa_kv_elastic_release();
    cudaFree(base);
    for (const VmmChunk h : g_stale) vmm_chunk_free(h);
    g_stale.clear();
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
