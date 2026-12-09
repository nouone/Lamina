// tests/core/layout_test.cpp - layout.hpp: a Flash-Next layer's tensors bound by their blk.<layer>. names (a GDN
// layer's and a QSA layer's, each member its own tensor, another layer's not taken, the first missing one named, a
// member's name for messages, the control vector optional); and the QSA kernels' shapes (qsa.hpp's qsa_shapes) every
// field from each compiled shape's geometry.  CPU only, a few milliseconds.
#include "lamina/artifact/block_name.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/kernels/qsa.hpp"

#include <cstdio>
#include <set>
#include <string>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

}   // namespace

int main() {
    using namespace lamina::core;
    std::printf("layout_test\n");

    // a Flash-Next layer bound: every member its own tensor (each table row's ne0 tells it apart), the names a layer
    // kind lists the ones bound
    const ModelGeometry& g0 = kCompiledShapes[0];
    for (const int64_t l : {int64_t{0}, g0.qsa_interval - 1}) {
        const bool qsa = is_qsa_layer(g0, l);
        WeightTable flash;
        std::set<std::string> names;
        int64_t row = 0;
        const FlashLayer listed;
        for_each_flash_tensor(listed, qsa, [&](const char* suffix, const WeightRef* const&) {
            WeightRef r;
            r.ne0 = ++row;
            flash.put(lamina::block_name(l, suffix), r);
            names.insert(suffix);
        });
        const std::string kind = qsa ? "a QSA layer" : "a GDN layer";
        // (the hyper-connection reads' 8, the FFN's 5, the mixer's 10 or 9)
        check((int64_t) names.size() == row && row == (qsa ? 23 : 22),
              kind + ": " + std::to_string(row) + " tensors, each named once");
        FlashLayer L;
        std::string err;
        check(bind_flash_layer(flash, g0, l, L, err) && err.empty() && L.layer == l && L.qsa == qsa, kind + ": bound");
        std::set<int64_t> seen;
        bool distinct = true;
        for_each_flash_tensor(L, qsa, [&](const char* suffix, const WeightRef* const& slot) {
            distinct = distinct && slot != nullptr && seen.insert(slot->ne0).second &&
                       slot == flash.find(lamina::block_name(l, suffix));
        });
        check(distinct, kind + ": each member its own tensor");
        FlashLayer other;   // (a layer of the same kind: the same names under another number)
        check(!bind_flash_layer(flash, g0, l + g0.qsa_interval, other, err), kind + ": another layer's not taken");
        err.clear();
        check(L.cvec == nullptr && (qsa ? L.qkv == nullptr : L.q == nullptr), kind + ": the other kind's members null");
        check(L.name(L.hc[1].inject) == "blk." + std::to_string(l) + ".hc_ffn_inject.weight" &&
                  L.name(L.router) == "blk." + std::to_string(l) + ".ffn_gate_inp.weight",
              kind + ": a member's name");
        WeightRef cv;
        flash.put(lamina::block_name(l, "cvec"), cv);
        check(bind_flash_layer(flash, g0, l, L, err) && L.cvec == flash.find(lamina::block_name(l, "cvec")),
              kind + ": its control vector bound");
    }
    {
        WeightTable none;
        FlashLayer L;
        std::string err;
        const bool bound = bind_flash_layer(none, g0, 5, L, err);
        check(!bound && err == "blk.5.hc_attn_norm.weight is missing",
              "a layer the table lacks: its first tensor named (" + err + ")");
    }

    for (int s = 0; s < kShapeCount; ++s) {
        const ModelGeometry& g = kCompiledShapes[s];
        const lamina::kernels::QsaShapes q = lamina::kernels::qsa_shapes(g);
        check(q.n_head == g.n_head && q.n_head_kv == g.n_head_kv && q.head_dim == g.head_dim && q.n_rot == g.n_rot &&
                  q.idx_n_head == g.idx_q_heads && q.idx_dim == g.idx_key_dim && q.idx_block == g.idx_block &&
                  q.idx_top_k == g.idx_top_k && q.page_size == lamina::kernels::qsa_real_shapes().page_size,
              std::string(kShapeTitles[s]) + ": the QSA shapes every field from its geometry, the page the kernels'");
    }
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
