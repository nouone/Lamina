// src/qwen35/q36_load.cpp - the qwen35 path's model read from its file (q36_model.hpp): its checks, the layer split's
// plan, the dense tensors on their stage's GPU, the routed experts mapped; the LoRA adapters read and placed on their
// products' GPUs.
#include "q36_model.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>

namespace lamina::qwen35 {

using lamina::GgmlType;
using lamina::kMiB;
using lamina::core::Fatal;
using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)

size_t loan_keep(int dev) {
    const size_t asked = (size_t) lamina::core::gpu_loan_asked(dev);
    return asked == 0 ? 0 : asked + kLoanFree;
}

namespace {
std::map<int, size_t>& reserves_set() {   // --stage-reserve-mib's, by device
    static std::map<int, size_t> set;
    return set;
}
}   // namespace

void set_vram_reserve(int dev, size_t bytes) { reserves_set()[dev] = bytes; }

size_t vram_reserve(int dev) {
    if (const auto it = reserves_set().find(dev); it != reserves_set().end()) return it->second;
    // (the desktop's share: the default reserves' difference, where the desktop draws on the card)
    return kVramReserve + (size_t) (lamina::core::gpu_default_reserve(dev) - lamina::core::kReserveHeadless);
}

namespace {

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!lamina::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

using lamina::core::tensor_floats;   // a tensor's values as f32 on the host (F32, BF16 / F16 widened, Q8_0 scaled)

/// About the bytes Engine::init's buffers take per row of a prompt chunk.
uint64_t buffer_bytes_per_row(const Model& m) {
    const auto& g = m.g;
    const uint64_t N = g.n_embd, C = g.ssm_conv_channels, VD = g.ssm_value_dim, HQ = g.n_head * g.head_dim;
    const uint64_t FW = m.moe ? g.n_ff_shexp : g.n_ff, Kp = m.moe ? m.top_k : 1;
    const uint64_t max_in = std::max<uint64_t>({2 * N, VD, HQ, FW});
    const uint64_t floats =
        6 * N + 2 * C + 2 * VD + 2 * g.n_head_kv * g.head_dim + 5 * HQ + 3 * FW + (Kp + 2) * N + (g.n_expert + 1);
    uint64_t bytes = 4 * floats + 2 * max_in + 3 * max_in;                    // + the FP16 and q8_1 images
                                                                              // of a projection's input
    if (m.moe) bytes += Kp * (12 * (uint64_t) g.n_ff + 2 * N + 2 * g.n_ff);   // the prompt experts' MMQ buffers
    return bytes;
}

/// The layer split: one stage on the current GPU without --second-gpu; with `split`, its layer counts; else the fewest
/// of `devs`, in order, that hold the model: the layers in order, each stage taking what its GPU holds (its free VRAM
/// less the engine's buffers at a `chunk`-token prompt chunk, 1.5 GiB and its reserve past kVramReserve (the desktop's
/// share): a layer's tensors, the attention layers'
/// K / V at `ctx` cells; the first stage's the embedding, the last's the head and the MTP block) but a layer for each
/// later stage, and the last the rest. A model with experts that no split holds runs on the first GPU alone (hybrid).
/// `ctx_auto` (--max-context auto): `ctx` becomes the file's trained context where the GPUs hold it, else the longest
/// they do in steps of kCtxStep, one GPU's too (the hybrid mode: at most kCtxDefault; --layer-split: the trained one).
/// `lora`: the adapters' bytes per block (the MTP block at n_layers), the head's at n_layers + 1.
bool plan_stages(Model& m, const lamina::GgufModel& gm, const std::vector<int>& devs, const std::vector<int>& split,
                 int& ctx, bool ctx_auto, int chunk, const std::vector<uint64_t>& lora, std::string& err) {
    const auto& g = m.g;
    const size_t nl = (size_t) g.n_layers;
    m.stage_dev = devs;
    m.stage_end.clear();
    int trained = kCtxDefault;
    if (ctx_auto) {
        const lamina::MetaValue* v = gm.meta().get(lamina::architecture(gm.meta()) + ".context_length");
        if (v != nullptr && v->is_num() && v->num() >= kCtxStep) trained = (int) std::min(v->num(), 1073741824.0);
        ctx = trained;
    }
    if (devs.size() == 1 && !ctx_auto) {
        m.stage_end.push_back(nl);
        return true;
    }
    if (devs.size() > 1 && !split.empty()) {
        if (split.size() != devs.size()) {
            err = "--layer-split takes a layer count for every GPU (" + std::to_string(devs.size()) + ")";
            return false;
        }
        size_t end = 0;
        for (const int c : split) {
            if (c < 1) {
                err = "--layer-split: every GPU takes at least one layer";
                return false;
            }
            end += (size_t) c;
            m.stage_end.push_back(end);
        }
        if (end != nl) {
            err = "--layer-split: the counts add up to " + std::to_string(end) + " layers, the model has " +
                  std::to_string(nl);
            return false;
        }
        return true;
    }
    // per layer without its K / V (the MTP block at nl), and the K / V a cell of the attention layers and the MTP
    // block; the rest: the embedding, the head
    std::vector<uint64_t> cost(nl + 1, 0), kv(nl + 1, 0);
    uint64_t embd = 0, tail = 0;
    for (size_t si = 0; si < gm.size(); ++si)
        for (const lamina::TensorInfo& t : gm.shard(si).tensors()) {
            const uint64_t b = lamina::tensor_payload_bytes(t);
            if (const int64_t l = lamina::block_layer(t.name); l >= 0) {
                if ((size_t) l <= nl) cost[(size_t) l] += b;
            } else if (t.name == "token_embd.weight") {
                embd += b;
            } else {
                tail += b;
            }
        }
    const uint64_t kv_cell = (uint64_t) g.n_head_kv * m.kv_row() * 2;
    for (size_t l = 0; l <= nl; ++l)
        if (l == nl ? g.n_mtp_layers > 0 : lamina::core::is_qsa_layer(g, (int64_t) l)) kv[l] = kv_cell;
    for (size_t l = 0; l < lora.size() && l <= nl + 1; ++l) (l <= nl ? cost[l] : tail) += lora[l];
    tail += cost[nl];
    const uint64_t overhead = ((uint64_t) 3 << 29) + (uint64_t) chunk * buffer_bytes_per_row(m);
    // a loan asked of a card (kVramReserve): it stays free there past the 1.5 GiB, where the same number of GPUs
    // still holds the model (room_loan; else the split is the one without the loan); the card's reserve past
    // kVramReserve (the desktop's share, or its reserve=) stays free too
    std::vector<uint64_t> room_plain(devs.size()), room_loan(devs.size());
    bool any_loan = false;
    for (size_t i = 0; i < devs.size(); ++i) {
        size_t fr = 0, tot = 0;
        CK(cudaSetDevice(devs[i]));
        CK(lamina::core::device_mem_info(&fr, &tot));
        const uint64_t base = (uint64_t) std::max<int64_t>(0, (int64_t) overhead + reserve_past(devs[i]));
        const uint64_t keep = base + loan_keep(devs[i]);
        room_plain[i] = fr > base ? fr - base : 0;
        room_loan[i] = fr > keep ? fr - keep : 0;
        any_loan = any_loan || keep != base;
    }
    CK(cudaSetDevice(devs[0]));
    const auto take = [&](size_t n, const std::vector<size_t>& ends) {
        m.stage_dev.assign(devs.begin(), devs.begin() + (std::ptrdiff_t) n);
        m.stage_end = ends;
        // the GPUs left out: the context the query made goes
        for (size_t i = n; i < devs.size(); ++i) lamina::core::gpu_reset_unused(devs[i]);
        CK(cudaSetDevice(devs[0]));
    };
    // the split at `c` cells: the fewest GPUs that hold the model (with a card's loan where as many still do), each
    // stage's end; false where none do (said in err)
    const auto split_at = [&](int64_t c, size_t& n_out, std::vector<size_t>& ends_out) {
        const auto at = [&](size_t l) { return cost[l] + kv[l] * (uint64_t) c; };
        const uint64_t last_fixed = tail + kv[nl] * (uint64_t) c;
        for (size_t n = 1; n <= devs.size(); ++n)
            for (const bool with_loan : {true, false}) {
                if (with_loan && !any_loan) continue;
                const std::vector<uint64_t>& room = with_loan ? room_loan : room_plain;
                std::vector<size_t> ends;
                size_t l = 0;
                bool stuck = false;   // a GPU before the last holds no layer: more GPUs do not help
                for (size_t i = 0; i < n; ++i) {
                    const uint64_t fixed = (i == 0 ? embd : 0) + (i + 1 == n ? last_fixed : 0);
                    const uint64_t r = room[i] > fixed ? room[i] - fixed : 0;
                    const size_t first = l;
                    if (i + 1 == n) {
                        uint64_t need = 0;
                        for (; l < nl; ++l) need += at(l);
                        if (need > r) {
                            err = "the GPUs do not hold the model at a context of " + std::to_string(c) +
                                  ", the last needing " + std::to_string(need >> 20) + " MiB of its " +
                                  std::to_string(r >> 20) + " MiB of room";
                            break;
                        }
                    } else {
                        for (uint64_t used = 0; l + (n - 1 - i) < nl && used + at(l) <= r; ++l) used += at(l);
                        if (l == first) {
                            err = "GPU " + std::to_string(devs[i]) + " holds no layer";
                            stuck = true;
                            break;
                        }
                    }
                    ends.push_back(l);
                }
                if (ends.size() == n) {
                    n_out = n;
                    ends_out = std::move(ends);
                    return true;
                }
                if (stuck && !with_loan) return false;
            }
        return false;
    };
    size_t n = 0;
    std::vector<size_t> ends;
    bool found = split_at(ctx, n, ends);
    if (!found && ctx_auto) {   // the longest context the GPUs hold, in whole steps
        int best = 0;
        for (int lo = 1, hi = trained / kCtxStep; lo <= hi;) {
            const int mid = lo + (hi - lo) / 2;
            size_t n2 = 0;
            std::vector<size_t> e2;
            if (split_at((int64_t) mid * kCtxStep, n2, e2)) {
                best = mid;
                lo = mid + 1;
            } else hi = mid - 1;
        }
        if (best > 0) {
            ctx = best * kCtxStep;
            found = split_at(ctx, n, ends);
            std::fprintf(stderr,
                         "lamina: the context is %d cells, what the GPUs hold (the trained %d do not fit); "
                         "--max-context sets one\n",
                         ctx, trained);
        }
    }
    if (found) {
        take(n, ends);
        if (n == 1) std::fprintf(stderr, "lamina: GPU %d holds the model: no layer split\n", devs[0]);
        return true;
    }
    if (m.moe) {   // the split needs every expert in VRAM; one GPU runs the rest of them on the CPU
        if (ctx_auto) ctx = std::min(trained, kCtxDefault);
        take(1, {nl});
        std::fprintf(stderr, "lamina: no layer split, %s: GPU %d runs alone, the CPU computing the experts it lacks\n",
                     err.c_str(), devs[0]);
        if (ctx_auto) std::fprintf(stderr, "lamina: the context is %d cells\n", ctx);
        return true;
    }
    err += ctx_auto ? "; another GPU, or a smaller quant of the model"
                    : "; a shorter --max-context, --layer-split or another GPU";
    return false;
}

// ------------------------------------------------------------------------------------------------ LoRA adapters
/// An adapter's pair: its product's tensor name, its lora_a [n_in, rank] and lora_b [rank, n_out]
struct LoraPair {
    std::string name;
    const lamina::TensorInfo* a = nullptr;
    const lamina::TensorInfo* b = nullptr;
};

/// An adapter file lora_file_problem has taken, read as llama.cpp reads one: its alpha, task name and prompt prefix,
/// and its pairs (each .lora_a with its .lora_b; the norms' vectors left out, as llama.cpp leaves them).
void lora_read(const lamina::GgufFile& f, LoraAdapter& ad, std::vector<LoraPair>& pairs) {
    if (const lamina::MetaValue* v = f.get("adapter.lora.alpha"); v != nullptr && v->is_num())
        ad.alpha = (float) v->num();
    ad.task_name = lamina::meta_string(f, "adapter.lora.task_name");
    ad.prompt_prefix = lamina::meta_string(f, "adapter.lora.prompt_prefix");
    std::map<std::string, LoraPair> by;
    for (const lamina::TensorInfo& t : f.tensors()) {
        const std::string& n = t.name;
        auto ends = [&](const char* s) {
            const size_t k = std::strlen(s);
            return n.size() > k && n.compare(n.size() - k, k, s) == 0;
        };
        if (ends(".lora_a") || ends(".lora_b")) {
            LoraPair& p = by[n.substr(0, n.size() - 7)];
            p.name = n.substr(0, n.size() - 7);
            (ends(".lora_a") ? p.a : p.b) = &t;
        }
    }
    pairs.clear();
    for (auto& [name, p] : by) pairs.push_back(p);
}

int lora_rank_pad(int r) { return (int) lamina::core::lora_padded_rank(r); }
/// a pair kept in F32 (a part in F32 or BF16) or F16 (both in F16 or Q8_0)
bool lora_f32(const LoraPair& p) {
    return p.a->type == GgmlType::F32 || p.a->type == GgmlType::BF16 || p.b->type == GgmlType::F32 ||
           p.b->type == GgmlType::BF16;
}
uint64_t lora_pair_bytes(const LoraPair& p) {
    return (p.a->shape[0] + p.b->shape[1]) * (uint64_t) lora_rank_pad((int) p.a->shape[1]) * (lora_f32(p) ? 4 : 2);
}
/// blk.N's N (the MTP block's too), else -1
int64_t lora_block(const std::string& name) { return lamina::block_layer(name); }

/// The adapters' bytes on the GPUs per block (the MTP block at n_layers), the head's at n_layers + 1: the split's plan.
bool lora_scan(const std::vector<LoraSpec>& specs, int64_t n_layers, std::vector<uint64_t>& cost, std::string& err) {
    cost.assign((size_t) n_layers + 2, 0);
    for (const LoraSpec& sp : specs) {
        try {
            const lamina::GgufFile f(sp.path);
            LoraAdapter ad;
            std::vector<LoraPair> pairs;
            lora_read(f, ad, pairs);   // (lora_file_problem took it before: the load's first step)
            for (const LoraPair& p : pairs) {
                const int64_t l = p.name == "output.weight" ? n_layers + 1 : lora_block(p.name);
                if (l >= 0 && l <= n_layers + 1) cost[(size_t) l] += lora_pair_bytes(p);
            }
        } catch (const std::exception& e) {
            err = sp.path + ": " + e.what();
            return false;
        }
    }
    return true;
}

/// The product a pair adds to, by its tensor's name: the Mat's pairs slot (or the F32 alpha / beta product's), its GPU
/// and widths; false for a name this path has no product for or takes no pair at (lora_file_problem, which the load
/// runs first, says which).
bool lora_target(Model& m, const std::string& name, const LoraMat**& slot, int& dev, int& n_in, int& n_out) {
    const auto& g = m.g;
    auto take = [&](Mat& w, int d) {
        if (w.d == nullptr) return false;
        slot = &w.lora;
        dev = d;
        n_in = w.n_in;
        n_out = w.n_out;
        return true;
    };
    if (name == "output.weight") return take(m.head, m.stage_dev.back());
    const int64_t l = lora_block(name);
    const size_t dot = name.find('.', 4);
    if (l < 0 || l > g.n_layers || (l == g.n_layers && !m.has_mtp) || dot == std::string::npos) return false;
    Layer& L = l == g.n_layers ? m.mtp : m.layers[(size_t) l];
    const int d = m.dev_of(l);
    const std::string s = name.substr(dot + 1);
    if (s == "attn_qkv.weight") return take(L.qkv, d);
    if (s == "attn_gate.weight") return take(L.zg, d);
    if (s == "ssm_out.weight") return take(L.ssm_out, d);
    if (s == "attn_q.weight") return take(L.wq, d);
    if (s == "attn_k.weight") return take(L.wk, d);
    if (s == "attn_v.weight") return take(L.wv, d);
    if (s == "attn_output.weight") return take(L.wo, d);
    if (s == "ffn_gate.weight") return take(L.ffn_gate, d);
    if (s == "ffn_up.weight") return take(L.ffn_up, d);
    if (s == "ffn_down.weight") return take(L.ffn_down, d);
    if (s == "ffn_gate_shexp.weight") return take(L.sh_gate, d);
    if (s == "ffn_up_shexp.weight") return take(L.sh_up, d);
    if (s == "ffn_down_shexp.weight") return take(L.sh_down, d);
    if (s == "nextn.eh_proj.weight" && l == g.n_layers) return take(m.eh_proj, d);
    if ((s == "ssm_alpha.weight" || s == "ssm_beta.weight") && L.alpha != nullptr) {
        slot = s == "ssm_alpha.weight" ? &L.lora_alpha : &L.lora_beta;
        dev = d;
        n_in = (int) g.n_embd;
        n_out = (int) g.ssm_v_heads;
        return true;
    }
    return false;   // the routed experts, the router, the shared expert's gate, a tensor the model lacks
}

/// floats to the current GPU, in `arena`: in F32, or rounded to F16
void* lora_upload(lamina::core::WeightArena& arena, const std::vector<float>& v, bool f32) {
    if (f32) return arena.copy(v.data(), v.size() * 4);
    std::vector<__half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half_rn(v[i]);
    return arena.copy(h.data(), h.size() * 2);
}

/// --lora's files onto the loaded model: each pair checked against its product (llama.cpp's checks) and placed on the
/// product's GPU, its rank padded to whole groups.
bool load_loras(Model& m, const std::vector<LoraSpec>& specs, std::string& err) {
    std::map<const LoraMat**, LoraMat*> made;   // a product's pairs, the files adding to them in their order
    std::vector<float> fa, fb;
    for (size_t ai = 0; ai < specs.size(); ++ai) {
        const auto t0 = Clock::now();
        try {
            const lamina::GgufFile f(specs[ai].path);
            LoraAdapter ad;
            ad.path = specs[ai].path;
            std::vector<LoraPair> pairs;
            lora_read(f, ad, pairs);   // (lora_file_problem took it against the model: load())
            for (const LoraPair& p : pairs) {
                const LoraMat** slot = nullptr;
                int dev = 0, n_in = 0, n_out = 0;
                if (!lora_target(m, p.name, slot, dev, n_in, n_out)) {
                    err = ad.path + ": " + p.name + ": the model has no product that takes it";
                    return false;
                }
                const int rank = (int) p.a->shape[1], rp = lora_rank_pad(rank);
                // (lora_file_problem held the file to it before the load; held again over what is read now)
                if (std::string e = lamina::core::lora_pair_problem(p.name, n_in, n_out, (int64_t) p.a->shape[0],
                                                                    (int64_t) p.b->shape[1], rank);
                    !e.empty()) {
                    err = ad.path + ": " + e;
                    return false;
                }
                if (!tensor_floats(*p.a, f.tensor_data(*p.a), fa) || !tensor_floats(*p.b, f.tensor_data(*p.b), fb)) {
                    err = ad.path + ": " + p.name + ": an unreadable pair";
                    return false;
                }
                // A [rank][n_in] -> [rp][n_in] (zero rows); B [n_out][rank] -> [n_out][rp] (zero columns)
                std::vector<float> pa((size_t) rp * n_in, 0.f), pb((size_t) n_out * rp, 0.f);
                std::memcpy(pa.data(), fa.data(), (size_t) rank * n_in * 4);
                for (int j = 0; j < n_out; ++j)
                    std::memcpy(&pb[(size_t) j * rp], &fb[(size_t) j * rank], (size_t) rank * 4);
                LoraSeg sg;
                sg.adapter = (int) ai;
                sg.rank = rp;
                sg.rank_true = (float) rank;
                sg.f32 = lora_f32(p);
                CK(cudaSetDevice(dev));
                sg.a = lora_upload(m.weights, pa, sg.f32);
                sg.b = lora_upload(m.weights, pb, sg.f32);
                ad.bytes += (pa.size() + pb.size()) * (sg.f32 ? 4 : 2);
                LoraMat*& lm = made[slot];
                if (lm == nullptr) {
                    m.lora_mats.emplace_back();
                    lm = &m.lora_mats.back();
                    *slot = lm;
                }
                lm->segs.push_back(sg);
                ad.rank_min = ad.pairs ? std::min(ad.rank_min, rank) : rank;
                ad.rank_max = std::max(ad.rank_max, rank);
                ++ad.pairs;
            }
            std::fprintf(stderr,
                         "lamina: LoRA adapter %zu: %s: %d pairs, rank %d%s%s, alpha %g, %.1f MiB on the GPUs in "
                         "%.1f s\n",
                         ai, ad.path.c_str(), ad.pairs, ad.rank_min, ad.rank_max != ad.rank_min ? " to " : "",
                         ad.rank_max != ad.rank_min ? std::to_string(ad.rank_max).c_str() : "", (double) ad.alpha,
                         (double) ad.bytes / kMiB, ms_since(t0) / 1000.0);
            m.loras.push_back(std::move(ad));
        } catch (const std::exception& e) {
            err = specs[ai].path + ": " + e.what();
            return false;
        }
    }
    CK(cudaSetDevice(m.stage_dev.front()));
    return true;
}

}   // namespace

bool load(const std::string& path, Model& m, std::string& err, bool want_mtp, const std::vector<int>& devs,
          const std::vector<int>& split, int& ctx, bool ctx_auto, int chunk, const std::vector<LoraSpec>& lora_specs) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<lamina::GgufModel>(lamina::GgufModel::open(path));
    const lamina::GgufModel& gm = *m.file;
    // what the file must hold for this path, before anything is placed (lamina check says the same of it): its
    // geometry, layout, kernels' limits and tensors' types; the geometry and the tensors counted come back
    size_t checked = 0;
    if (err = lamina::core::qwen35_file_problem(gm, &m.g, &m.top_k, &checked); !err.empty()) return false;
    m.moe = m.g.family == lamina::ModelFamily::Qwen35Moe;
    const auto& g = m.g;
    const std::string p = lamina::architecture(gm.meta()) + ".";
    if (const lamina::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const lamina::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const lamina::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    m.end_ids = gm.meta().end_ids();
    m.chat = gm.meta().chat_tokens();
    m.special_ids = gm.meta().special_ids();
    // each adapter against the model, from their headers, before anything is placed (lamina check says the same)
    for (const LoraSpec& sp : lora_specs) {
        try {
            const lamina::GgufFile adapter(sp.path);
            if (std::string e = lamina::core::lora_file_problem(adapter, &gm); !e.empty()) {
                err = sp.path + ": " + e;
                return false;
            }
        } catch (const std::exception& e) {
            err = sp.path + ": " + e.what();
            return false;
        }
    }
    std::vector<uint64_t> lora_cost;
    if (!lora_scan(lora_specs, m.g.n_layers, lora_cost, err)) return false;
    if (!plan_stages(m, gm, devs, split, ctx, ctx_auto, chunk, lora_cost, err)) return false;
    uint64_t bytes = 0;
    const lamina::core::GgufLoader GL(gm, m.weights);
    std::map<int, std::vector<lamina::core::Upload>> uploads;   // each GPU's matrices, sent at the load's end
    auto find = [&](const std::string& name, size_t& s) { return GL.find(name, &s); };
    auto f32 = [&](const std::string& name) -> const float* {
        bytes += GL.find(name)->elements() * 4;
        return GL.f32(name);
    };
    auto mat = [&](const std::string& name) -> Mat {
        const lamina::TensorInfo* t = GL.find(name);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];   // (a type the native MMVQ takes: qwen35_file_problem, which load() runs first)
        int dev = 0;
        CK(cudaGetDevice(&dev));
        w.d = GL.device_room(name, uploads[dev]);   // (with the zeroed tail: the prompt chunks run MMQ over them)
        bytes += lamina::tensor_payload_bytes(*t);
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--drafts-per-step): the VRAM it takes is then
    // the same either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on drafts
    (void) want_mtp;
    m.has_mtp = g.n_mtp_layers > 0;
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        CK(cudaSetDevice(m.dev_of(l)));   // a layer's tensors on its stage's GPU
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || lamina::core::is_qsa_layer(g, l);
        y.attn_norm = f32(L(l, "attn_norm.weight"));
        y.post_norm = f32(L(l, "post_attention_norm.weight"));
        if (!y.attn) {
            y.qkv = mat(L(l, "attn_qkv.weight"));
            y.zg = mat(L(l, "attn_gate.weight"));
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.alpha = f32(L(l, "ssm_alpha.weight"));
            y.beta = f32(L(l, "ssm_beta.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
        }
        if (!m.moe) {   // a dense FFN
            y.ffn_gate = mat(L(l, "ffn_gate.weight"));
            y.ffn_up = mat(L(l, "ffn_up.weight"));
            y.ffn_down = mat(L(l, "ffn_down.weight"));
            continue;
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        y.router_ext = reinterpret_cast<float*>(m.weights.take((size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const lamina::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const lamina::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const lamina::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        // (gate and up of one type, a format the expert kernels take: qwen35_file_problem)
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        y.stride = lamina::core::expert_stride(y.L.gu_type, y.L.d_type, y.L.bytes, 16);
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
    }
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
    }
    CK(cudaSetDevice(m.stage_dev.back()));
    m.out_norm = f32("output_norm.weight");
    m.head = mat("output.weight");
    CK(cudaSetDevice(m.stage_dev.front()));
    {
        size_t s = 0;
        const lamina::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_rows = (int64_t) t->shape[1];   // (rows iq_embed_rows reads: qwen35_file_problem)
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = lamina::tensor_payload_bytes(*t);
        uint8_t* d = m.weights.take(nb);
        uploads[m.stage_dev.front()].push_back({d, gm.shard(s).tensor_data(*t), nb});
        m.embd = m.embd_mtp = d;
        bytes += nb;
        if (m.has_mtp && m.stage_dev.size() > 1) {   // the MTP block embeds its tokens on
                                                     // the last stage's GPU: a copy there
            CK(cudaSetDevice(m.stage_dev.back()));
            d = m.weights.take(nb);
            uploads[m.stage_dev.back()].push_back({d, gm.shard(s).tensor_data(*t), nb});
            m.embd_mtp = d;
            bytes += nb;
        }
    }
    for (const auto& [dev, jobs] : uploads) {   // the matrices' bytes: 8 threads a GPU, through pinned staging
        CK(cudaSetDevice(dev));
        if (!lamina::core::upload_parallel(jobs, "the dense weights' upload", err)) return false;
    }
    CK(cudaSetDevice(m.stage_dev.front()));
    std::fprintf(stderr,
                 "lamina: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n",
                 path.c_str(), checked, (double) bytes / (1 << 30), ms_since(t0) / 1000.0);
    return load_loras(m, lora_specs, err);
}

void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    std::memcpy(dst, L.src_g + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}
}   // namespace lamina::qwen35
