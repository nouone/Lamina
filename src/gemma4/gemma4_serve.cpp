// src/gemma4/gemma4_serve.cpp - the Gemma 4 engine's command line (run_engine: the parse, the setup, generate mode;
// --serve: lamina/program/split_serve.hpp's protocol and conversation cache); lamina::gemma4::run and check_args
// (lamina/gemma4/engine.hpp).
#include "gemma4_engine.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/gemma4/chat_tags.hpp"
#include "lamina/program/split_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace lamina::gemma4 {

// ------------------------------------------------------------------------------------------------ the command line
// --prefill auto (the default): a prompt chunk's rows, doubled up to the most while the VRAM holds the whole context
// beside them (on long prompts each doubling up to 4,096 rows is faster; 8,192 is slower for the 12B)
constexpr int kPrefillRows = 1024, kPrefillMaxRows = 4096;

struct Args {
    std::string model, drafter, drafter_flag = lamina::kDrafterFlag;
    lamina::program::GenModeArgs gen;
    lamina::program::SplitArgs split;
    int drafts = kDraftsPerStep, prefill = kPrefillRows, prefill_max = kPrefillMaxRows;
    bool serve = false, graphs = true, vision = false;
    lamina::core::CacheOptions copt;
};

int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = 8192;   // (a checkpoint at each multiple of 8,192 cells of a read)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return lamina::program::flag_value(argc, argv, i); };
        if (a == "--native" || a == "--model") o.model = next();
        else if (o.split.parse(a, next) || o.gen.parse(a, next)) {
        } else if (a == "--serve") o.serve = true;
        else if (a == "--no-graph") o.graphs = false;
        else if (a == "--prefill") {   // (auto: the default; N: chunks of N rows alone)
            const std::string v = next();
            const bool fixed = v != "auto";
            o.prefill = fixed ? std::max(0, std::atoi(v.c_str())) : kPrefillRows;
            o.prefill_max = fixed ? o.prefill : kPrefillMaxRows;
        } else if (a == "--vision") o.vision = true;
        else if (a == "--drafts-per-step") o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(next())));
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {
        } else if (lamina::is_drafter_flag(a, i + 1 < argc ? argv[i + 1] : "")) {
            o.drafter_flag = a;
            o.drafter = next();
        } else {
            std::fprintf(stderr, "lamina: Gemma 4's path does not take %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL is required\n");
        return 2;
    }
    if (!o.drafter.empty()) {
        if (const std::string e =
                lamina::drafter_mismatch(o.drafter_flag, o.drafter, lamina::DrafterKind::Gemma4Assistant, "Gemma 4",
                                         "its gemma4-assistant file (unsloth's mtp-*.gguf beside the model)");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 2;
        }
    }
    return 0;
}

/// Generate mode: --tokens read, --n tokens greedy (--force's ids fed in their place; with a drafter and no --force,
/// drafted windows), the full logits (--dump-full-logits) and the run's numbers
int generate(Engine& E, Args& o) {
    const Model& m = *E.m;
    std::vector<int32_t> prompt, forced;
    if (const std::string e = lamina::program::gen_inputs(o.gen.tokens, o.gen.force, m.g.n_vocab, E.ctx - kMaxT, prompt,
                                                          forced, o.gen.n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    lamina::program::ImageCells ir;
    if (!o.gen.emb.empty()) {
        if (const std::string e = lamina::program::prompt_pictures(E, o.gen.emb, prompt, {}, ir); !e.empty()) {
            std::fprintf(stderr, "lamina: --emb: %s\n", e.c_str());
            return 2;
        }
        E.img = &ir;
    }
    FILE* ff = o.gen.dump_full.empty() ? nullptr : std::fopen(o.gen.dump_full.c_str(), "wb");
    const auto t0 = Clock::now();
    E.feed(prompt.data(), (int64_t) prompt.size());
    E.img = nullptr;
    std::vector<float> lg;
    E.host_logits(0, lg);
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    std::vector<int32_t> gen, hist = lamina::program::penalty_history(prompt);
    auto emit = [&](int32_t t, int row) {
        gen.push_back(t);
        if (ff) {
            E.host_logits(row, lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        return (int) gen.size() < o.gen.n_gen;
    };
    auto greedy_pick = [&] {
        int32_t x = -1;
        E.host_picks(1, &x);
        return x;
    };
    lamina::program::Answered a;
    if (o.gen.n_gen > 0)
        a = lamina::program::answer(E, greedy_pick(), o.gen.n_gen, forced.empty() ? E.drafts : 0,
                                    lamina::program::sampler_params({}), hist, forced, emit, greedy_pick);
    const double tg_ms = ms_since(t1);
    if (ff) std::fclose(ff);
    lamina::program::print_gen(gen);
    lamina::program::print_gen_times(prompt.size(), pp_ms, gen.size(), tg_ms);
    if (a.windows > 0)
        std::fprintf(stderr, "lamina: %lld windows, %lld drafts offered, %lld kept (%.1f%%), %.2f tokens a window\n",
                     a.windows, a.offered, a.kept, a.offered ? 100.0 * (double) a.kept / (double) a.offered : 0.0,
                     (double) gen.size() / (double) a.windows);
    return 0;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    const Placement where = o.split.placement(o.prefill);
    CK(cudaSetDevice(where.devs[0]));
    // the split's cards' peer copies checked before the model fills their memory (a process of its own)
    if (where.devs.size() > 1) lamina::core::PeerLinks::get().check(where.devs);
    std::error_code ec;
    const uint64_t draft_bytes = o.drafter.empty() ? 0 : (uint64_t) std::filesystem::file_size(o.drafter, ec);
    std::string err;
    Model m;
    if (!load(o.model, m, where, draft_bytes, err) || (!o.drafter.empty() && !load_drafter(o.drafter, m, err))) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint64_t> reserve;   // (by stage: the GPUs the plan took, in where's order)
    for (size_t s = 0; s < m.stage_dev.size(); ++s) reserve.push_back(where.reserve[s]);
    Engine E;
    E.use_graphs = o.graphs;
    E.vision = o.vision || !o.gen.emb.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr, "lamina: the model's vocabulary has no %.*s token, so --vision has no cells to fill\n",
                     (int) kImagePad.size(), kImagePad.data());
        return 2;
    }
    E.init(m, std::min<int64_t>(o.split.max_ctx, m.g.n_ctx), o.prefill, o.prefill_max, reserve);
    E.drafts = m.drafter.on ? o.drafts : 0;
    lamina::core::GpuClocks clocks;
    o.split.add_clocks(clocks, m.stage_dev);
    if (o.serve) {
        lamina::program::SplitServe<Engine> sv(E, o.copt);
        sv.clocks = &clocks;
        sv.clocks_hold = o.split.clocks_hold;
        return sv.run();
    }
    clocks.hold();   // (generate mode: the run is one request)
    if (o.gen.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    return generate(E, o);
}

}   // namespace lamina::gemma4

int lamina::gemma4::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::gemma4::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
