// src/nemochonk/nemochonk_serve.cpp - the NemoChonk engine's command line (run_engine: the parse, the setup, generate
// mode; --serve: lamina/program/split_serve.hpp's protocol and conversation cache); lamina::nemochonk::run and
// check_args (lamina/nemochonk/engine.hpp).
#include "nemochonk_engine.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/program/split_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace lamina::nemochonk {

namespace {

constexpr int kPrefillRows = 1024;           // a prompt chunk's rows (--prefill)
constexpr int64_t kCheckpointCells = 8192;   // --serve's checkpoint at each multiple of these cells of a read

struct Args {
    std::string model, drafter, drafter_flag = lamina::kDrafterFlag;
    int drafts = kDraftsPerStep;
    bool drafts_asked = false;   // (--drafts-per-step or --drafter given)
    int64_t draft_vocab = 0;     // (--draft-vocab: the whole vocabulary)
    lamina::program::GenModeArgs gen;
    lamina::program::SplitArgs split;
    int prefill = kPrefillRows;
    bool serve = false, graphs = true;   // (--no-graph: windows launched eagerly)
    std::string profile, profile_save;   // (--expert-profile, --expert-profile-save)
    double profile_every = 1;            // (--expert-profile-save-every: minutes; 0: at the exit alone)
    bool vision = false;                 // (--vision: GENI requests' pictures)
    bool ram_on_cpu = false;             // (--ram-experts cpu)
    int cpu_threads = 0;                 // (--pool-workers: a worker a core)
    lamina::core::CacheOptions copt;
};

int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = kCheckpointCells;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return lamina::program::flag_value(argc, argv, i); };
        if (a == "--native" || a == "--model") o.model = next();
        else if (o.split.parse(a, next) || o.gen.parse(a, next)) {
        } else if (a == "--prefill") {   // (auto: the default)
            const std::string v = next();
            o.prefill = v == "auto" ? kPrefillRows : std::max(0, std::atoi(v.c_str()));
        } else if (a == "--drafts-per-step") {
            o.drafts = std::clamp(std::atoi(next()), 0, kMaxT - 1);
            o.drafts_asked = true;
        } else if (a == "--draft-vocab") o.draft_vocab = std::max(0, std::atoi(next()));
        else if (lamina::is_drafter_flag(a, i + 1 < argc ? argv[i + 1] : "")) {
            o.drafter_flag = a;
            o.drafter = next();
            o.drafts_asked = true;
        } else if (a == "--serve") o.serve = true;
        else if (a == "--vision") o.vision = true;
        else if (a == "--no-graph") o.graphs = false;
        else if (a == "--pool-workers") o.cpu_threads = std::max(0, std::atoi(next()));
        else if (a == "--ram-experts") {
            const std::string v = next();
            if (v != "cpu" && v != "gpu") {
                std::fprintf(stderr, "lamina: --ram-experts is gpu or cpu, not %s\n", v.c_str());
                return 2;
            }
            o.ram_on_cpu = v == "cpu";
        } else if (a == "--expert-profile") o.profile = next();
        else if (a == "--expert-profile-save") o.profile_save = next();
        else if (a == "--expert-profile-save-every") o.profile_every = std::max(0.0, std::atof(next()));
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {
        } else {
            std::fprintf(stderr, "lamina: Mistral 5 Nano's path does not take %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL is required\n");
        return 2;
    }
    if (!o.drafter.empty()) {
        if (const std::string e =
                lamina::drafter_mismatch(o.drafter_flag, o.drafter, lamina::DrafterKind::NemoChonkMtp, "Mistral 5 Nano",
                                         "its MTP head (the model file's block, or unsloth's mtp-*.gguf)");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 2;
        }
    }
    return 0;
}

/// Generate mode: --tokens read, --n tokens greedy (--force's ids fed in their place; with drafts and no --force,
/// drafted windows), the full logits (--dump-full-logits) and the run's numbers
int generate(Engine& E, const Args& o) {
    const Model& m = *E.m;
    std::vector<int32_t> prompt, forced;
    int n_gen = o.gen.n_gen;
    if (const std::string e =
            lamina::program::gen_inputs(o.gen.tokens, o.gen.force, m.g.n_vocab, E.ctx - kMaxT, prompt, forced, n_gen);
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
    const double pp_ms = lamina::core::ms_since(t0);
    const auto t1 = Clock::now();
    std::vector<int32_t> gen, hist = lamina::program::penalty_history(prompt);
    auto emit = [&](int32_t t, int row) {
        gen.push_back(t);
        if (ff) {
            E.host_logits(row, lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        return (int) gen.size() < n_gen;
    };
    auto greedy_pick = [&] {
        int32_t x = -1;
        E.host_picks(1, &x);
        return x;
    };
    lamina::program::Answered a;
    if (n_gen > 0)
        a = lamina::program::answer(E, greedy_pick(), n_gen, forced.empty() ? E.drafts : 0,
                                    lamina::program::sampler_params({}), hist, forced, emit, greedy_pick);
    const double tg_ms = lamina::core::ms_since(t1);
    if (ff) std::fclose(ff);
    if (a.windows > 0)
        std::fprintf(stderr, "lamina: %lld windows, %lld drafts offered, %lld kept (%.1f%%), %.2f tokens a window\n",
                     a.windows, a.offered, a.kept, a.offered > 0 ? 100.0 * (double) a.kept / (double) a.offered : 0.0,
                     (double) gen.size() / (double) a.windows);
    lamina::program::print_gen(gen);
    lamina::program::print_gen_times(prompt.size(), pp_ms, gen.size(), tg_ms);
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
    std::string err;
    Model m;
    m.profile_asked = !o.profile.empty();
    std::error_code ec;
    if (m.profile_asked) m.profile = o.profile;
    else if (!o.profile_save.empty() &&
             std::filesystem::exists(std::u8string(o.profile_save.begin(), o.profile_save.end()), ec))
        m.profile = o.profile_save;   // (an earlier run's)
    if (!load(o.model, m, where, MtpSource{o.drafts > 0, o.drafter, o.drafts_asked}, err)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint64_t> reserve;   // (by stage: the GPUs the plan took, in where's order)
    for (size_t s = 0; s < m.stages.dev.size(); ++s) reserve.push_back(where.reserve[s]);
    Engine E;
    E.drafts = m.mtp.on() ? o.drafts : 0;
    E.ram_on_cpu = o.ram_on_cpu;
    E.cpu_threads = o.cpu_threads;
    E.profile_save = o.profile_save;
    E.profile_every = o.profile_every * 60;
    E.vision = o.vision || !o.gen.emb.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr, "lamina: the model's vocabulary has no %.*s token, so --vision has no cells to fill\n",
                     (int) kImagePad.size(), kImagePad.data());
        return 2;
    }
    E.init(m, std::min<int64_t>(o.split.max_ctx, m.g.n_ctx), o.prefill, reserve);
    if (E.mtp()) E.draft_vocab(o.draft_vocab);
    E.use_graphs = o.graphs;
    lamina::core::GpuClocks clocks;
    o.split.add_clocks(clocks, m.stages.dev);
    if (o.serve) {
        lamina::core::WarmUp warm;
        o.split.add_warm_up(warm, m.stages.dev, clocks);
        lamina::program::SplitServe<Engine> sv(E, o.copt);
        sv.clocks = &clocks;
        sv.clocks_hold = o.split.clocks_hold;
        sv.warm = &warm;
        const int rc = sv.run();
        E.profile_write(true);
        return rc;
    }
    clocks.hold();   // (generate mode: the run is one request)
    if (o.gen.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    const int rc = generate(E, o);
    E.profile_write(true);
    return rc;
}

}   // namespace

}   // namespace lamina::nemochonk

int lamina::nemochonk::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::nemochonk::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
