// Learned expert placement (expert_placement.hpp): counts to a file and back, the ranking made of them, the tiers
// filled from it, and the cases that must leave an engine's own placement alone - no profile, another model's, a file
// cut short.  CPU only: no device is touched.
//
//     expert_placement_test [<profile> <layers> <experts> <model file>...]
//
// With files: a profile made by a separate implementation - its identity against the model's, its ranking against the
// one made here of its counts.
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_placement.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace lamina::core;
using Phase = LearnedPlacement::Phase;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++fails;
}

constexpr int64_t kLayers = 3, kExperts = 8;

ExpertModel model(const char* identity = "model-a") {
    ExpertModel m{identity, kLayers, kExperts, {}};
    for (int32_t e = 0; e < kExperts; ++e)
        for (int32_t l = 0; l < kLayers; ++l) m.prior.emplace_back(l, e);
    return m;
}

LearnedPlacement::Options at(const std::string& path) {
    LearnedPlacement::Options o;
    o.path = path;
    return o;
}

size_t place(const ExpertRanking& r, int32_t l, int32_t e) {
    for (size_t i = 0; i < r.size(); ++i)
        if (r[i] == std::pair{l, e}) return i;
    return r.size();
}

void write(const std::string& path, const std::string& bytes) {
    std::ofstream(path, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
}

/// A policy of an engine's own: the prior backwards
struct Backwards final : PlacementPolicy {
    ExpertRanking rank(const ExpertUse&, const ExpertRanking& prior, int64_t, int64_t) const override {
        return {prior.rbegin(), prior.rend()};
    }
};
}   // namespace

int main(int argc, char** argv) {
    if (argc > 4) {
        ExpertModel m{model_files_identity({argv + 4, argv + argc}), std::stoll(argv[2]), std::stoll(argv[3]), {}};
        ExpertRanking stored;
        std::string why;
        int64_t slots = 0;
        if (!read_expert_profile(argv[1], m.layers, m.experts, stored, slots, why)) return std::puts(why.c_str()), 1;
        m.prior = stored;
        LearnedPlacement p;
        p.open(m, at(argv[1]), why);
        std::puts(why.c_str());
        check(p.learned() && p.ranking() == stored, "the file's ranking");
        return fails != 0;
    }
    const auto dir = std::filesystem::temp_directory_path() / "lamina-expert-placement-test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "learned.bin").string();
    std::string note, err;

    {   // off: the engine's ranking, nothing counted or written
        LearnedPlacement p;
        p.open(model(), {}, note);
        const int id = 1;
        p.count(0, &id, 1, Phase::Decode);
        p.save();
        check(p.ranking() == model().prior && !p.recording() && !p.learned() && note.empty(), "off");
    }
    std::vector<int> hot(50000, 7);
    {   // no profile yet: the same ranking, counted and saved
        LearnedPlacement p;
        p.open(model(), at(path), note);
        check(p.ranking() == model().prior && p.recording() && !p.learned(), "no profile: the usual placement");
        p.save();
        check(!std::filesystem::exists(path), "nothing counted, nothing written");
        p.count(2, hot.data(), hot.size(), Phase::Decode);
        const int ids[] = {6, 6, 5};
        p.count(1, ids, 3, Phase::Prompt);
        check(p.use().decode[2 * 8 + 7] == hot.size() && p.use().prompt[1 * 8 + 6] == 2, "counts by phase");
        check(p.ranking() == model().prior, "a run's own counts move nothing in it");
        p.tick();
        check(!std::filesystem::exists(path), "tick waits for its interval");
        p.save();
        check(std::filesystem::exists(path), "saved");
    }
    {   // the next start
        LearnedPlacement p;
        p.open(model(), at(path), note);
        check(p.learned() && p.ranking().size() == size_t(kLayers * kExperts), "learned");
        check(p.ranking()[0] == std::pair<int32_t, int32_t>{2, 7}, "the most used expert is first");
        check(p.use().decode[2 * 8 + 7] == hot.size() && p.use().prompt[1 * 8 + 5] == 1, "counts read back");
        ExpertRanking plain;
        int64_t slots = 0;
        check(read_expert_profile(path, kLayers, kExperts, plain, slots, err) && plain == p.ranking(),
              "any reader of a profile takes the file");
        Backwards backwards;
        auto o = at(path);
        o.policy = &backwards;
        p.open(model(), o, note);
        check(p.ranking().front() == model().prior.back(), "a policy of the engine's own");
        ExpertModel other = model();
        std::swap(other.prior.front(), other.prior.back());
        p.open(other, at(path), note);
        check(p.ranking()[1] == model().prior[0], "the prior it was learned over is kept");
    }
    {   // long use fades: halved past 4,096 picks a pair, so new habits still show
        const std::string old = (dir / "old.bin").string();
        LearnedPlacement p;
        p.open(model(), at(old), note);
        for (int i = 0; i < 3; ++i) p.count(0, hot.data(), hot.size(), Phase::Decode);
        p.save();
        check(p.use().decode[7] == 75000, "faded");
    }
    {   // another model's, or damaged: left alone, not used, not overwritten
        const auto size = std::filesystem::file_size(path);
        LearnedPlacement p;
        p.open(model("model-b"), at(path), note);
        p.count(0, hot.data(), hot.size(), Phase::Decode);
        p.save();
        check(p.ranking() == model().prior && !p.recording() && std::filesystem::file_size(path) == size,
              "another model's profile");
        std::ifstream f(path, std::ios::binary);
        std::string bytes((size_t) size, '\0');
        f.read(bytes.data(), (std::streamsize) size);
        const std::string cut = (dir / "cut.bin").string();
        for (const size_t n : {size_t(0), size_t(10), size_t(60), size_t(size) - 9, size_t(size) - 200}) {
            write(cut, bytes.substr(0, n));
            p.open(model(), at(cut), note);
            check(p.ranking() == model().prior && !p.recording(), "a file cut short");
        }
    }
    {   // a plain profile at the path: its order, and counting starts
        const std::string plain = (dir / "plain.bin").string();
        ExpertRanking order = model().prior;
        std::swap(order[0], order[5]);
        check(write_expert_profile(plain, kLayers, kExperts, order, err), "a plain profile");
        LearnedPlacement p;
        p.open(model(), at(plain), note);
        check(p.ranking() == order && p.recording() && !p.learned(), "a plain profile is a prior");
    }
    {   // the policy: little evidence moves little; both phases count; no picks keep the prior
        const ExpertRanking prior = model().prior;
        ExpertUse use{std::vector<uint64_t>(24, 0), std::vector<uint64_t>(24, 0)};
        const BalancedPolicy policy;
        check(policy.rank(use, prior, kLayers, kExperts) == prior, "no picks: the prior");
        use.decode[23] = 2;
        check(policy.rank(use, prior, kLayers, kExperts) == prior, "two picks move nothing");
        use.decode[23] = use.prompt[22] = 1000000;
        const ExpertRanking r = policy.rank(use, prior, kLayers, kExperts);
        check(place(r, 2, 7) < 2 && place(r, 2, 6) < 2, "decode and prompt picks both count");
    }
    {   // tiers: the first with room, by the layer's own blob size, as the engines filled them
        const std::vector<size_t> bytes = {10, 30, 10};
        const auto t = assign_tiers({{0, 0}, {1, 0}, {2, 0}, {1, 1}, {0, 1}}, bytes, {25, 30});
        check(t == std::vector<int>({0, 1, 0, 2, 2}), "tiers");
        check(assign_tiers({{0, 0}}, bytes, {}) == std::vector<int>({0}), "no GPU tier: RAM");
    }
    {
        RamExperts who = RamExperts::Cpu;
        check(parse_ram_experts("gpu", who) && who == RamExperts::Gpu, "--ram-experts gpu");
        check(parse_ram_experts("cpu", who) && who == RamExperts::Cpu, "--ram-experts cpu");
        check(!parse_ram_experts("copy", who) && !parse_ram_experts("", who), "--ram-experts: another word");
    }
    {   // identity: the content, not the path
        const std::string a = (dir / "a.gguf").string(), b = (dir / "b.gguf").string();
        std::string bytes(100000, 'x');
        write(a, bytes);
        write(b, bytes);
        const std::string id = model_files_identity({a});
        check(!id.empty() && id == model_files_identity({b}) && id != model_files_identity({a, b}), "a copy");
        bytes[bytes.size() - 1] = 'y';
        write(b, bytes);
        check(id != model_files_identity({b}), "other content of the same size");
        write(b, "tiny");
        check(!model_files_identity({b}).empty() && model_files_identity({a, "missing"}).empty(), "small, missing");
    }
    std::filesystem::remove_all(dir);
    if (!fails) std::puts("ok");
    return fails != 0;
}
