// src/core/expert_placement.cpp - learned expert placement.  Read the header first.
#include "lamina/core/expert_placement.hpp"

#include "lamina/core/expert_cache.hpp"
#include "lamina/platform/whole_file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string_view>

namespace lamina::core {
namespace {

constexpr char kMagic[4] = {'L', 'X', 'U', 'P'};
constexpr uint32_t kVersion = 1;
/// A phase's counts are halved past this many picks a pair, so what a PC did long ago fades.
constexpr uint64_t kMaxPicksPerPair = 4096;

uint64_t sum(const std::vector<uint64_t>& v) { return std::accumulate(v.begin(), v.end(), uint64_t{0}); }

void fade(std::vector<uint64_t>& v) {
    while (sum(v) > kMaxPicksPerPair * v.size())
        for (uint64_t& x : v) x /= 2;
}

template <class T> void put(std::string& out, const T* data, size_t n) {
    out.append(reinterpret_cast<const char*>(data), n * sizeof(T));
}

template <class T> bool take(std::string_view& in, T* data, size_t n) {
    if (in.size() / sizeof(T) < n) return false;
    if (n > 0) std::memcpy(data, in.data(), n * sizeof(T));
    in.remove_prefix(n * sizeof(T));
    return true;
}

/// Whether `ranking` holds each pair of the model once
bool complete(const ExpertRanking& ranking, int64_t layers, int64_t experts) {
    if (ranking.size() != (size_t) (layers * experts)) return false;
    std::vector<uint8_t> seen(ranking.size(), 0);
    for (const auto& [l, e] : ranking) {
        if (l < 0 || l >= layers || e < 0 || e >= experts || seen[(size_t) (l * experts + e)]++) return false;
    }
    return true;
}

}   // namespace

ExpertRanking BalancedPolicy::rank(const ExpertUse& use, const ExpertRanking& prior, int64_t layers,
                                   int64_t experts) const {
    const size_t n = (size_t) (layers * experts);
    const double all = (double) n;
    std::vector<std::pair<double, size_t>> order(prior.size());   // (score, place in the prior)
    const double decode = (double) sum(use.decode), prompt = (double) sum(use.prompt);
    // share x trust: picks / total x total / (total + half_trust x pairs)
    const double d = decode_weight / (decode + half_trust * all), p = prompt_weight / (prompt + half_trust * all);
    for (size_t r = 0; r < prior.size(); ++r) {
        const size_t i = (size_t) (prior[r].first * experts + prior[r].second);
        order[r] = {d * (double) use.decode[i] + p * (double) use.prompt[i] +
                        prior_weight * 2.0 * (all - (double) r) / (all * (all + 1.0)),
                    r};
    }
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    ExpertRanking out(prior.size());
    for (size_t r = 0; r < out.size(); ++r) out[r] = prior[order[r].second];
    return out;
}

bool parse_ram_experts(std::string_view word, RamExperts& out) {
    if (word != "cpu" && word != "gpu") return false;
    out = word == "cpu" ? RamExperts::Cpu : RamExperts::Gpu;
    return true;
}

std::vector<int> assign_tiers(const ExpertRanking& ranking, const std::vector<size_t>& blob_bytes,
                              const std::vector<size_t>& capacity) {
    std::vector<size_t> left = capacity;
    std::vector<int> tier(ranking.size());
    for (size_t r = 0; r < ranking.size(); ++r) {
        const size_t need = blob_bytes[(size_t) ranking[r].first];
        size_t t = 0;
        while (t < left.size() && left[t] < need) ++t;
        if (t < left.size()) left[t] -= need;
        tier[r] = (int) t;
    }
    return tier;
}

std::string model_files_identity(const std::vector<std::string>& paths) {
    constexpr uint64_t kBlock = 4096, kBlocks = 16;
    uint64_t h = 0xcbf29ce484222325ull;   // FNV-1a 64
    auto add = [&](const char* p, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t) p[i]) * 0x100000001b3ull;
    };
    std::vector<char> block(kBlock);
    uint64_t total = 0;
    for (const std::string& path : paths) {
        std::ifstream f(std::filesystem::path(path), std::ios::binary | std::ios::ate);
        const std::streamoff end = f ? (std::streamoff) f.tellg() : -1;
        if (end < 0) return {};
        const uint64_t size = (uint64_t) end;
        add(reinterpret_cast<const char*>(&size), sizeof size);
        const uint64_t last = size > kBlock ? size - kBlock : 0;
        for (uint64_t b = 0; b < kBlocks; ++b) {
            const uint64_t at = last * b / (kBlocks - 1);   // the first and the last among them
            const size_t n = (size_t) std::min(kBlock, size - at);
            if (!f.seekg((std::streamoff) at) || !f.read(block.data(), (std::streamsize) n)) return {};
            add(block.data(), n);
        }
        total += size;
    }
    if (paths.empty()) return {};
    char text[64];
    std::snprintf(text, sizeof text, "%016llx-%llu", (unsigned long long) h, (unsigned long long) total);
    return text;
}

bool write_expert_use(const std::string& path, const ExpertModel& model, const ExpertUse& use,
                      const ExpertRanking& ranking, std::string& err) {
    std::string tail(kMagic, sizeof kMagic);
    const uint32_t head[3] = {kVersion, (uint32_t) model.identity.size(), (uint32_t) model.prior.size()};
    put(tail, head, 3);
    tail += model.identity;
    for (const auto& [l, e] : model.prior) {
        const uint16_t pair[2] = {(uint16_t) l, (uint16_t) e};
        put(tail, pair, 2);
    }
    put(tail, use.decode.data(), use.decode.size());
    put(tail, use.prompt.data(), use.prompt.size());
    return write_expert_profile(path, model.layers, model.experts, ranking, err, tail);
}

bool read_expert_use(const std::string& path, int64_t layers, int64_t experts, std::string& identity,
                     ExpertRanking& prior, ExpertUse& use, std::string& err) {
    const size_t n = (size_t) (layers * experts);
    identity.clear();
    use.decode.assign(n, 0);
    use.prompt.assign(n, 0);
    int64_t slots = 0;
    if (!read_expert_profile(path, layers, experts, prior, slots, err)) return false;
    std::string bytes;
    if (!lamina::platform::read_whole_file(path, bytes)) {
        err = "cannot read " + path;
        return false;
    }
    std::string_view in(bytes);
    // read_expert_profile's part: the magic, five counts, the ranked pairs and the table of ranks
    in.remove_prefix(std::min(in.size(), 24 + prior.size() * 4 + n * 4));
    if (in.empty()) return true;   // a plain profile
    char magic[4];
    uint32_t head[3] = {0, 0, 0};
    std::vector<uint16_t> pairs(n * 2);
    bool ok = take(in, magic, 4) && std::memcmp(magic, kMagic, 4) == 0 && take(in, head, 3) && head[0] == kVersion &&
              head[1] <= in.size() && head[2] == n;
    if (ok) {
        identity.assign(in.data(), head[1]);
        in.remove_prefix(head[1]);
        ok = take(in, pairs.data(), pairs.size()) && take(in, use.decode.data(), n) && take(in, use.prompt.data(), n) &&
             in.empty();
    }
    if (ok) {
        prior.resize(n);
        for (size_t r = 0; r < n; ++r) prior[r] = {pairs[r * 2], pairs[r * 2 + 1]};
        ok = complete(prior, layers, experts);
    }
    if (!ok) err = path + " has counts this version cannot read";
    return ok;
}

ExpertRanking LearnedPlacement::rank() const {
    static const BalancedPolicy balanced;
    const PlacementPolicy& policy = options_.policy ? *options_.policy : balanced;
    return policy.rank(use_, model_.prior, model_.layers, model_.experts);
}

void LearnedPlacement::open(ExpertModel model, Options options, std::string& note) {
    model_ = std::move(model);
    options_ = std::move(options);
    ranking_ = model_.prior;
    learned_ = dirty_ = false;
    saved_at_ = std::chrono::steady_clock::now();
    note.clear();
    if (!recording()) return;
    const size_t n = (size_t) (model_.layers * model_.experts);
    use_.decode.assign(n, 0);
    use_.prompt.assign(n, 0);
    auto off = [&](const std::string& why) {
        note = why + "; expert use is not recorded and the usual placement is taken";
        options_.path.clear();
    };
    if (model_.identity.empty()) return off("the model's files could not be identified");
    if (!complete(model_.prior, model_.layers, model_.experts)) return off("the engine's ranking is not complete");
    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::path(options_.path), ec)) {
        if (ec) return off("cannot look at " + options_.path);
        note = "no profile yet: the usual placement, and expert use is recorded to " + options_.path;
        return;
    }
    std::string identity, err;
    ExpertRanking prior;
    ExpertUse use;
    if (!read_expert_use(options_.path, model_.layers, model_.experts, identity, prior, use, err)) return off(err);
    if (!identity.empty() && identity != model_.identity)
        return off(options_.path + " was learned from another model file");
    if (!options_.prior_named && complete(prior, model_.layers, model_.experts)) model_.prior = std::move(prior);
    use_ = std::move(use);
    const uint64_t decode = sum(use_.decode), prompt = sum(use_.prompt);
    learned_ = decode + prompt > 0;
    ExpertRanking ranked = learned_ ? rank() : model_.prior;
    if (!complete(ranked, model_.layers, model_.experts)) {
        learned_ = false;
        note = "the placement policy's ranking is not complete; the usual placement is taken";
        return;
    }
    ranking_ = std::move(ranked);
    char counts[96];
    std::snprintf(counts, sizeof counts, " (%.1fM decode picks, %.1fM prompt picks)", (double) decode / 1e6,
                  (double) prompt / 1e6);
    note = "placement learned from " + options_.path + counts;
}

void LearnedPlacement::tick() {
    if (options_.save_every_min <= 0 || !dirty_) return;
    const std::chrono::duration<double, std::ratio<60>> since = std::chrono::steady_clock::now() - saved_at_;
    if (since.count() >= options_.save_every_min) save();
}

void LearnedPlacement::save() {
    if (!recording() || !dirty_) return;
    fade(use_.decode);
    fade(use_.prompt);
    std::string err;
    if (write_expert_use(options_.path, model_, use_, rank(), err)) dirty_ = false;
    else std::fprintf(stderr, "lamina: the expert profile was not saved: %s\n", err.c_str());
    saved_at_ = std::chrono::steady_clock::now();
}

}   // namespace lamina::core
