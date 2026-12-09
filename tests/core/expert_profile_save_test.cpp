// #477: --expert-profile-save's profile - blend_learned_profile's order (each layer's counted share plus the prior's
// estimated one) and write_expert_profile's file, byte for byte tools/make_profile.py's format, read back by
// read_expert_profile, which refuses a header whose counts the model or the file cannot hold and a pair ranked twice.
// CPU only: no device is touched.
//
//     expert_profile_save_test [<dump> <prior profile> <expected profile>]
//
// With files: blend_learned_profile over a run's dumped counts against a profile ranked from them by a separate
// implementation of the same blend.
#include "lamina/core/expert_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}   // namespace

int main(int argc, char** argv) {
    using Pair = std::pair<int32_t, int32_t>;
    if (argc == 4) {   // a run's counts against rank.py's blend of them
        std::FILE* f = std::fopen(argv[1], "rb");
        int32_t n = 0;
        if (f == nullptr || std::fread(&n, 4, 1, f) != 1 || n <= 0) {
            std::puts("FAIL: the dump");
            return 1;
        }
        std::vector<double> heat((size_t) n);
        const bool ok = std::fread(heat.data(), 8, (size_t) n, f) == (size_t) n;
        std::fclose(f);
        std::vector<Pair> prior, want;
        int64_t slots = 0;
        std::string err;
        const int64_t layers = 48, experts = n / 48;
        if (!ok || !lamina::core::read_expert_profile(argv[2], layers, experts, prior, slots, err) ||
            !lamina::core::read_expert_profile(argv[3], layers, experts, want, slots, err)) {
            std::printf("FAIL: %s\n", err.c_str());
            return 1;
        }
        const bool same = lamina::core::blend_learned_profile(layers, experts, heat, prior) == want;
        std::puts(same ? "expert_profile_save_test: the blend is rank.py's" : "FAIL: the blend differs from rank.py's");
        return same ? 0 : 1;
    }
    const int64_t L = 3, E = 4;   // 12 pairs, index = layer * 4 + expert
    // two rankings of all 12 pairs for the file's checks
    const std::vector<Pair> r = {{1, 1}, {0, 2}, {2, 3}, {0, 0}, {2, 0}, {1, 3},
                                 {0, 1}, {0, 3}, {1, 0}, {1, 2}, {2, 1}, {2, 2}};
    const std::vector<Pair> r0 = {{0, 2}, {1, 1}, {2, 0}, {1, 3}, {0, 1}, {0, 0},
                                  {0, 3}, {1, 0}, {1, 2}, {2, 1}, {2, 2}, {2, 3}};

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "lamina_profile_save_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "learned.bin").string();
    std::string err;
    check(lamina::core::write_expert_profile(path, L, E, r, err), "written");
    check(!std::filesystem::exists(path + ".tmp"), "no temporary file left");
    // the bytes make_profile.write_profile would write for the same ranking
    std::vector<uint8_t> want(4);
    std::memcpy(want.data(), "STRP", 4);
    auto u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) want.push_back((uint8_t) (v >> (8 * b)));
    };
    auto u16 = [&](uint32_t v) {
        want.push_back((uint8_t) v);
        want.push_back((uint8_t) (v >> 8));
    };
    for (uint32_t v : {1u, 3u, 4u, 12u, 12u}) u32(v);
    for (const Pair& p : r) {
        u16((uint32_t) p.first);
        u16((uint32_t) p.second);
    }
    std::vector<int32_t> table(12, -1);
    for (size_t i = 0; i < r.size(); ++i) table[(size_t) (r[i].first * E + r[i].second)] = (int32_t) i;
    for (int32_t v : table) u32((uint32_t) v);
    std::vector<uint8_t> got(want.size() + 1);
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        got.resize(std::fread(got.data(), 1, got.size(), f));
        std::fclose(f);
    }
    check(got == want, "the file is make_profile.py's format, byte for byte");
    std::vector<Pair> back;
    int64_t slots = 0;
    check(lamina::core::read_expert_profile(path, L, E, back, slots, err) && back == r && slots == 12,
          "read back by the loader");
    // a second save replaces the first (the rename over an existing file)
    check(lamina::core::write_expert_profile(path, L, E, r0, err), "written again");
    check(lamina::core::read_expert_profile(path, L, E, back, slots, err) && back == r0, "replaced");
    check(!lamina::core::write_expert_profile(path, L, E, {{3, 0}}, err), "a pair out of range is refused");
    check(!lamina::core::write_expert_profile(path, L, E, {{0, 1}, {1, 1}, {0, 1}}, err),
          "a pair ranked twice is refused");
    check(lamina::core::read_expert_profile(path, L, E, back, slots, err) && back == r0,
          "a refused save keeps the file");
    // a header alone (24 bytes) whose counts the model or the file cannot hold: refused before anything is sized from
    // them (2^32 - 1 pairs asked 48 GiB first)
    auto header_only = [&](uint32_t want_slots, uint32_t pairs) {
        const std::string h = (dir / "header.bin").string();
        const uint32_t hdr[5] = {1u, (uint32_t) L, (uint32_t) E, want_slots, pairs};
        if (std::FILE* f = std::fopen(h.c_str(), "wb")) {
            std::fwrite("STRP", 1, 4, f);
            std::fwrite(hdr, 4, 5, f);
            std::fclose(f);
        }
        slots = 0;
        return !lamina::core::read_expert_profile(h, L, E, back, slots, err) && slots == 0;
    };
    {   // a pair ranked twice (a hand-made profile): a start sizes a slot for each ranked pair, and the repeat's would
        // move every later expert into the slot sized for the one before it
        const std::string h = (dir / "repeat.bin").string();
        const uint32_t hdr[5] = {1u, (uint32_t) L, (uint32_t) E, 3u, 3u};
        const uint16_t pairs[6] = {0, 1, 1, 1, 0, 1};
        const std::vector<int32_t> ranks((size_t) (L * E), -1);
        if (std::FILE* f = std::fopen(h.c_str(), "wb")) {
            std::fwrite("STRP", 1, 4, f);
            std::fwrite(hdr, 4, 5, f);
            std::fwrite(pairs, 2, 6, f);
            std::fwrite(ranks.data(), 4, ranks.size(), f);
            std::fclose(f);
        }
        check(!lamina::core::read_expert_profile(h, L, E, back, slots, err) &&
                  err.find("pair 2 is (layer 0, expert 1), which pair 0 ranked") != std::string::npos,
              "a profile ranking a pair twice is refused, naming both places");
    }
    check(header_only(0xffffffffu, 0xffffffffu), "a header claiming 2^32 - 1 pairs is refused");
    check(header_only((uint32_t) (L * E) + 1, 0), "a header claiming more slots than the model's experts is refused");
    check(header_only((uint32_t) (L * E), (uint32_t) (L * E)), "a ranked list the file does not hold is refused");
    std::filesystem::remove_all(dir);

    // the blend, one layer: prior ranks e2 0, e0 1, e3 2, e1 3 -> estimated shares 0.48, 0.24, 0.16, 0.12; counted
    // shares e1 0.75, e3 0.25 -> scores e1 0.87, e2 0.48, e3 0.41, e0 0.24
    const std::vector<Pair> prior1 = {{0, 2}, {0, 0}, {0, 3}, {0, 1}};
    const std::vector<double> heat1 = {0.0, 6.0, 0.0, 2.0};
    check(lamina::core::blend_learned_profile(1, 4, heat1, prior1) == std::vector<Pair>{{0, 1}, {0, 2}, {0, 3}, {0, 0}},
          "the blend: counted and estimated shares added");
    check(lamina::core::blend_learned_profile(1, 4, {}, prior1) == prior1, "the blend without counts: the prior");
    check(lamina::core::blend_learned_profile(1, 4, heat1, prior1, 0.0) ==
              std::vector<Pair>{{0, 1}, {0, 3}, {0, 2}, {0, 0}},
          "the blend at w 0: the counts, then the prior");
    // two layers ranked across: layer 1's shares outrank layer 0's prior-only pairs
    const std::vector<Pair> prior2 = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    const std::vector<double> heat2 = {0.0, 0.0, 0.0, 5.0};
    const std::vector<Pair> b2 = lamina::core::blend_learned_profile(2, 2, heat2, prior2);
    check(b2.size() == 4 && b2[0] == Pair(1, 1) && b2[1] == Pair(0, 0), "the blend ranks across layers by score");
    {   // over all pairs (a model whose looped layers count each visit): a pair's share of all the heat plus 1 / (its
        // start place + 1) over the places' sum taken place by place, stable by score - written out here directly
        const int64_t L3 = 5, E3 = 37;
        std::vector<Pair> start;
        for (int64_t e = 0; e < E3; ++e)
            for (int64_t l = 0; l < L3; ++l) start.emplace_back((int32_t) l, (int32_t) e);
        uint32_t rng = 7;
        auto next = [&] {
            rng = rng * 1664525u + 1013904223u;
            return rng >> 8;
        };
        for (size_t i = start.size(); i-- > 1;) std::swap(start[i], start[next() % (i + 1)]);
        std::vector<float> heat_f((size_t) (L3 * E3));
        for (float& x : heat_f) x = (float) (next() % 40) * 0.37f;   // zeros and equal counts among them
        double all = 0, places = 0;
        for (const float x : heat_f) all += x;
        for (size_t k = 0; k < start.size(); ++k) places += 1.0 / (double) (k + 1);
        std::vector<std::pair<double, size_t>> score(start.size());
        for (size_t k = 0; k < start.size(); ++k) {
            const double h = heat_f[(size_t) start[k].first * (size_t) E3 + (size_t) start[k].second];
            score[k] = {(all > 0 ? h / all : 0.0) + 1.0 / (double) (k + 1) / places, k};
        }
        std::stable_sort(score.begin(), score.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<Pair> want3;
        for (const auto& x : score) want3.push_back(start[x.second]);
        const std::vector<double> heat3(heat_f.begin(), heat_f.end());
        check(lamina::core::blend_learned_profile(L3, E3, heat3, start, 1.0, false) == want3,
              "the blend over all pairs: the shares of all the heat and of the start's places, to the bit");
    }
    if (fails == 0) std::puts("expert_profile_save_test: OK");
    return fails == 0 ? 0 : 1;
}
