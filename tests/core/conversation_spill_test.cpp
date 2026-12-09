// tests/core/conversation_spill_test.cpp - the disk tier under the prompt cache's RAM park (CPU only):
//
//   1. the snapshot file: a parked conversation's exact image (token ids, image keys, checkpoint buffers and
//      K/V copy) round-trips byte for byte; every corruption - a flipped byte in a region, a truncated file, a
//      foreign header - is rejected, and an interrupted write (the temp file left behind) never lists an entry;
//   2. the fingerprint: a model, KV, rope or engine change (any fingerprint change) rejects every entry at open
//      and removes the dead files;
//   3. the index: entries listed at open match the park's rule (reusable()) on the ids read back from the files -
//      an exact prefix hit only, a changed prompt none; a line naming a missing file is dropped;
//   4. budgets: the cap evicts the least recently used whole, a snapshot larger than the tier is refused, and
//      the cost rule keeps a short conversation off the disk when re-reading beats the round trip;
//   5. idle expiry: the wall-clock timer starts at the first save and persists in the index; a reuse (touch)
//      resets it, priming does not; an expired snapshot is removed at open, hidden from matching, and dropped
//      when a request meets it mid-session; LRU eviction is untouched.
#include "lamina/core/conversation_spill.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <string>
#include <thread>
#include <vector>

using lamina::core::ConversationSpill;
using lamina::core::ImgKey;
using lamina::core::SpillCost;
using lamina::core::SpillFingerprint;
using lamina::core::SpillSnapshot;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr uint64_t kCkpt = 512;   // a checkpoint buffer's bytes in these tests

SpillFingerprint fp_of(const std::string& s) {
    SpillFingerprint f;
    f.text = s;
    f.hash = SpillFingerprint::hash_text(s);
    return f;
}

// a conversation of `cells` tokens (ids 100 + i%7), checkpoints at every 1000 (and at the end), a K/V copy
SpillSnapshot conv(int64_t cells, uint64_t ckpt_bytes = kCkpt) {
    SpillSnapshot s;
    s.tokens.resize((size_t) cells);
    for (int64_t i = 0; i < cells; ++i) s.tokens[(size_t) i] = 100 + i % 7;
    for (int64_t p = 1000; p <= cells; p += 1000) {
        s.ckpt_pos.push_back(p);
        std::vector<uint8_t> b(ckpt_bytes);
        for (uint64_t k = 0; k < ckpt_bytes; ++k) b[(size_t) k] = (uint8_t) ((p * 31 + k * 7) & 0xFF);
        s.ckpts.push_back(std::move(b));
    }
    s.kv_cells = cells;
    s.kv.fill((size_t) cells * 10, 0);
    for (size_t i = 0; i < s.kv.size(); ++i) s.kv[i] = (uint8_t) (i * 13 + 5);
    return s;
}

std::vector<int64_t> prompt(int64_t cells) {
    std::vector<int64_t> ids((size_t) cells);
    for (int64_t i = 0; i < cells; ++i) ids[(size_t) i] = 100 + i % 7;
    return ids;
}

std::vector<int64_t> prompt_b(int64_t cells) {
    std::vector<int64_t> ids((size_t) cells);
    for (int64_t i = 0; i < cells; ++i) ids[(size_t) i] = 200 + i % 5;
    return ids;
}

// a conversation on prompt_b's tokens: a different conversation than conv()'s, never a prefix of it
SpillSnapshot conv_b(int64_t cells, uint64_t ckpt_bytes = kCkpt) {
    SpillSnapshot s;
    s.tokens = prompt_b(cells);
    for (int64_t p = 1000; p <= cells; p += 1000) {
        s.ckpt_pos.push_back(p);
        std::vector<uint8_t> b(ckpt_bytes);
        for (uint64_t k = 0; k < ckpt_bytes; ++k) b[(size_t) k] = (uint8_t) ((p * 17 + k * 5) & 0xFF);
        s.ckpts.push_back(std::move(b));
    }
    s.kv_cells = cells;
    s.kv.fill((size_t) cells * 10, 0);
    for (size_t i = 0; i < s.kv.size(); ++i) s.kv[i] = (uint8_t) (i * 11 + 3);
    return s;
}

std::vector<int64_t> prompt_c(int64_t cells) {
    std::vector<int64_t> ids((size_t) cells);
    for (int64_t i = 0; i < cells; ++i) ids[(size_t) i] = 300 + i % 11;
    return ids;
}

SpillSnapshot conv_c(int64_t cells, uint64_t ckpt_bytes = kCkpt) {
    SpillSnapshot s;
    s.tokens = prompt_c(cells);
    for (int64_t p = 1000; p <= cells; p += 1000) {
        s.ckpt_pos.push_back(p);
        std::vector<uint8_t> b(ckpt_bytes);
        for (uint64_t k = 0; k < ckpt_bytes; ++k) b[(size_t) k] = (uint8_t) ((p * 13 + k * 3) & 0xFF);
        s.ckpts.push_back(std::move(b));
    }
    s.kv_cells = cells;
    s.kv.fill((size_t) cells * 10, 0);
    for (size_t i = 0; i < s.kv.size(); ++i) s.kv[i] = (uint8_t) (i * 7 + 9);
    return s;
}

std::filesystem::path test_dir(const char* name) {
    return std::filesystem::temp_directory_path() / ("lamina_spill_test_" + std::string(name));
}

void wipe(const std::filesystem::path& d) {
    std::error_code ec;
    std::filesystem::remove_all(d, ec);
}

bool same(const SpillSnapshot& a, const SpillSnapshot& b) {
    return a.tokens == b.tokens && a.imgs == b.imgs && a.ckpt_pos == b.ckpt_pos && a.ckpts == b.ckpts && a.kv == b.kv &&
           a.kv_cells == b.kv_cells;
}

/// Rewrite one index line's idle timer (the fourth column, v2) to `epoch`, keeping its expiry column, as if
/// that snapshot had last been reused then.  The index is the timer's persistence: this is how a long idle
/// period arrives at open.
bool set_index_idle(const std::filesystem::path& dir, uint64_t serial, uint64_t epoch) {
    std::ifstream in(dir / "index.txt", std::ios::binary);
    std::string line;
    std::ostringstream out;
    bool hit = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ls(line);
        std::string key;
        uint64_t s = 0;
        if ((ls >> key >> s) && key == "entry" && s == serial) {
            std::string rest;
            std::getline(ls, rest);
            std::istringstream fs(rest);
            uint64_t bytes = 0, stamp = 0, idle = 0, expiry = 0;
            if (!(fs >> bytes >> stamp >> idle >> expiry)) return false;
            std::string tail;
            std::getline(fs, tail);
            out << "entry " << serial << " " << bytes << " " << stamp << " " << epoch << " " << expiry << " " << tail
                << "\n";
            hit = true;
            continue;
        }
        out << line << "\n";
    }
    if (!hit) return false;
    std::ofstream f(dir / "index.txt", std::ios::binary | std::ios::trunc);
    f << out.str();
    return (bool) f;
}

/// A v1 index line (no idle columns) for `serial`, built from the v2 line of a fresh entry.
bool downgrade_index_line(const std::filesystem::path& dir, uint64_t serial) {
    std::ifstream in(dir / "index.txt", std::ios::binary);
    std::string line;
    std::ostringstream out;
    bool hit = false;
    out << "# lamina conversation spill index v1\n";
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("# lamina conversation spill index", 0) == 0) continue;
        std::istringstream ls(line);
        std::string key;
        uint64_t s = 0;
        if ((ls >> key >> s) && key == "entry" && s == serial) {
            std::string rest;
            std::getline(ls, rest);
            std::istringstream fs(rest);
            uint64_t bytes = 0, stamp = 0, idle = 0, expiry = 0;
            if (!(fs >> bytes >> stamp >> idle >> expiry)) return false;
            std::string tail;
            std::getline(fs, tail);
            out << "entry " << serial << " " << bytes << " " << stamp << " " << tail << "\n";   // no idle columns
            hit = true;
            continue;
        }
        out << line << "\n";
    }
    if (!hit) return false;
    std::ofstream f(dir / "index.txt", std::ios::binary | std::ios::trunc);
    f << out.str();
    return (bool) f;
}

}   // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a crash must still show the last check that ran
    {
        SpillSnapshot first = conv(5000), second = conv(5000);
        std::promise<void> writing, finish;
        auto started = writing.get_future();
        auto release = finish.get_future();
        lamina::core::SpillWriter writer(
            [&](const SpillSnapshot&) {
                writing.set_value();
                release.wait();
            },
            first.bytes());
        const bool accepted = writer.push(std::move(first));
        check(accepted, "the writer accepts a snapshot at the byte limit");
        if (accepted) {
            started.wait();
            // new semantics (disk-first fix): the RUNNING write does not count against the byte
            // budget, so second (equal to the budget) still queues; a QUEUED snapshot counts, so
            // third (another budget-sized one) is refused, and fourth cannot fit while second waits
            SpillSnapshot third = conv(5000), fourth = conv(5000);
            const bool second_ok = writer.push(std::move(second));
            check(second_ok && !third.tokens.empty() && !writer.push(std::move(third)) && !third.tokens.empty() &&
                      !writer.can_accept(fourth.bytes()),
                  "in flight does not block admission; queued bytes do");
            if (second_ok) second = SpillSnapshot{};   // writer owns it now: keep the scope honest
        }
        finish.set_value();
        writer.stop_and_drain();
    }
    std::printf("conversation_spill_test\n");
    const SpillFingerprint fp = fp_of("model-A\nkv=int8\nengine=1\n");

    {   // 1. the round trip and the corruption checks
        const auto dir = test_dir("roundtrip");
        wipe(dir);
        ConversationSpill tier;
        std::string err;
        check(tier.open(dir, "t", fp, 1u << 30, 0, err) == 0, "an empty tier opens");
        SpillSnapshot a = conv(5000);
        a.imgs = {{2500, 42}};
        a.kv.fill((64u << 20) + 37, 0xA5);   // aligned transfer and an unaligned tail
        uint64_t serial = 0;
        check(tier.put(a, &serial, err) && serial != 0, "a conversation is written");
        const auto file = dir / ("t-" + std::to_string(serial) + ".spill");
        check(std::filesystem::exists(file), "its file is there");
        {
            SpillSnapshot verified;
            uint64_t bytes = 0;
            check(tier.read(serial, verified, &bytes, err) && verified.kv == a.kv,
                  "a large K/V image with an unaligned tail round-trips");
        }
        // Damage the trailer while retaining the overall file size. The initial
        // index scan lists the entry and the full restore discards it.
        {
            std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
            f.seekg(-1, std::ios::end);
            const int byte = f.get();
            f.seekp(-1, std::ios::end);
            f.put(static_cast<char>(byte ^ 0x5A));
        }
        SpillSnapshot back;
        uint64_t rb = 0;
        ConversationSpill re;
        check(re.open(dir, "t", fp, 1u << 30, 0, err) == 1,
              "a reopen still lists it: the open check is bounded to the header and the token region");
        uint64_t s2 = 0;
        check(re.put(conv(3000), &s2, err), "another conversation is written beside it");
        const uint64_t dead = re.best_serial(prompt(5050), {{2500, 42}});
        check(dead == serial && !re.take(dead, back, &rb, err) && err == "snapshot: the stream checksum fails",
              "and reading the corrupted one back fails the trailer check: the entry is dropped");
        check(!std::filesystem::exists(file) && re.size() == 1, "the corrupted file is gone, the good one stays");

        // an interrupted write: a temp file (no index line, no complete entry) is removed at open
        wipe(dir);
        {
            std::ofstream f(dir / "t-999.spill.tmp", std::ios::binary);
            f.write("junk", 4);
        }
        ConversationSpill re2;
        check(re2.open(dir, "t", fp, 1u << 30, 0, err) == 0, "a tier with only a temp file opens empty");
        check(!std::filesystem::exists(dir / "t-999.spill.tmp"), "and the interrupted write is removed at open");

        // A truncated committed file is rejected by the size check during restart.
        SpillSnapshot t3 = conv(4000);
        uint64_t s3 = 0;
        check(re2.put(t3, &s3, err), "a third conversation is written");
        {
            const auto f3 = dir / ("t-" + std::to_string(s3) + ".spill");
            const auto sz = std::filesystem::file_size(f3);
            std::error_code rec;
            std::filesystem::resize_file(f3, (uint64_t) (sz / 2), rec);   // an interrupted write, as if the process
                                                                          // died
        }
        ConversationSpill re3;
        check(re3.open(dir, "t", fp, 1u << 30, 0, err) == 0 && re3.invalidations() == 1,
              "a truncated file is rejected at open");
        check(!std::filesystem::exists(dir / ("t-" + std::to_string(s3) + ".spill")), "the half file is removed");
        wipe(dir);
    }

    {   // 2. the fingerprint: another model, KV or engine rejects everything
        const auto dir = test_dir("fingerprint");
        wipe(dir);
        ConversationSpill tier;
        std::string err;
        tier.open(dir, "t", fp, 1u << 30, 0, err);
        uint64_t serial = 0;
        SpillSnapshot a = conv(5000);
        check(tier.put(a, &serial, err), "written under fingerprint A");
        ConversationSpill other;
        check(other.open(dir, "t", fp_of("model-B kv=int8 engine=1"), 1u << 30, 0, err) == 0 &&
                  other.invalidations() >= 1,
              "fingerprint B (another model) lists nothing and rejects the file");
        check(!std::filesystem::exists(dir / ("t-" + std::to_string(serial) + ".spill")),
              "and the dead entry's file is removed");
        wipe(dir);
    }

    {   // 3. the index and matching: exact prefixes only, across a restart
        const auto dir = test_dir("index");
        wipe(dir);
        ConversationSpill tier;
        std::string err;
        tier.open(dir, "t", fp, 1u << 30, 0, err);
        SpillSnapshot a = conv(6000);
        uint64_t sa = 0, sb = 0;
        check(tier.put(a, &sa, err), "the first conversation is written");
        SpillSnapshot b = conv_b(7000);
        b.imgs = {{1500, 77}};
        check(tier.put(b, &sb, err), "the second with its image is written");
        check(tier.best(prompt(6100), {}) == 6000, "a longer prompt matches the first whole (at its checkpoint)");
        check(tier.size() == 2 && tier.conversations() == 2,
              "two files, two conversations: unrelated token prefixes are not grouped");
        check(tier.best_serial(prompt(6100), {}) == sa, "and names it");
        check(tier.best(prompt_b(7100), {{1500, 77}}) == 7000, "the second with its image");
        check(tier.best(prompt_b(7100), {{1500, 78}}) == 1000, "a changed image clamps the match before it");
        std::vector<int64_t> edited = prompt(6100);
        edited[3500] = 999;
        check(tier.best(edited, {}) == 3000, "an edit matches only up to the checkpoint before it");
        check(tier.best(prompt(500), {}) == -1, "a short unrelated prompt matches nothing");

        // restart: the index lists both, the stubs match, a take reads the ids back exactly
        ConversationSpill re;
        check(re.open(dir, "t", fp, 1u << 30, 0, err) == 2, "after a restart both conversations are listed");
        check(re.best(prompt(6100), {}) == 6000, "and match by their token ids");
        SpillSnapshot back;
        uint64_t rb = 0;
        std::vector<int64_t> ids = prompt(6050);
        const uint64_t hit = re.best_serial(ids, {});
        const bool got = hit != 0 && re.take(hit, back, &rb, err);
        if (!got) std::printf("       (take: %s)\n", err.c_str());
        check(got && same(back, a), "the restored conversation carries the exact ids, image keys, K/V copy and chain");
        // a listed entry whose file vanishes: the next open drops the line
        std::error_code ec;
        const uint64_t gone = re.best_serial(prompt_b(7100), {{1500, 77}});
        check(gone != 0 && re.enabled(), "the second entry is still listed");
        std::filesystem::remove(dir / ("t-" + std::to_string(gone) + ".spill"), ec);
        ConversationSpill re2;
        check(re2.open(dir, "t", fp, 1u << 30, 0, err) == 0 && re2.invalidations() >= 1,
              "an index line naming a missing file is dropped at open");
        wipe(dir);
    }

    {   // 4. budgets and the cost rule
        const auto dir = test_dir("budget");
        wipe(dir);
        ConversationSpill tier;
        std::string err;
        tier.open(dir, "t", fp, 1u << 30, 0, err);
        uint64_t s1 = 0, s2 = 0;
        int write_notices = 0;
        auto announce = [&] { ++write_notices; };
        check(tier.put(conv(5000), &s1, err, announce) && write_notices == 1, "the first fits and announces its write");
        check(tier.put(conv(5000), nullptr, err, announce) && write_notices == 1,
              "reusing an identical snapshot does not announce a write");
        const uint64_t one = tier.bytes();
        tier.close();
        tier.open(dir, "t", fp, one * 3 / 2, 0, err);   // room for one and a half
        check(tier.put(conv_b(5010), &s2, err) && tier.size() == 1, "the second evicts the least recently used");
        check(!std::filesystem::exists(dir / ("t-" + std::to_string(s1) + ".spill")), "and its file with it");
        uint64_t s3 = 0;
        check(!tier.put(conv_b(50000), &s3, err) && s3 == 0, "a snapshot larger than the whole tier is refused");
        check(tier.size() == 1, "and nothing of the refusal is left");

        tier.close();
        check(tier.open(dir, "t", fp, one * 3 / 2, UINT64_MAX, err) == 1,
              "existing snapshots remain readable below the reserve");
        check(tier.cap() == tier.bytes(), "the startup cap admits no growth below the reserve");
        check(!tier.put(conv_b(5020), nullptr, err, announce) && write_notices == 1 && tier.size() == 1 &&
                  tier.evictions() == 1,
              "an impossible free-space reserve refuses the write without evicting the existing snapshot");
        SpillSnapshot persistent;
        check(tier.read(s2, persistent, nullptr, err) && tier.size() == 1,
              "priming reads the snapshot while retaining its disk copy");
        tier.close();
        check(tier.open(dir, "t", fp, one * 3 / 2, 0, err) == 1 && tier.read(s2, persistent, nullptr, err),
              "the retained snapshot survives another restart");

        // A failed index commit must leave the previous index and snapshot usable on restart.
        check(std::filesystem::create_directory(dir / "index.txt.tmp"), "block the temporary index path");
        tier.close();
        check(tier.open(dir, "t", fp, 1u << 30, 0, err) == 1, "the last commit is still readable");
        check(!tier.put(conv_b(5030), nullptr, err) && tier.size() == 1,
              "a failed index commit rolls back the newly written snapshot");
        tier.close();
        check(tier.open(dir, "t", fp, 1u << 30, 0, err) == 1 && tier.read(s2, persistent, nullptr, err),
              "the previous snapshot survives a failed index commit");

        const auto empty = test_dir("startup-reserve");
        wipe(empty);
        ConversationSpill full;
        check(full.open(empty, "t", fp, 1u << 30, UINT64_MAX, err) == 0 && full.cap() == 0 && !full.enabled(),
              "an empty tier with no startup headroom stays off");
        wipe(empty);

        SpillCost cost;   // defaults: 2000 tok/s prompts, 1 GB/s each way
        check(cost.worth(1000, 20ull << 20), "a 1000-token conversation at 20 MiB is worth more than the round trip");
        check(!cost.worth(1000, 400ull << 20),
              "but one whose fixed state dwarfs its prompt is skipped: 0.5 s against 1 s");
        check(cost.worth(300000, 10ull << 30),
              "a 300K conversation at 10 GiB is worth the disk: minutes against seconds");
        cost.saw_prompt(10000, 1000.0);   // 10 tok/ms measured: a fast card, and the blend moves
        check(cost.reread_tokens_per_ms > 2.0 && cost.reread_tokens_per_ms <= 4.5,
              "the cost rule learns the engine's speed (blended, fixed-cost passes ignored)");
        cost.saw_prompt(100, 10000.0);   // under kMinTokens: a request's fixed costs never move it
        check(cost.reread_tokens_per_ms <= 4.5, "and short passes do not move it");
        wipe(dir);
    }

    {   // 5. idle expiry: first save starts the timer, reuse resets it, priming does not, expiry retires the file
        const auto dir = test_dir("idle-expiry");
        wipe(dir);
        const uint64_t hour = 3600;
        const uint64_t now = lamina::core::now_epoch();
        ConversationSpill tier;
        std::string err;
        tier.open(dir, "t", fp, 1u << 30, 0, err, hour);
        uint64_t s1 = 0, s2 = 0;
        check(tier.put(conv(5000), &s1, err) && tier.put(conv_b(6000), &s2, err), "two conversations are saved");
        {
            const auto e = tier.entries();
            const auto fresh = [&](uint64_t s) {
                for (const auto& x : e)
                    if (x.serial == s) return x.idle_at >= now - 2 && x.idle_at <= now + 5;
                return false;
            };
            check(fresh(s1) && fresh(s2), "each one's idle timer starts at its first save");
        }
        // the timer persists across a restart: wind one back past its expiry and the next open retires it
        check(set_index_idle(dir, s1, now - 90 * hour), "one snapshot's timer is wound back 90 h in the index");
        tier.close();
        ConversationSpill aged;
        check(aged.open(dir, "t", fp, 1u << 30, 0, err, 100 * hour) == 1 && aged.expirations() == 1,
              "a 90 h old timer goes at open even under a 100 h expiry: it passed its save-time rule already");
        check(!std::filesystem::exists(dir / ("t-" + std::to_string(s1) + ".spill")),
              "the expired snapshot's file goes with it");
        check(aged.best(prompt_b(6100), {}) == 6000 && aged.best_serial(prompt_b(6100), {}) == s2,
              "the fresh one still matches");
        // the timer mid-session: wind it back 50 min (inside its 1 h save-time expiry), reopen under 100 h,
        // then let it cross the expiry while listed: the request that meets it drops it and its file
        check(set_index_idle(dir, s2, now - 50 * 60), "the other timer is wound back 50 min");
        aged.close();
        ConversationSpill mid;
        check(mid.open(dir, "t", fp, 1u << 30, 0, err, 100 * hour) == 1 && mid.idle_at(s2) == now - 50 * 60 &&
                  mid.entry_idle_expiry(s2) == hour,
              "a reopen reads the persisted timer and the expiry in force at its last reset");
        check(!mid.expired(s2) && mid.best(prompt_b(6100), {}) == 6000,
              "50 min old: inside its 1 h save-time expiry, it still matches");
        // the runtime retirement: reopen with the timer short of crossing, wait it out, and the request that
        // meets the entry drops it - the same sequence a long-running server lives through.  The margin is
        // seconds wide, not one: the crossing must not depend on how loaded the machine is.
        const uint64_t near = lamina::core::now_epoch();
        check(set_index_idle(dir, s2, near - 3580), "the timer sits twenty seconds short of its 1 h expiry");
        mid.close();
        ConversationSpill crossing;
        check(crossing.open(dir, "t", fp, 1u << 30, 0, err, 100 * hour) == 1 && !crossing.expired(s2),
              "a hair inside the expiry at open: listed, matching, alive");
        std::this_thread::sleep_for(std::chrono::seconds(25));
        SpillSnapshot snap;
        uint64_t rb = 0;
        check(crossing.read(s2, snap, &rb, err) == false && crossing.expirations() == 1 && crossing.size() == 0,
              "the request that meets the crossed entry gets a miss, and entry and file drop");
        check(!std::filesystem::exists(dir / ("t-" + std::to_string(s2) + ".spill")),
              "its file is removed on the spot");
        // a reuse resets the timer, under the expiry now in force
        uint64_t sr = 0;
        ConversationSpill met;
        met.open(dir, "t", fp, 1u << 30, 0, err, 100 * hour);
        check(met.put(conv_c(8000), &sr, err) && set_index_idle(dir, sr, now - 99 * hour) &&
                  met.drop_if_expired(sr) == false && met.expired(sr) == false,
              "a fresh save wound back 99 h sits inside the 100 h expiry: no drop, no miss");
        met.touch(sr);   // a user request reused the conversation (the disk-restore path ends here)
        check(!met.expired(sr) && met.idle_at(sr) >= now && met.entry_idle_expiry(sr) == 100 * hour &&
                  met.best(prompt_c(8100), {}) == 8000,
              "the reuse resets the timer under the expiry now in force, and the entry still matches");
        // priming reads without touching: an old timer stays old
        uint64_t s3 = 0;
        check(met.put(conv_b(7000), &s3, err), "a third conversation is saved (100 h expiry in force)");
        check(set_index_idle(dir, s3, now - 99 * hour), "its timer is wound back 99 h: inside 100 h");
        check(set_index_idle(dir, sr, now - 101 * hour), "and the reuse-reset one back past 100 h");
        met.close();
        ConversationSpill p2;
        check(p2.open(dir, "t", fp, 1u << 30, 0, err, 100 * hour) == 1 && p2.expirations() == 1 &&
                  p2.best(prompt_b(7100), {}) == 7000,
              "the open retires the 101 h old entry; the 99 h one lists and matches");
        SpillSnapshot s3snap;
        check(p2.read(s3, s3snap, nullptr, err) && p2.idle_at(s3) == now - 99 * hour && p2.expired(s3) == false,
              "priming's read leaves the 99 h old timer alone: not expired, not refreshed");
        p2.touch(s3);
        check(p2.idle_at(s3) >= now, "a request's reuse does refresh it");
        // LRU eviction is untouched by expiry: the least recently USED goes first for space, and an entry
        // the new save covers is the natural pick - but the eviction, not the subsumption, is what pays
        SpillSnapshot b1 = conv_c(4000);
        uint64_t slru = 0;
        check(p2.put(b1, &slru, err) && p2.size() == 2, "two entries in the LRU tier");
        p2.touch(s3);   // s3 becomes the most recently used; slru the least
        const uint64_t two = p2.bytes();
        p2.close();
        uint64_t s4 = 0;
        SpillSnapshot b2 = conv_c(4100);   // longer, same conversation: it covers slru
        const uint64_t need = ConversationSpill::snap_bytes(b2);
        ConversationSpill lru2;
        check(lru2.open(dir, "t", fp, two + need / 2, 0, err, 0) == 2,
              "a tier with room for one more of these, barely: expiry off");
        const bool put_ok = lru2.put(b2, &s4, err);
        check(put_ok, "the new save fits after one eviction");
        check(lru2.size() == 2, "two entries afterwards: slru went, s3 and the cover stay");
        check(lru2.expirations() == 0 && lru2.evictions() == 1,
              "slru left by LRU eviction, counted as such: subsumption did not paper over it");
        check(lru2.best_serial(prompt_b(7100), {}) == s3, "the most recently used survived, and still matches");
        check(!std::filesystem::exists(dir / ("t-" + std::to_string(slru) + ".spill")),
              "the least recently used's file went: LRU ordering, untouched by the idle timers");
        // a routine re-save of an unchanged conversation dedups and leaves the idle timer alone
        const uint64_t idle_before = lru2.idle_at(s4);
        uint64_t s4_again = 0;
        bool wrote_again = true;   // ask the tier, do not assume: the flag is what the shutdown line reads
        check(lru2.put(b2, &s4_again, err, {}, &wrote_again) && s4_again == s4 && lru2.size() == 2 &&
                  lru2.idle_at(s4) == idle_before && !wrote_again,
              "re-saving an unchanged snapshot dedups: no file written, its timer left alone");
        // and the flag is true for a save that does write: check both sides or the test cannot tell them apart.
        // The snapshot diverges in the middle rather than growing at the end: an extension would subsume s4 and
        // retire it, and the idle_at(s4) check above would then be reading a dead entry
        {
            uint64_t fresh = 0;
            bool wrote_fresh = false;
            SpillSnapshot other = conv_c(4100);        // b2's content rebuilt (the snapshot owns its K/V: no copy)
            other.tokens[b2.tokens.size() / 2] = -7;   // same length, different ids: neither covers the other
            check(lru2.put(other, &fresh, err, {}, &wrote_fresh) && wrote_fresh && fresh != s4,
                  "a changed snapshot writes a file, and the flag says so");
        }
        {
            const auto g = test_dir("latest-chat");
            wipe(g);
            ConversationSpill tier;
            tier.open(g, "t", fp, 1u << 30, 0, err, 0);
            SpillSnapshot older = conv(5000), other = conv(5000), latest = conv(6000);
            older.chat.assign(64, 'a');
            other.chat.assign(64, 'b');
            latest.chat = older.chat;
            older.revision = other.revision = 1;
            latest.revision = 2;
            latest.tokens[100] += 1;
            uint64_t previous = 0, distinct = 0, current = 0;
            check(tier.put(older, &previous, err) && tier.put(other, &distinct, err) && tier.size() == 2,
                  "distinct chat IDs have distinct files even with identical tokens");
            lamina::core::Seq exact;
            exact.tokens = older.tokens;
            exact.imgs = older.imgs;
            exact.kv_cells = older.kv_cells;
            exact.kv_bytes = older.kv.size();
            for (const int64_t pos : older.ckpt_pos) exact.ckpts.push_back({pos, nullptr});
            check(tier.has_snapshot(exact), "an exact committed copy can be released from RAM");
            exact.tokens[10] += 1;   // a changed token id: not the committed state any more
            check(!tier.has_snapshot(exact), "a dirty RAM copy is not covered by the committed snapshot");
            const auto cap =
                tier.bytes() + ConversationSpill::snap_bytes(latest) - ConversationSpill::snap_bytes(older) + 256;
            tier.close();
            tier.open(g, "t", fp, cap, 0, err, 0);
            // no chat_name given: the file is named by the hash's first 8 hex chars
            const auto stable = g / ("t-" + older.chat.substr(0, 8) + ".spill");
            check(tier.put(latest, &current, err) && current != previous && tier.size() == 2 &&
                      std::filesystem::exists(g / ("t-" + other.chat.substr(0, 8) + ".spill")) &&
                      std::filesystem::exists(stable) &&
                      !std::filesystem::exists(g / ("t-" + std::to_string(previous) + ".spill")),
                  "a rewritten tail replaces only its chat at the same filename, using the net disk budget");
            tier.close();
            auto pending = stable;
            pending += "." + std::to_string(current) + ".pending";
            std::filesystem::rename(stable, pending);
            tier.open(g, "t", fp, 1u << 30, 0, err, 0);
            check(std::filesystem::exists(stable) && !std::filesystem::exists(pending),
                  "reopening completes a committed snapshot's pending rename");
            uint64_t stale = 0;
            SpillSnapshot restored;
            check(tier.read(current, restored, nullptr, err) && restored.chat == latest.chat &&
                      restored.revision == latest.revision && tier.put(older, &stale, err) && stale == current &&
                      tier.size() == 2,
                  "chat identity survives reopen and a stale save cannot roll back the latest version");
            latest.revision = 3;
            latest.ckpts.clear();
            check(!tier.put(latest, nullptr, err) && tier.read(current, restored, nullptr, err),
                  "a refused replacement keeps the previous snapshot readable");
        }
        {
            // 5a2. the writer rejects a non-ascending chain: the reader would refuse such a file, so
            // writing it would fill the tier with snapshots that can never be restored (the production
            // failure of 2026-11-27: a live capture pushed its end checkpoint first)
            const auto g = test_dir("chain-order");
            wipe(g);
            ConversationSpill tier;
            tier.open(g, "t", fp, 1u << 30, 0, err, 0);
            SpillSnapshot bad = conv(5000, 64);
            std::swap(bad.ckpt_pos[0], bad.ckpt_pos[1]);   // positions no longer strictly ascending
            check(!tier.put(bad, nullptr, err), "a non-ascending chain is refused at the writer");
            SpillSnapshot dup = conv(5000, 64);
            dup.ckpt_pos[1] = dup.ckpt_pos[0];   // a repeated position is not strictly ascending
            dup.ckpts[1] = dup.ckpts[0];
            check(!tier.put(dup, nullptr, err), "a duplicated checkpoint position is refused too");
            SpillSnapshot good = conv(5000, 64);
            uint64_t gs = 0;
            check(tier.put(good, &gs, err) && gs != 0,
                  "an ascending chain still saves (the check is not overly strict)");
            check(tier.size() == 1, "only the valid snapshot is listed");
        }
        {
            // 5b. filename naming: conv-<id>-<hash8>.spill, sanitized id, capped; collisions fall back to
            // the full hash; an old full-hash name is renamed when its chat is next rewritten
            const auto g = test_dir("naming");
            wipe(g);
            ConversationSpill tier;
            tier.open(g, "t", fp, 1u << 30, 0, err, 0);
            SpillSnapshot a = conv(5000, 64), b = conv(6000, 64);   // small ckpt buffers: this block is about names
            a.chat.assign(64, 'd');
            a.revision = 1;
            a.chat_name = "d3174ac0 e1/ac!";   // unsafe chars -> '-'
            b.chat = std::string(63, 'e') + 'f';
            b.revision = 1;
            b.chat_name = std::string(80, 'x');
            check(tier.put(a, nullptr, err), "named chat a saves");
            check(tier.put(b, nullptr, err), "named chat b saves");
            // the id's own trailing '-' stays: the separator adds a second dash before the hash tail
            check(std::filesystem::exists(g / ("t-d3174ac0-e1-ac--" + a.chat.substr(0, 8) + ".spill")),
                  "the id is sanitized into the filename: t-<id>-<hash8>.spill");
            check(std::filesystem::exists(g / ("t-" + std::string(64, 'x') + "-" + b.chat.substr(0, 8) + ".spill")),
                  "a client id longer than 64 chars is capped in the filename");
            SpillSnapshot c = conv(7000, 64);
            c.chat = std::string(56, 'd') + "00000000";   // shares a.chat's first 8 hex (all 'd')
            c.revision = 1;
            c.chat_name = "collider";
            check(tier.put(c, nullptr, err) &&
                      std::filesystem::exists(g / ("t-collider-" + c.chat.substr(0, 8) + ".spill")) && tier.size() == 3,
                  "a named chat's filename carries its own name even when its hash8 prefix matches another's");
            SpillSnapshot n1 = conv(9000, 64), n2 = conv(9100, 64);
            n1.chat = std::string(8, 'a') + std::string(56, '1');
            n1.revision = 1;   // both nameless, same hash8
            n2.chat = std::string(8, 'a') + std::string(56, '2');
            n2.revision = 1;
            check(tier.put(n1, nullptr, err) && tier.put(n2, nullptr, err) &&
                      std::filesystem::exists(g / ("t-" + n1.chat.substr(0, 8) + ".spill")) &&
                      std::filesystem::exists(g / ("t-" + n2.chat + ".spill")) && tier.size() == 5,
                  "two nameless chats with a colliding hash8: the second falls back to its full-hash name");
            SpillSnapshot a2 = conv(5100, 64);
            a2.chat = a.chat;
            a2.revision = 2;
            a2.chat_name = a.chat_name;
            const size_t before_rewrite = tier.size();
            check(tier.put(a2, nullptr, err) && tier.size() == before_rewrite &&
                      std::filesystem::exists(g / ("t-d3174ac0-e1-ac--" + a2.chat.substr(0, 8) + ".spill")),
                  "a rewritten named chat replaces its file in place: same name, one entry, no orphan left");
            tier.close();
            tier.open(g, "t", fp, 1u << 30, 0, err, 0);
            check(tier.size() == 5, "short-named entries, the collision fallback included, reopen cleanly");
            bool named_back = false;
            for (const auto& x : tier.entries())
                if (x.chat_name == "d3174ac0-e1-ac-") named_back = true;
            check(named_back, "the client id round-trips through the index line");
            SpillSnapshot legacy = conv(8000, 64);
            legacy.chat.assign(64, 'f');
            legacy.revision = 1;   // no chat_name: hash8 alone names it
            uint64_t ls = 0;
            // legacy.chat is 64 'f's: its hash8 "ffffffff" collides with nothing in this directory, so the
            // nameless chat takes the short name
            check(tier.put(legacy, &ls, err) &&
                      std::filesystem::exists(g / ("t-" + legacy.chat.substr(0, 8) + ".spill")),
                  "an identified chat without a client id gets conv-<hash8>.spill");
        }
        {
            const auto g = test_dir("adopt-legacy");
            wipe(g);
            ConversationSpill adopted;
            adopted.open(g, "t", fp, 1u << 30, 0, err, 0);
            auto legacy = conv(5000);
            uint64_t old_serial = 0;
            check(adopted.put(legacy, &old_serial, err), "legacy snapshot saved before chat IDs");
            auto current = conv(5010);
            current.chat.assign(64, 'c');
            current.revision = 1;
            current.previous_serial = old_serial;
            check(adopted.put(current, nullptr, err) && adopted.size() == 1 &&
                      !std::filesystem::exists(g / ("t-" + std::to_string(old_serial) + ".spill")),
                  "the first identified save replaces the nearly identical legacy snapshot it resumed");
        }
        // 6. subsumption: a conversation saved again as it grew retires the older generation it covers
        {
            const auto g = test_dir("subsume");
            wipe(g);
            ConversationSpill tier;
            tier.open(g, "t", fp, 1u << 30, 0, err, 0);
            uint64_t sa = 0, sb = 0;
            check(tier.put(conv(5000), &sa, err) && tier.put(conv(6000), &sb, err) && tier.size() == 1,
                  "the 6000-cell save covers the 5000-cell one (prefix, images, checkpoints): one entry");
            check(!std::filesystem::exists(g / ("t-" + std::to_string(sa) + ".spill")),
                  "the covered generation's file is gone");
            check(tier.best(prompt(5100), {}) == 5000 && tier.best_serial(prompt(5100), {}) == sb,
                  "a prompt ending inside the old range still restores, from the newer snapshot");
            // a chain the older generation holds and the newer one thinned away: both stay
            SpillSnapshot thinned = conv(7000);
            thinned.ckpt_pos.clear();
            thinned.ckpts.clear();
            for (int64_t p : {1000ll, 3000ll, 5000ll, 7000ll}) {   // holds 3000: no later save here will
                thinned.ckpt_pos.push_back(p);
                thinned.ckpts.push_back(std::vector<uint8_t>(kCkpt, 3));
            }
            uint64_t sc = 0;
            check(tier.put(thinned, &sc, err) && tier.size() == 2,
                  "the thinned chain lacks 2000/4000/6000, so the 6000 generation stays: both kept");
            check(tier.conversations() == 1,
                  "but the dashboard says one: two files, one conversation, grouped by the token prefix");
            const std::vector<int64_t> thinned_3500(thinned.tokens.begin(), thinned.tokens.begin() + 3500);
            check(tier.best(thinned.tokens, {}) == 6000 && tier.best_serial(thinned.tokens, {}) == sb,
                  "its own prompt restores at 6000: the 6000-generation ends there, and the rule caps\n"
                  " a longer match at prompt_len-1 anyway");
            check(tier.best(thinned_3500, {}) == 3000 && tier.best_serial(thinned_3500, {}) == sc,
                  "a prompt diverging at 3500: both chains hold 3000, the newer (thinned) wins the tie");
            // equal length, different chains: neither covers the other, both stay
            SpillSnapshot full7 = conv(7000);
            uint64_t sf = 0;
            check(tier.put(full7, &sf, err) && tier.size() == 2 &&
                      std::filesystem::exists(g / ("t-" + std::to_string(sc) + ".spill")),
                  "equal length as thinned so thinned stays, but the 6000 generation is covered: two");
            check(tier.best(prompt(6500), {}) == 6000 && tier.best_serial(prompt(6500), {}) == sf,
                  "a prompt ending at 6500 takes the full chain's 6000 over thinned's 5000");
            // a checkpoint the newer save lacks keeps the older generation: odd covers thinned's chain
            // but misses 2000, which the full-chain 7000-cell generation holds
            SpillSnapshot odd = conv(9000);
            const uint64_t odd_ckpt = odd.ckpts.empty() ? kCkpt : odd.ckpts[0].size();   // conv()'s own size
            odd.ckpt_pos.clear();
            odd.ckpts.clear();
            for (int64_t p = 1000; p <= 9000; p += 1000) {
                if (p == 2000) continue;   // the gap the full-chain generation notices
                odd.ckpt_pos.push_back(p);
                odd.ckpts.push_back(std::vector<uint8_t>((size_t) odd_ckpt, 5));
            }
            uint64_t so = 0;
            const bool odd_ok = tier.put(odd, &so, err);
            check(odd_ok && tier.size() == 2 && !std::filesystem::exists(g / ("t-" + std::to_string(sc) + ".spill")) &&
                      std::filesystem::exists(g / ("t-" + std::to_string(sf) + ".spill")),
                  "the 9000-cell save covers the thinned one (its chain is a subset) but not the\n"
                  " full-chain 7000-cell one (2000 missing): that one stays");
            std::vector<int64_t> p8600 = prompt(8600);
            check(tier.best(p8600, {}) == 8000 && tier.best_serial(p8600, {}) == so,
                  "a prompt diverging at 8600 restores at the new one's 8000, past the older chains");
            check(tier.best(thinned_3500, {}) == 3000 && tier.best_serial(thinned_3500, {}) == so,
                  "at 3500 the new one wins the tie - it holds 3000 too; the retirement cost nothing");
            // images must match too
            SpillSnapshot with_img = conv_c(8000);
            with_img.imgs = {{1500, 77}};
            uint64_t sd = 0;
            check(tier.put(with_img, &sd, err) && tier.size() == 3,
                  "a longer save on other tokens, with an image: the old ones stay (different conversation)");
            SpillSnapshot same_img = conv_c(8500);
            same_img.imgs = {{1500, 77}};
            same_img.ckpt_pos.clear();
            same_img.ckpts.clear();
            for (int64_t p = 1000; p <= 8500; p += 1000) {
                same_img.ckpt_pos.push_back(p);
                same_img.ckpts.push_back(std::vector<uint8_t>(kCkpt, 9));
            }
            same_img.kv.fill(8500 * 10, 7);
            uint64_t se = 0;
            check(tier.put(same_img, &se, err) && tier.size() == 3,
                  "same images, longer tokens, chain a superset of the image save: it covers that one");
            check(tier.size() == 3 && tier.best(prompt_c(8100), {{1500, 77}}) == 8000 &&
                      tier.best_serial(prompt_c(8100), {{1500, 77}}) == se,
                  "the image generation went and the cover answers its prompt at 8000;\n"
                  " the full-chain 7000-cell one stays for its unique 2000 checkpoint");
            // the retirement survives a restart
            tier.close();
            ConversationSpill re;
            check(re.open(g, "t", fp, 1u << 30, 0, err, 0) == 3 &&
                      !std::filesystem::exists(g / ("t-" + std::to_string(sa) + ".spill")) &&
                      !std::filesystem::exists(g / ("t-" + std::to_string(sb) + ".spill")) &&
                      !std::filesystem::exists(g / ("t-" + std::to_string(sc) + ".spill")) &&
                      !std::filesystem::exists(g / ("t-" + std::to_string(sd) + ".spill")),
                  "a restart lists exactly the three covering generations: the count stays honest");
            wipe(g);
        }

        // a v1 index line (no idle columns): the file's own write time becomes its timer
        const auto old = test_dir("idle-v1");
        wipe(old);
        ConversationSpill v1;
        v1.open(old, "t", fp, 1u << 30, 0, err, hour);
        uint64_t sv = 0;
        check(v1.put(conv(4000), &sv, err), "a conversation is saved under v2");
        check(downgrade_index_line(old, sv), "the index line is rewritten in v1 form");
        v1.close();
        ConversationSpill mig;
        check(mig.open(old, "t", fp, 1u << 30, 0, err, hour) == 1 && mig.expirations() == 0,
              "a v1 line migrates: the file's write time starts its timer");
        {
            const auto e = mig.entries();
            const uint64_t here = lamina::core::now_epoch();   // not the section's `now`: the file was written
            for (const auto& x : e)                            // minutes of test time ago
                check(x.serial != sv || (x.idle_at >= here - 600 && x.idle_at <= here + 10),
                      "and the migrated timer is the file's own age");
        }
        wipe(dir);
        wipe(old);
    }

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
