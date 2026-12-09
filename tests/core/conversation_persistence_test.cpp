// tests/core/conversation_persistence_test.cpp - the persistent snapshot tier under the RAM park: park eviction
// writes a versioned snapshot, a later prompt restores it, a restart reads back what the destructor persisted,
// a foreign fingerprint rejects every entry, the capacity evicts least-recently-used first, and an unchanged
// snapshot is not rewritten.  A fake engine supplies the state hooks; no GPU model needed (CPU only).
#include "lamina/core/conversation_disk_policy.hpp"
#include "lamina/core/prompt_cache.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace lamina::core;

constexpr int64_t kCells = 2048;
constexpr int64_t kMid = kCells / 2;
constexpr uint64_t kKvPerCell = 64;
constexpr uint64_t kCkpt = 4096;
constexpr uint64_t kParkBudget = 160u << 10;   // one conversation (its K/V copy and chain, ~152 KiB) plus a
                                            // little: the next one evicts the oldest to the disk tier

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

SpillFingerprint fp_of(const std::string& s) {
    SpillFingerprint f;
    f.text = s;
    f.hash = SpillFingerprint::hash_text(s);
    return f;
}

ConversationDiskPolicy disk_first() {
    ConversationDiskPolicy p;
    int64_t park_mib = 0;
    bool prewarm = false;
    p.configure("disk-first", true, std::nullopt, park_mib, prewarm);
    return p;
}

/// A fake engine: the five state hooks over a byte vector standing in for the device's cells.
class Fake final : public SequenceCache {
public:
    Fake(uint64_t park_budget, int sessions = 1, int64_t min_tokens = 100)
        : SequenceCache(4, kCkpt, park_budget, 0, min_tokens, sessions) {}
    ~Fake() override { spill_stop(); }   // as PromptCache does: persist while the hooks still dispatch
    // the production order (serve_loop): the identity is set BEFORE begin(), so a test's set_identity->begin
    // sequence matches what the engine does per request.  The stop keeps the tier's entries readable after it
    // (the tests read spill_entries() post-stop; SequenceCache::spill_stop closes the tier, which would hide them)
    void spill_stop(const std::function<void(size_t total)>& before_write = {},
                    const std::function<void(size_t, size_t, bool)>& on_saved = {}) override {
        if (writer_) {
            writer_->stop_and_drain();
            writer_.reset();
        }
        persist_on_stop(before_write, on_saved);
    }
    std::vector<uint8_t> device;
    int loads = 0;

protected:
    bool state_save(int64_t pos, void* host, bool filled) override {
        if (filled) return true;
        auto* b = static_cast<uint8_t*>(host);
        for (uint64_t i = 0; i < ckpt_bytes(); ++i) b[(size_t) i] = (uint8_t) ((pos * 31 + i * 7) & 0xFF);
        return true;
    }
    bool state_load(int64_t pos, const void* host) override {
        const auto* b = static_cast<const uint8_t*>(host);
        for (uint64_t i = 0; i < ckpt_bytes(); ++i)
            if (b[(size_t) i] != (uint8_t) ((pos * 31 + i * 7) & 0xFF)) return false;
        ++loads;
        return true;
    }
    void state_zero() override {}
    uint64_t kv_bytes(int64_t cells) const override { return (uint64_t) cells * kKvPerCell; }
    bool kv_copy(int64_t cells, int64_t, uint8_t* host, bool to_host) override {
        device.resize((size_t) cells * kKvPerCell);
        if (to_host) std::memcpy(host, device.data(), (size_t) cells * kKvPerCell);
        else std::memcpy(device.data(), host, (size_t) cells * kKvPerCell);
        return true;
    }
};

std::vector<int64_t> conv(int64_t seed) {
    std::vector<int64_t> ids;
    for (int64_t i = 0; i < kCells; ++i) ids.push_back(seed + i % 13);
    return ids;
}

/// A conversation's identity, as the engine sets it before begin(): a stable 64-hex chat hash, the client's id
/// for the file's readable part, and the prompt's expected cell count (put()'s completeness rule).
void identify(Fake& c, char tag) { c.set_identity(std::string(64, tag), std::string(1, tag) + "-chat", kCells - 1); }

void feed(Fake& c, const std::vector<int64_t>& ids) {
    c.set(0, ids.data(), kMid);
    c.checkpoint(kMid);
    c.set(kMid, ids.data() + kMid, kCells - kMid);
    c.checkpoint(kCells);
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "lamina_persistence_test";
    std::error_code ec;
    fs::remove_all(dir, ec);

    // 1. park eviction writes the snapshot; a later prompt restores it from disk
    {
        Fake c(kParkBudget);
        c.disk_policy = disk_first();
        c.spill_fp = fp_of("model-A\nkv=fake\n");
        c.spill_dir = dir.string();
        c.spill_cap = 1u << 30;
        check(c.spill_open() == 0, "the tier starts empty");

        const auto a = conv(100);
        identify(c, 'a');
        check(c.begin(a, {}) == 0, "conversation A starts fresh");
        feed(c, a);
        const auto b = conv(200);
        identify(c, 'b');
        check(c.begin(b, {}) == 0, "conversation B starts fresh (A parks in RAM)");
        feed(c, b);
        const auto ids_c = conv(300);
        identify(c, 'c');
        check(c.begin(ids_c, {}) == 0, "conversation C starts fresh (A evicted from RAM)");
        feed(c, ids_c);
        bool landed = false;
        for (int i = 0; i < 200 && !landed; ++i) {
            landed = c.spilled() > 0;
            if (!landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(landed, "the evicted conversation reached the disk tier");

        // a new prompt continuing A restores from disk: the mid checkpoint is reusable
        identify(c, 'a');
        const int64_t reuse = c.begin(a, {});
        check(reuse == kMid, "the prompt restored A from its disk snapshot");
        check(c.disk_hits() == 1 && c.restored_tokens() == (uint64_t) kMid,
              "the restore is counted (disk_hits, restored_tokens)");
        check(c.restore_source() == 2, "the source state says the tier served it (disk)");
        const int64_t again = c.begin(a, {});
        check(again > 0 && c.restore_source() == 1, "a live continuation reports RAM as its source");
    }

    // 2. restart: the destructor persisted what the park held and the live conversation; a new cache reads it back
    {
        Fake c(kParkBudget);
        c.disk_policy = disk_first();
        c.spill_fp = fp_of("model-A\nkv=fake\n");
        c.spill_dir = dir.string();
        c.spill_cap = 1u << 30;
        check(c.spill_open() >= 1, "the restarted tier lists the snapshots left by the last process");

        const auto b = conv(200);
        identify(c, 'b');
        const int64_t reuse = c.begin(b, {});
        check(reuse == kMid, "after a restart, the evicted conversation resumes from disk");
        feed(c, b);
        // the live conversation D: never parked, saved by the destructor (shutdown persistence)
        const auto ids_d = conv(400);
        identify(c, 'd');
        check(c.begin(ids_d, {}) == 0, "conversation D starts fresh");
        feed(c, ids_d);
    }   // ~Fake: the writer drains and the live D persists
    {
        Fake c2(kParkBudget);
        c2.disk_policy = disk_first();
        c2.spill_fp = fp_of("model-A\nkv=fake\n");
        c2.spill_dir = dir.string();
        c2.spill_cap = 1u << 30;
        c2.spill_open();
        const auto ids_d = conv(400);
        identify(c2, 'd');
        const int64_t reuse = c2.begin(ids_d, {});
        check(reuse == kMid, "the shutdown-persisted live conversation resumes after the restart");
        feed(c2, ids_d);
    }
    {
        Fake c3(kParkBudget);
        c3.disk_policy = disk_first();
        c3.spill_fp = fp_of("model-A\nkv=fake\n");
        c3.spill_dir = dir.string();
        c3.spill_cap = 1u << 30;
        c3.spill_open();
        const uint64_t before = c3.spill_bytes();
        const auto ids_d = conv(400);
        identify(c3, 'd');
        // D's snapshot stands: the tier serves it again (0 would be a fresh start, the snapshot gone)
        const int64_t reuse = c3.begin(ids_d, {});
        check(reuse == kMid, "D again: its snapshot stands and serves the prompt");
        check(c3.disk_hits() >= 1, "D's resume came from the tier");
        feed(c3, ids_d);
        // the resumed D continues from its snapshot: the tier's usage does not double
        const uint64_t after = c3.spill_bytes();
        check(after <= before + (uint64_t) kCells * kKvPerCell + 2 * kCkpt + 65536,
              "the resumed D did not double the tier's usage");
    }
    {
        Fake c4(kParkBudget);
        c4.disk_policy = disk_first();
        c4.spill_fp = fp_of("model-A\nkv=fake\n");
        c4.spill_dir = dir.string();
        c4.spill_cap = 1u << 30;
        c4.spill_open();
        check(c4.spill_bytes() <= c4.spill_cap_bytes(), "the tier's bytes stay within its cap");
    }

    // 3. a foreign fingerprint: the entries are rejected at open, normal processing takes over
    {
        const fs::path refusal = fs::temp_directory_path() / "lamina_persistence_refusal";
        fs::remove_all(refusal, ec);
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-A\nkv=fake\n");
            c.spill_dir = refusal.string();
            c.spill_cap = 1u << 30;
            c.spill_open();
            const auto a = conv(100);
            identify(c, 'a');
            check(c.begin(a, {}) == 0, "A starts under the foreign tier");
            feed(c, a);
            const auto ids_c = conv(300);
            identify(c, 'c');
            check(c.begin(ids_c, {}) == 0, "C forces A out");
            feed(c, ids_c);
            for (int i = 0; i < 200 && c.spilled() == 0; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }   // ~Fake: A's snapshot persists under model-A
        Fake c2(kParkBudget);
        c2.disk_policy = disk_first();
        c2.spill_fp = fp_of("model-2b\nkv=fake\n");   // a different model
        c2.spill_dir = refusal.string();
        c2.spill_cap = 1u << 30;
        check(c2.spill_open() == 0, "a foreign fingerprint's tier lists nothing");
        check(c2.spill_invalidations() >= 1, "the foreign files are counted as rejected, not silently kept");
        const auto a = conv(100);
        identify(c2, 'a');
        check(c2.begin(a, {}) == 0, "the prompt reads normally: nothing was restored");
        check(c2.restore_source() == 0, "no restore is claimed");
        fs::remove_all(refusal, ec);
    }

    // 4. capacity: the least recently used entry leaves to fit a newer one
    {
        const fs::path capdir = fs::temp_directory_path() / "lamina_persistence_cap";
        fs::remove_all(capdir, ec);
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-cap\nkv=fake\n");
            c.spill_dir = capdir.string();
            c.spill_cap = (uint64_t) kCells * kKvPerCell * 3 / 2;   // about one and a half snapshots
            c.spill_open();
            const auto a = conv(100);
            identify(c, 'a');
            check(c.begin(a, {}) == 0, "A starts");
            feed(c, a);
            const auto b = conv(200);
            identify(c, 'b');
            check(c.begin(b, {}) == 0, "B starts (A parks)");
            feed(c, b);
            const auto ids_c = conv(300);
            identify(c, 'c');
            check(c.begin(ids_c, {}) == 0, "C starts (A evicted to the tier)");
            feed(c, ids_c);
            for (int i = 0; i < 200 && c.spilled() == 0; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            check(c.spilled() >= 1, "A's snapshot is on the tier");
            // D forces B out: the tier holds B now, and A - the least recently used - leaves to fit
            const auto ids_d = conv(400);
            identify(c, 'd');
            check(c.begin(ids_d, {}) == 0, "D starts (B evicted to the tier)");
            feed(c, ids_d);
            for (int i = 0; i < 200 && c.spilled() < 2; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            check(c.spill_evictions() >= 1, "the least recently used entry was evicted to fit the newer one");
            check(c.spill_bytes() <= c.spill_cap_bytes(), "the tier stays within its cap");
        }
        fs::remove_all(capdir, ec);
    }

    // 5. the identity churn regression: a conversation keyed by its canonical 8-character id keeps ONE snapshot
    // file, named by its id, across growing turns and restarts.  An earlier build derived the identity from the
    // token stream, so every turn (which grows the stream) re-keyed the snapshot and left a second file behind
    // under a new hash; the identity now derives from the stable id, so the same conversation's snapshot is
    // atomically replaced under the same file name, and an unchanged conversation is not rewritten at all.
    {
        const fs::path churn = fs::temp_directory_path() / "lamina_persistence_churn";
        fs::remove_all(churn, ec);
        const auto turn1 = conv(700);   // kCells tokens
        std::vector<int64_t> turn2 = turn1;
        for (int i = 0; i < 200; ++i) turn2.push_back(900 + i % 13);   // the conversation grew by 200 tokens
        std::string first_hash;
        uint64_t first_serial = 0;
        uint64_t after_serial = 0;   // the grown snapshot's serial, to prove the unchanged save rewrote nothing
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-churn\nkv=fake\n");
            c.spill_dir = churn.string();
            c.spill_cap = 1u << 30;
            c.spill_open();
            // the conversation, by its canonical id (what the server sends as lamina_conversation_id)
            c.set_identity("abcd1234", "abcd1234", kCells - 1);
            check(c.begin(turn1, {}) == 0, "the conversation starts");
            feed(c, turn1);
            c.spill_stop();   // the turn's snapshot persists when the cache saves
        }
        {
            // a restart of the same conversation: its one snapshot stands, named by the id
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-churn\nkv=fake\n");
            c.spill_dir = churn.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 1, "the restart lists the conversation's one snapshot");
            const auto before = c.spill_entries();
            check(before.size() == 1, "the first turn wrote exactly one snapshot");
            check(!before.empty() && before[0].chat_name == "abcd1234", "the entry carries the conversation's id");
            check(!before.empty() && before[0].chat.size() == 64, "the snapshot carries a 64-hex identity");
            check(!before.empty() && before[0].file_key == "abcd1234", "the file is named by the conversation's id");
            first_hash = before.empty() ? std::string() : before[0].chat;
            first_serial = before.empty() ? 0 : before[0].serial;
            // a grown turn: the conversation resumes from its snapshot, then its growth persists over the old
            // file - one snapshot, the same identity, the same file name
            c.set_identity("abcd1234", "abcd1234", kCells - 1);
            check(c.begin(turn2, {}) > 0, "the grown conversation continues from its snapshot");
            feed(c, turn2);
            c.set(kCells, turn2.data() + kCells, 200);   // the growth feed() does not cover
            c.checkpoint(kCells + 200);
            c.retire_live_ram_copies();
            const auto while_live = c.spill_entries();
            check(while_live.size() == 1 && while_live.front().serial == first_serial,
                  "restoring the chat to live KV leaves its disk snapshot in place");
            c.spill_stop();
        }
        {
            // a restart again: the grown snapshot stands alone under the same name, its identity unchanged
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-churn\nkv=fake\n");
            c.spill_dir = churn.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 1, "the second restart lists the conversation's snapshot");
            const auto after = c.spill_entries();
            check(after.size() == 1, "the grown turn replaced its snapshot, not added a second file");
            check(!after.empty() && after[0].chat == first_hash,
                  "the identity stands across the growth and the restart (no churn)");
            check(!after.empty() && after[0].serial != first_serial, "the standing snapshot is the grown one");
            check(!after.empty() && after[0].tokens.size() == (size_t) kCells + 200,
                  "the standing snapshot holds the grown stream");
            check(!after.empty() && after[0].file_key == "abcd1234", "the file name stands across generations");
            if (!after.empty()) after_serial = after[0].serial;
            check(fs::exists(churn / "conv-abcd1234.spill"), "the tier's file is conv-<id>.spill");
            int spill_files = 0;
            for (const auto& e : fs::directory_iterator(churn))
                if (e.path().extension() == ".spill") ++spill_files;
            check(spill_files == 1, "exactly one spill file stands for the conversation");
            // Stopping after restoring only a prefix must keep the full snapshot.
            c.set_identity("abcd1234", "abcd1234", (int64_t) turn2.size());
            check(c.begin(turn2, {}) > 0, "the conversation resumes again from its snapshot");
            c.spill_stop();   // the snapshot is already on disk; the tier closes with it
        }
        {
            // a final restart: the unchanged save neither added a snapshot nor rewrote the standing one
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-churn\nkv=fake\n");
            c.spill_dir = churn.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 1, "the unchanged conversation keeps its one snapshot");
            const auto again = c.spill_entries();
            check(!again.empty() && again[0].serial == after_serial && after_serial != 0,
                  "the unchanged snapshot is not rewritten");

            // Compaction can leave a shorter, different stream in the live session.
            const auto compacted = conv(12345);
            c.set_identity("abcd1234", "abcd1234", kCells);
            check(c.begin(compacted, {}) == 0, "the compacted conversation starts with different tokens");
            feed(c, compacted);
            bool wrote = false;
            c.spill_stop({}, [&](size_t, size_t, bool committed) { wrote = committed; });
            check(wrote, "shutdown writes the shorter live capture");
            check(c.spill_open() == 1, "the shutdown replacement keeps one snapshot for the conversation");
            const auto replaced = c.spill_entries();
            check(!replaced.empty() && replaced[0].tokens == compacted,
                  "reopening restores the captured stream rather than the longer disk generation");
        }
        fs::remove_all(churn, ec);
    }

    {
        const fs::path threshold = fs::temp_directory_path() / "lamina_persistence_threshold";
        fs::remove_all(threshold, ec);
        {
            Fake c(kParkBudget, 1, kCells);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-threshold\nkv=fake\n");
            c.spill_dir = threshold.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 0, "the threshold tier starts empty");

            const auto meets_limit = conv(1400);
            c.set_identity("limit001", "limit001", kCells);
            check(c.begin(meets_limit, {}) == 0, "the conversation at the limit starts");
            feed(c, meets_limit);

            auto below_limit = conv(1500);
            below_limit.pop_back();
            c.set_identity("limit002", "limit002", kCells - 1);
            check(c.begin(below_limit, {}) == 0, "the conversation below the limit starts");
            c.set(0, below_limit.data(), kCells - 1);
            c.checkpoint(kCells - 1);

            c.spill_stop();
            const auto entries = c.spill_entries();
            check(entries.size() == 1 && entries[0].chat_name == "limit001" && entries[0].tokens == meets_limit,
                  "shutdown persists the KV at the minimum and skips the live chat one token below");
        }
        fs::remove_all(threshold, ec);
    }

    // 6. the shutdown duplicate regression: one chat held twice at stop - its live session and a stale park copy
    // of the same chat - is saved and reported ONCE.  The tier's identity is the canonical id on either path, and
    // the park's retirement and covering rules key on that id too, so the older generation never coexists with
    // the live copy; even if one did, the shutdown's candidate dedup would report it once (the 2026-12-05 report
    // showed [35113e67] twice and "Saved 3" for two chats).
    {
        const fs::path dupdir = fs::temp_directory_path() / "lamina_persistence_dup";
        fs::remove_all(dupdir, ec);
        const auto turn1 = conv(800);
        std::vector<int64_t> turn2 = turn1;
        for (int i = 0; i < 300; ++i) turn2.push_back(1100 + i % 17);   // the conversation grew
        {
            // a park too small for a second whole copy: the chat is live in its session and the park's copy of
            // it survives only as the refusal path leaves it (the session keeps its chain) - the double hold
            Fake c(2 * (uint64_t) kCells * kKvPerCell + 2 * kCkpt + 4096);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-dup\nkv=fake\n");
            c.spill_dir = dupdir.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 0, "the duplicate-scenario tier starts empty");
            // the chat, by its canonical id: the first turn parks (its copy stays in the tight park), the second
            // resumes it grown and continues the session
            c.set_identity("dup12345", "dup12345", kCells - 1);
            check(c.begin(turn1, {}) == 0, "the conversation starts");
            feed(c, turn1);
            c.set_identity("dup12345", "dup12345", kCells - 1);
            check(c.begin(turn2, {}) > 0, "the grown conversation continues from its copy");
            feed(c, turn2);
            c.set(kCells, turn2.data() + kCells, 300);
            c.checkpoint(kCells + 300);
            // the shutdown save: whatever copies the chat holds, it is saved once and the tier keeps one file
            c.spill_stop();
        }
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-dup\nkv=fake\n");
            c.spill_dir = dupdir.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 1, "after the shutdown the tier lists exactly one conversation");
            const auto entries = c.spill_entries();
            check(entries.size() == 1, "one spill entry stands for the conversation");
            check(!entries.empty() && entries[0].chat_name == "dup12345", "the entry carries the conversation's id");
            int spill_files = 0;
            for (const auto& e : fs::directory_iterator(dupdir))
                if (e.path().extension() == ".spill") ++spill_files;
            check(spill_files == 1, "exactly one spill file stands for the conversation");
        }
        fs::remove_all(dupdir, ec);
    }

    // 7. the production-ordering regression (2026-12-05): the identity is set BEFORE begin() and a
    // conversationless request (a title's GEN) leaves the session's identity untouched.  The old order - begin()
    // first, set_identity() after - stamped every capture with the PREVIOUS request's identity, and the title's
    // conversationless GEN cleared it: one named chat's stream landed under a second, anonymous identity and the
    // tier forked it into two snapshots.  These checks run the requests in the engine's own order.
    {
        const fs::path fork = fs::temp_directory_path() / "lamina_persistence_fork";
        fs::remove_all(fork, ec);
        const auto turn1 = conv(900);
        std::vector<int64_t> turn2 = turn1;
        for (int i = 0; i < 200; ++i) turn2.push_back(1200 + i % 11);   // the conversation grew
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-fork\nkv=fake\n");
            c.spill_dir = fork.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 0, "the fork-scenario tier starts empty");
            // request 1: the named conversation's first turn (set_identity BEFORE begin, as serve_loop does)
            c.set_identity("fork0001", "fork0001", kCells - 1);
            check(c.begin(turn1, {}) == 0, "the conversation starts");
            feed(c, turn1);
            // request 2: a conversationless GEN (the title's fallback) - no identity at all
            c.set_identity("", "", 0);
            check(c.begin(turn1, {}) > 0, "the conversationless request continues the session");
            feed(c, turn1);
            // request 3: the named conversation again, grown - its identity must still be the one it started with
            c.set_identity("fork0001", "fork0001", kCells - 1);
            check(c.begin(turn2, {}) > 0, "the grown conversation continues under its own identity");
            feed(c, turn2);
            c.set(kCells, turn2.data() + kCells, 200);
            c.checkpoint(kCells + 200);
            c.spill_stop();   // the shutdown save: one named entry, nothing anonymous
        }
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-fork\nkv=fake\n");
            c.spill_dir = fork.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 1, "the restart lists exactly one conversation");
            const auto entries = c.spill_entries();
            check(entries.size() == 1, "one snapshot stands for the conversation");
            check(!entries.empty() && entries[0].chat_name == "fork0001",
                  "the snapshot carries the conversation's id (no anonymous fork)");
            check(!entries.empty() && entries[0].tokens.size() == (size_t) kCells + 200,
                  "the standing snapshot holds the grown stream");
            int spill_files = 0;
            for (const auto& e : fs::directory_iterator(fork))
                if (e.path().extension() == ".spill") ++spill_files;
            check(spill_files == 1, "exactly one spill file stands for the conversation");
        }
        // an unnamed conversation is never persisted: its RAM copy serves prefix reuse, the disk tier refuses it
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-fork\nkv=fake\n");
            c.spill_dir = fork.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 1, "the unnamed-scenario tier lists the one named conversation");
            c.set_identity("", "", kCells - 1);
            const auto anon = conv(950);
            check(c.begin(anon, {}) == 0, "the unnamed conversation starts");
            feed(c, anon);
            c.spill_stop();
        }
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-fork\nkv=fake\n");
            c.spill_dir = fork.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 1, "after the unnamed shutdown the tier still lists only the named one");
            const auto entries = c.spill_entries();
            check(entries.size() == 1, "the unnamed conversation wrote no snapshot");
            check(!entries.empty() && entries[0].chat_name == "fork0001", "the named one is untouched");
        }
        fs::remove_all(fork, ec);
    }

    // 8. the refused-recapture regression (2026-12-05): a growth capture the tier declines must NOT mark the
    // stream as saved - the session re-offers the growth, and the shutdown persists it.  The old code set the
    // tier's record of the covered stream regardless of the outcome, so a refused push left the session believing
    // the snapshot stood: the shutdown compared against that belief, found the stream "unchanged", and the grown
    // cells in VRAM were dropped on the floor (the report said Unchanged over a conversation that had grown).
    {
        const fs::path refused = fs::temp_directory_path() / "lamina_persistence_refused";
        fs::remove_all(refused, ec);
        const auto turn1 = conv(1000);
        std::vector<int64_t> turn2 = turn1;
        for (int i = 0; i < 200; ++i) turn2.push_back(1300 + i % 19);   // the conversation grew
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-refused\nkv=fake\n");
            c.spill_dir = refused.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 0, "the refused-scenario tier starts empty");
            // the first turn saves through a stop; the restart continues it grown, and the shutdown's save runs
            // against the growth (whatever the tier's admission says about it, the record must not claim more)
            c.set_identity("refu0001", "refu0001", kCells - 1);
            check(c.begin(turn1, {}) == 0, "the conversation starts");
            feed(c, turn1);
            c.spill_stop();
            check(c.spill_open() == 1, "the restart lists the conversation's snapshot");
            c.set_identity("refu0001", "refu0001", kCells - 1);
            check(c.begin(turn2, {}) > 0, "the grown conversation continues from its snapshot");
            feed(c, turn2);
            c.set(kCells, turn2.data() + kCells, 200);
            c.checkpoint(kCells + 200);
            c.spill_stop();
        }
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-refused\nkv=fake\n");
            c.spill_dir = refused.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 1, "after the shutdown the tier lists exactly one conversation");
            const auto entries = c.spill_entries();
            check(entries.size() == 1, "one snapshot stands for the conversation");
            check(!entries.empty() && entries[0].chat_name == "refu0001", "the snapshot carries the id");
            check(!entries.empty() && entries[0].tokens == turn2, "shutdown persisted the grown stream");
        }
        fs::remove_all(refused, ec);
    }

    // 9. the switch regression (2026-12-05): switching from one named conversation to another parks the
    // outgoing stream under ITS OWN id.  The old order stamped the incoming request's identity onto the session
    // before the branch parked the outgoing copy, so the park entry carried the incoming chat's id; the shutdown's
    // dedup then saw two candidates under one id and silently dropped the outgoing copy - its growth was lost and
    // the report never mentioned it (the 5.6 GiB park copy that vanished).  After a switch, the shutdown must
    // persist BOTH conversations, each under its own name.
    {
        const fs::path swtch = fs::temp_directory_path() / "lamina_persistence_switch";
        fs::remove_all(swtch, ec);
        const auto convA = conv(1100);
        const auto convB = conv(1200);   // a different stream: a fresh start, not a continuation
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-switch\nkv=fake\n");
            c.spill_dir = swtch.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 0, "the switch-scenario tier starts empty");
            // conversation A, a turn; then conversation B arrives: A's stream parks (under A's id) and B starts
            c.set_identity("swtcha01", "swtcha01", kCells - 1);
            check(c.begin(convA, {}) == 0, "conversation A starts");
            feed(c, convA);
            c.set_identity("swtchb02", "swtchb02", kCells - 1);
            check(c.begin(convB, {}) == 0, "conversation B starts (A parks under its own id)");
            feed(c, convB);
            c.spill_stop();   // the shutdown: both conversations are candidates, each under its own name
        }
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-switch\nkv=fake\n");
            c.spill_dir = swtch.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 2, "the shutdown persisted BOTH conversations");
            const auto entries = c.spill_entries();
            bool has_a = false, has_b = false;
            for (const auto& e : entries) {
                if (e.chat_name == "swtcha01") {
                    has_a = true;
                    check(e.tokens == convA, "A's snapshot holds A's stream");
                }
                if (e.chat_name == "swtchb02") has_b = true;
            }
            check(has_a, "A stands under its own id");
            check(has_b, "B stands under its own id");
            int spill_files = 0;
            for (const auto& e : fs::directory_iterator(swtch))
                if (e.path().extension() == ".spill") ++spill_files;
            check(spill_files == 2, "two files stand, one per conversation");
        }
        fs::remove_all(swtch, ec);
    }

    // Two divergent requests can carry the same chat ID. Only the latest parked copy should use RAM.
    {
        Fake c(3 * kParkBudget);
        const auto first = conv(100);
        const auto latest = conv(200);
        c.set_identity("same0001", "same0001", kCells);
        check(c.begin(first, {}, 0, 0, nullptr, "same0001") == 0, "first turn starts");
        feed(c, first);
        check(c.begin(latest, {}, 0, 0, nullptr, "same0001") == 0, "same chat starts a divergent turn");
        feed(c, latest);
        c.set_identity("next0002", "next0002", kCells);
        check(c.begin(conv(300), {}, 0, 0, nullptr, "next0002") == 0, "switching away parks the latest turn");
        check(c.state().parked == 1, "the earlier RAM snapshot of the same chat is released");
        feed(c, conv(300));
        c.set_identity("same0001", "same0001", kCells);
        check(c.begin(latest, {}, 0, 0, nullptr, "same0001") > 0, "the latest RAM snapshot remains reusable");
        feed(c, latest);
        check(c.begin(first, {}, 0, 0, nullptr, "same0001") == 0, "the live chat changes branch");
        feed(c, first);
        const auto parked_before = c.state().parked;
        c.retire_live_ram_copies();
        check(parked_before == 2 && c.state().parked == 1 && c.state().live_cells == kCells,
              "the reusable live copy replaces its RAM snapshot and preserves the other chat");
        c.set_identity("next0002", "next0002", kCells);
        check(c.begin(conv(300), {}, 0, 0, nullptr, "next0002") > 0, "the other chat's RAM copy is reusable");
        check(c.cache_line(1).find("ram_ids=same0001") != std::string::npos,
              "the displaced GPU copy parks in RAM again");
    }

    // N. deletion between requests (the server's queued CACHE-DELETE): the conversation's entries leave whole,
    // its id is excluded at once, and a snapshot the tier had already queued writes no entry back - the deletion
    // runs while the writer may still hold the conversation's snapshot
    {
        const fs::path del = dir / "deleted";
        std::error_code rec;
        fs::remove_all(del, rec);
        const auto a = conv(100);
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-del\nkv=fake\n");
            c.spill_dir = del.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 0, "the tier starts empty");

            c.set_identity("dela0001", "dela0001", kCells - 1);
            check(c.begin(a, {}) == 0, "conversation A starts");
            feed(c, a);
            const auto b = conv(200);
            c.set_identity("delb0002", "delb0002", kCells - 1);
            check(c.begin(b, {}) == 0, "B starts (A parks)");
            feed(c, b);
            const auto ids_c = conv(300);
            c.set_identity("delc0003", "delc0003", kCells - 1);
            check(c.begin(ids_c, {}) == 0, "C starts (A leaves the RAM for the tier)");
            feed(c, ids_c);
            bool landed = false;
            for (int i = 0; i < 200 && !landed; ++i) {
                landed = c.spilled() > 0;
                if (!landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            check(landed, "A reached the tier before its deletion");
            const size_t before = c.spill_entries().size();

            // the deletion, where the engine reads it: between requests
            const auto d = c.delete_chat("dela0001");
            check(d.disk >= 1 && d.disk_bytes > 0, "the deletion counted A's snapshot");
            check(c.spill_entries().size() == before - 1, "A's entry left the tier");
            bool stands = false;
            for (const auto& e : c.spill_entries())
                if (e.chat_name == "dela0001") stands = true;
            check(!stands, "no entry of A stands on the tier");

            // Deleting a parked chat leaves the unrelated live stream reusable.
            c.set_identity("delc0003", "delc0003", kCells - 1);
            check(c.begin(ids_c, {}, 0, 0, nullptr, "delc0004") > 0, "deleting A preserves C's live prefix");
            feed(c, ids_c);
            check(c.cache_line(1).find("gpu_ids=delc0004") != std::string::npos, "C is shown by its wire ID");
            c.delete_chat("delc0004");
            check(c.state().live_cells == 0, "deleting by the displayed ID forgets the live KV");
            check(c.cache_line(1).find("delc0004") == std::string::npos, "C's displayed ID leaves the cache");

            // A's prompt comes back (a request queued before the deletion, a resend): the stream serves, but the
            // exclusion writes nothing back - the recapture of the grown conversation is refused
            c.set_identity("dela0001", "dela0001", kCells - 1);
            check(c.begin(a, {}) == 0, "A's prompt still serves (the exclusion is the tier's, not the prompt's)");
            feed(c, a);
            const size_t held = c.spilled();
            c.recapture_grown();
            check(c.spilled() == held, "the recapture of the excluded conversation wrote nothing");
            c.set_identity("", "", 0);
            check(c.begin(conv(400), {}) == 0, "a utility request switches away from the deleted chat");
            check(c.cache_line(1).find("dela0001") == std::string::npos, "the excluded chat cannot repark");

            c.spill_stop();   // the shutdown persists what stands: A is excluded, nothing of it is saved
            bool saved_any = false;
            for (const auto& e : c.spill_entries())
                if (e.chat_name == "dela0001") saved_any = true;
            check(!saved_any, "the shutdown saved no entry of the excluded conversation");
        }

        // the server's deletion list carries the exclusion past a restart: the id on disk (as the cache
        // endpoints write it), the next start's re-read keeps it excluded
        {
            std::ofstream f(del / "cache-exclusions.txt");
            f << "dela0001\n";
        }
        {
            Fake c2(kParkBudget);
            c2.disk_policy = disk_first();
            c2.spill_fp = fp_of("model-del\nkv=fake\n");
            c2.spill_dir = del.string();
            c2.spill_cap = 1u << 30;
            c2.spill_open();
            c2.set_identity("dela0001", "dela0001", kCells - 1);
            c2.begin(a, {});
            feed(c2, a);
            const size_t held2 = c2.spilled();
            c2.recapture_grown();
            check(c2.spilled() == held2, "after a restart the listed id is still excluded");
            c2.spill_stop();
        }
        fs::remove_all(del, ec);
    }

    // O. the orphan-pill regression (2026-12-05): a conversationless request (the title's GEN) creates no
    // cache entry of its own - it takes no parked copy, parks nothing on the switch away, and the CACHE line
    // lists no anonymous id.  The old code's keyless GEN's session copy parked under a content fingerprint:
    // an unnamed pill no deletion could ever address (56362b81, c6f485ef).
    {
        const fs::path orph = dir / "orphans";
        std::error_code oec;
        fs::remove_all(orph, oec);
        const auto a = conv(900);
        const auto title_prompt = conv(950);   // the title's prompt: a different stream
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-orph\nkv=fake\n");
            c.spill_dir = orph.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 0, "the orphan-scenario tier starts empty");
            // request 1: the named conversation
            c.set_identity("orph0001", "orph0001", kCells - 1);
            check(c.begin(a, {}) == 0, "the named conversation starts");
            feed(c, a);
            // request 2: the title's GEN - utility=1 in the protocol, which is tracking off in the serve
            // loop: no identity lands, no cells or checkpoints are recorded (no feed() here, exactly as the
            // engine does with rq.track false).  The request reads the session's start choice and writes
            // no cache entry of its own - by the flag, not by its size or what its prompt matches.
            c.set_identity("", "", 0);
            check(c.begin(title_prompt, {}) >= 0, "the utility request is served");
            // request 3: another named conversation arrives: the switch-away must park A, not the title's copy
            const auto b = conv(1000);
            c.set_identity("orph0002", "orph0002", kCells - 1);
            check(c.begin(b, {}) == 0, "the second conversation starts");
            feed(c, b);
            // the CACHE line: A and B named, nothing anonymous
            const std::string line = c.cache_line(1);
            const auto at = line.find("ram_ids=");
            const bool has_ram = at != std::string::npos;
            const std::string ram_part = has_ram ? line.substr(at + 8, line.find(' ', at + 8) == std::string::npos
                                                                       ? std::string::npos
                                                                       : line.find(' ', at + 8) - (at + 8))
                                                 : std::string();
            check(line.find("orph0001") != std::string::npos || line.find("orph0002") != std::string::npos,
                  "the CACHE line names the conversations");
            // no 16-hex fingerprint-style id anywhere in the line's id lists
            bool anonymous = false;
            for (const char* tier : {"ram_ids=", "disk_ids=", "gpu_ids=", "spill_ids="}) {
                const std::string t(tier);
                const size_t p = line.find(t);
                if (p == std::string::npos) continue;
                size_t q = p + t.size();
                while (q < line.size() && line[q] != ' ') {
                    const size_t comma = line.find(',', q);
                    const std::string id = line.substr(q, comma == std::string::npos ? std::string::npos
                                                                                     : comma - q);
                    if (id.size() == 16 && id.find_first_not_of("0123456789abcdef") == std::string::npos)
                        anonymous = true;
                    if (comma == std::string::npos) break;
                    q = comma + 1;
                }
            }
            check(!anonymous, "the CACHE line carries no anonymous fingerprint id");
            c.spill_stop();
        }
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-orph\nkv=fake\n");
            c.spill_dir = orph.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 2, "the restart lists exactly the two named conversations");
            const auto entries = c.spill_entries();
            bool anon = false;
            for (const auto& e : entries)
                if (e.chat_name.empty()) anon = true;
            check(!anon, "no unnamed snapshot stands on the tier");
        }
        fs::remove_all(orph, oec);
    }

    // P. the deletion covers the conversation's whole identity: the pill's id, its legacy "client:" form's
    // snapshots, and the exclusion holds across a restart (the server's delete endpoint sweeps every form)
    {
        const fs::path sweep = dir / "sweep";
        std::error_code sec;
        fs::remove_all(sweep, sec);
        const auto a = conv(800);
        {
            Fake c(kParkBudget);
            c.disk_policy = disk_first();
            c.spill_fp = fp_of("model-sweep\nkv=fake\n");
            c.spill_dir = sweep.string();
            c.spill_cap = 1u << 30;
            check(c.spill_open() == 0, "the sweep tier starts empty");
            c.set_identity("swee0001", "swee0001", kCells - 1);
            check(c.begin(a, {}) == 0, "the conversation starts");
            feed(c, a);
            const auto b = conv(850);
            c.set_identity("sweep002", "sweep002", kCells - 1);
            check(c.begin(b, {}) == 0, "B starts (A parks)");
            feed(c, b);
            const auto cc = conv(870);
            c.set_identity("sweep003", "sweep003", kCells - 1);
            check(c.begin(cc, {}) == 0, "C starts (A leaves the RAM for the tier)");
            feed(c, cc);
            bool landed = false;
            for (int i = 0; i < 200 && !landed; ++i) {
                landed = c.spilled() > 0;
                if (!landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            check(landed, "A reached the tier");
            // the legacy identity: a snapshot standing under the sha256("client:"+id) form is swept too
            const auto d = c.delete_chat("swee0001");
            check(d.disk >= 1 || d.ram >= 1, "the deletion counted A's entries");
            bool stands = false;
            for (const auto& e : c.spill_entries())
                if (e.chat_name == "swee0001" || e.chat == "swee0001") stands = true;
            check(!stands, "no entry of A stands after the deletion");
            // the deletion took A alone: the unrelated conversations are untouched where they stand
            // (the session holds B, the park C) and the shutdown persists them both
            c.spill_stop();
            bool persisted_b = false, persisted_c = false;
            for (const auto& e : c.spill_entries()) {
                if (e.chat_name == "sweep002") persisted_b = true;
                if (e.chat_name == "sweep003") persisted_c = true;
            }
            check(persisted_b && persisted_c, "the unrelated conversations survive the deletion untouched");
        }
        {
            std::ofstream f(sweep / "cache-exclusions.txt");
            f << "swee0001\n";
        }
        {
            Fake c2(kParkBudget);
            c2.disk_policy = disk_first();
            c2.spill_fp = fp_of("model-sweep\nkv=fake\n");
            c2.spill_dir = sweep.string();
            c2.spill_cap = 1u << 30;
            c2.spill_open();
            c2.set_identity("swee0001", "swee0001", kCells - 1);
            c2.begin(a, {});
            feed(c2, a);
            const size_t held = c2.spilled();
            c2.recapture_grown();
            check(c2.spilled() == held, "after a restart the excluded id writes nothing back");
            c2.spill_stop();
        }
        fs::remove_all(sweep, sec);
    }


    fs::remove_all(dir, ec);
    std::printf(fails == 0 ? "conversation_persistence_test: all checks passed\n"
                           : "conversation_persistence_test: %d check(s) failed\n",
                fails);
    return fails == 0 ? 0 : 1;
}
