// tests/core/sequence_cache_spill_test.cpp - the persistent snapshot tier as integrated into upstream's
// SequenceCache (Phase 5/5B): park eviction writes snapshots (zero-copy K/V steal), a later prompt restores
// one from disk, the destructor persists and the next cache re-reads it (restart recovery), and a foreign
// fingerprint's tier lists nothing.  A fake engine supplies the five state hooks; no GPU model needed,
// only the CUDA runtime the allocator uses.  Isolated temp directories; nothing of production is read.
#include "lamina/core/prompt_cache.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace lamina::core;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

namespace {

constexpr int64_t kCells = 3072;      // both conversations: same size, different token patterns
constexpr int64_t kMid = 1024;        // mid-conversation checkpoint: reusable() needs one below the prompt end
constexpr uint64_t kCkpt = 64;        // one checkpoint's bytes
constexpr uint64_t kKvPerCell = 16;   // the fake engine's cells

/// one item of the CACHE line's parked/spill_chat_labels: hash:label:bytes.  The bytes field is this
/// conversation's own storage - the park's RAM for a parked one, the snapshot file's size for a tier one -
/// which the card shows in the pill's hover.  A two-field item (an engine before the sizes) reads with
/// sized=false; a third field that is not a number is not a size, it is part of the label.
struct LabelItem {
    std::string hash, label;
    bool sized = false;
    uint64_t bytes = 0;
};
bool split_label(const std::string& item, LabelItem& out) {
    const size_t c1 = item.find(':');
    if (c1 == std::string::npos) return false;
    out.hash = item.substr(0, c1);
    std::string rest = item.substr(c1 + 1);
    const size_t c2 = rest.find(':');
    if (c2 != std::string::npos) {
        const std::string tail = rest.substr(c2 + 1);
        if (!tail.empty() && tail.find_first_not_of("0123456789") == std::string::npos) {
            out.sized = true;
            out.bytes = std::strtoull(tail.c_str(), nullptr, 10);
            rest = rest.substr(0, c2);
        }
    }
    out.label = rest;
    return true;
}

std::vector<int64_t> ids_a() {
    std::vector<int64_t> v;
    for (int64_t i = 0; i < kCells; ++i) v.push_back(100 + i % 7);
    return v;
}
std::vector<int64_t> ids_b() {
    std::vector<int64_t> v;
    for (int64_t i = 0; i < kCells; ++i) v.push_back(200 + i % 5);
    return v;
}

// A park that fits exactly one conversation: 3072*16 + one checkpoint = 49216; 60000 takes one, not two.
constexpr uint64_t kParkBudget = 60000;
// one that fits two: each conversation is 3072*16 + two checkpoints = 49216 + 64; 120000 takes two, not three
constexpr uint64_t kParkBudget2 = 120000;

SpillFingerprint fp_of(const std::string& s) {
    SpillFingerprint f;
    f.text = s;
    f.hash = SpillFingerprint::hash_text(s);
    return f;
}

std::filesystem::path test_dir(const char* name) {
    static std::mt19937_64 rnd{std::random_device{}()};
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) rnd());
    return std::filesystem::temp_directory_path() / ("lamina_seqspill_" + std::string(name) + "_" + hex);
}

/// The engine side: tokens drive everything; the state hooks shuffle fixed patterns so a wrong restore is
/// visible (state_save writes the position's fingerprint into the buffer; state_load checks it).
class Fake final : public SequenceCache {
public:
    Fake(uint64_t park_budget, int sessions = 1) : SequenceCache(4, kCkpt, park_budget, 0, 100, sessions) {}
    ~Fake() override { spill_stop(); }   // as PromptCache and q36's Cache do: persist while hooks dispatch
    std::vector<uint8_t> device;         // the engine's cells; the park's copies move to/from here
    int loads = 0;
    bool fail_ckpt = false;   // stress: one checkpoint copy fails, the way a full VRAM does
    int64_t copied = 0;       // cells the to-host copies moved (the park's, and every capture's)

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
        if (to_host) {
            if (fail_ckpt)
                return false;   // the fake's "no room": the capture loses its buffers, the park keeps running
            std::memcpy(host, device.data(), (size_t) cells * kKvPerCell);
            copied += cells;
        } else std::memcpy(device.data(), host, (size_t) cells * kKvPerCell);
        return true;
    }
};

}   // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("sequence_cache_spill_test\n");
    const std::string dir = test_dir("tier").string();

    // 1. park eviction writes a snapshot; the next prompt restores it from disk
    {
        Fake c(kParkBudget);
        ConversationDiskPolicy policy;
        int64_t park_mib = kParkBudget >> 20;
        bool prewarm = false;
        check(policy.configure("hybrid", true, std::nullopt, park_mib, prewarm) == nullptr, "hybrid mode configures");
        c.disk_policy = policy;
        c.spill_fp = fp_of("model-A\nkv=fake\n");
        c.spill_dir = dir;
        c.spill_cap = 1u << 30;
        c.spill_min_free = 0;
        c.spill_idle_expiry = 0;
        check(c.spill_open() == 0, "the tier starts empty");

        const auto a = ids_a(), b = ids_b();
        check(c.begin(a, {}) == 0, "conversation A starts fresh");
        c.set(0, a.data(), kMid);                      // the engine feeds the prompt's cells
        c.checkpoint(kMid);                            // a mid-conversation checkpoint: reusable() leaves one
        c.set(kMid, a.data() + kMid, kCells - kMid);   // token to read, so the end checkpoint alone serves nothing
        c.checkpoint(kCells);                          // A's chain: two checkpoints
        check(c.begin(b, {}) == 0, "conversation B starts fresh (A parks in RAM)");
        c.set(0, b.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, b.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);   // B's chain
        // C forces the oldest park entry out (the park holds one conversation): the eviction writes A's
        // snapshot; then a prompt continuing A can only come from disk.
        std::vector<int64_t> ids_c;
        for (int64_t i = 0; i < kCells; ++i) ids_c.push_back(300 + i % 11);
        check(c.begin(ids_c, {}) == 0, "conversation C starts fresh (A evicted from RAM)");
        c.set(0, ids_c.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, ids_c.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        bool landed = false;
        for (int i = 0; i < 200 && !landed; ++i) {
            landed = c.spilled() > 0;
            if (!landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(landed, "the evicted conversation reached the disk tier");

        // A new prompt continuing A restores from disk: the mid checkpoint is reusable, the restore reads
        // the rest of the chain's cells; reuse lands at kMid (one token is always left to process)
        const int64_t reuse = c.begin(a, {});
        check(reuse == kMid, "the prompt restored A from its disk snapshot");
        check(c.disk_hits() == 1 && c.restored_tokens() == (uint64_t) kMid,
              "the restore is counted (disk_hits, restored_tokens)");
        check(c.last_restore_pos == kMid, "the last disk restore is reported");
        check(c.restore_source() == 2, "the source state says the tier served it (disk)");
        const int64_t again = c.begin(a, {});   // same conversation: it is live now, a RAM path
        check(again > 0 && c.restore_source() == 1, "a live continuation reports RAM as its source");
        std::vector<int64_t> ids_e;
        for (int64_t i = 0; i < kCells; ++i) ids_e.push_back(500 + i % 13);
        check(c.begin(ids_e, {}) == 0 && c.restore_source() == 0, "a fresh conversation reports no source");
        // the label's events: a restore fires the upload signal (cells at start, 0 at end).  A is in the
        // RAM park (the last eviction sent E's predecessor, not A): the restore reports ram and fires no
        // tier read.  Then E is a fresh conversation: no restore, no events - the word must not linger.
        int ups = 0, last_cells = -1, reads = 0;
        c.gpu_restore_progress = [&](int64_t cells) {
            ++ups;
            last_cells = (int) cells;
        };
        c.restore_progress = [&](uint64_t read, uint64_t) {
            if (read == 0) ++reads;
        };
        check(c.begin(a, {}) == kMid && c.restore_source() == 1 && ups == 2 && last_cells == 0 && reads == 0,
              "a park restore fires the upload events and reports ram as its source");
        std::vector<int64_t> ids_f;
        for (int64_t i = 0; i < kCells; ++i) ids_f.push_back(900 + i % 29);
        check(c.begin(ids_f, {}) == 0 && c.restore_source() == 0 && reads == 0,
              "a fresh conversation fires no restore event and reports no source");
    }

    // 2. restart: the destructor persisted what the park held; a new cache (same fingerprint) reads it back
    {
        Fake c(kParkBudget);
        ConversationDiskPolicy policy;
        int64_t park_mib = 0;
        bool prewarm = false;
        check(policy.configure("disk-first", true, std::nullopt, park_mib, prewarm) == nullptr,
              "disk-first mode configures (park zeroed by the policy, not the cache)");
        c.disk_policy = policy;
        c.spill_fp = fp_of("model-A\nkv=fake\n");   // the same engine identity
        c.spill_dir = dir;
        c.spill_cap = 1u << 30;
        c.spill_min_free = 0;
        const size_t listed = c.spill_open();
        check(listed >= 1, "the restarted tier lists the snapshot left by the last process");

        const auto b = ids_b();
        const int64_t reuse = c.begin(b, {});
        check(reuse == kMid, "after a restart, the evicted conversation resumes from disk");
        c.set(0, b.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, b.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        // the live conversation D: never parked, saved by the destructor (shutdown persistence)
        std::vector<int64_t> ids_d;
        for (int64_t i = 0; i < kCells; ++i) ids_d.push_back(400 + i % 3);
        check(c.begin(ids_d, {}) == 0, "conversation D starts fresh");
        c.set(0, ids_d.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, ids_d.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
    }   // ~Fake: the writer drains and the live D persists
    {
        Fake c2(kParkBudget);
        c2.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("disk-first", true, std::nullopt, m, pw);
            return p;
        }();
        c2.spill_fp = fp_of("model-A\nkv=fake\n");
        c2.spill_dir = dir;
        c2.spill_cap = 1u << 30;
        c2.spill_min_free = 0;
        c2.spill_open();
        std::vector<int64_t> ids_d;
        for (int64_t i = 0; i < kCells; ++i) ids_d.push_back(400 + i % 3);
        const int64_t reuse = c2.begin(ids_d, {});
        check(reuse == kMid, "the shutdown-persisted live conversation resumes after the restart");
    }

    // 2b. the regression that failed in production on 2026-11-27: a live conversation captured by the
    // disk-first park refusal with a multi-checkpoint chain whose END is NOT yet in the chain (the
    // session was checkpointed mid-prompt, never at its end).  The buggy capture pushed the end
    // checkpoint FIRST, then the chain: the file's positions came out [end, mid, mid] - not strictly
    // ascending - written happily, rejected at every read: "snapshot: its chain's positions are wrong".
    // Two chain checkpoints below the end + the captured end, refusal-capture, restart, restore: the
    // exact path the production run took.  (With the end already in the chain the old guard happened to
    // produce correct order, which is why a naive multi-checkpoint case does NOT catch this bug.)
    const std::string refusal = test_dir("refusal-chain").string();
    const std::vector<int64_t> a2b = ids_a();   // A's ids, needed by both the capture and the restore blocks
    {
        Fake c(0);   // park budget 0: the vacate takes the refusal-capture branch - the one that failed
        ConversationDiskPolicy policy;
        int64_t park_mib = 0;   // disk-first zeroes the park: every vacate is a refusal capture
        bool prewarm = false;
        check(policy.configure("disk-first", true, std::nullopt, park_mib, prewarm) == nullptr,
              "2b: disk-first configures with park 0");
        c.disk_policy = policy;
        c.spill_fp = fp_of("model-2b\nkv=fake\n");
        c.spill_dir = refusal;
        c.spill_cap = 1u << 30;
        c.spill_min_free = 0;
        check(c.spill_open() == 0, "2b: tier starts empty");
        const auto& a = a2b;
        check(c.begin(a, {}) == 0, "2b: A starts");
        c.set(0, a.data(), kMid);                                  // two checkpoints, both below the end: the
        c.checkpoint(kMid);                                        // live chain has NO checkpoint at L, so the
        c.set(kMid, a.data() + kMid, kMid);                        // capture must add it - and add it LAST.
        c.checkpoint(2 * kMid);                                    // (checkpoint() needs pos == the live length:
        c.set(2 * kMid, a.data() + 2 * kMid, kCells - 2 * kMid);   // feed up to each point before ckpt-ing it;
        // no checkpoint at kCells: the chain lacks the end, exactly the production shape)
        check(c.begin(ids_b(), {}) == 0, "2b: B starts (A's vacate is a park refusal: capture to tier)");
        bool landed = false;
        for (int i = 0; i < 200 && !landed; ++i) {
            landed = c.spilled() > 0;
            if (!landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(landed && c.spilled() == 1, "2b: the refusal capture wrote exactly one snapshot");
        // the ownership regression of 2026-11-27: the capture shared the live session's checkpoint
        // buffers, and its release handed those pointers to the pool while the session's zeroing gave
        // the same pointers back again - the free list then held duplicates and two conversations
        // could take one buffer at once (the crash's decommitted-page memcpy). The capture's buffers
        // are its own; the pool stays clean through the capture, the in-flight write, and a new chain.
        check(c.pool_consistent(), "2b: pool consistent after the refusal capture (own buffers only)");
        // the writer is still chewing on the queued snapshot; a fresh conversation now would take a
        // buffer from the pool - with the sharing bug, that buffer was one the captured conversation's
        // file-write was reading and its Seq still referenced
        std::vector<int64_t> ids_z;
        for (int64_t i = 0; i < kCells; ++i) ids_z.push_back(600 + i % 13);
        check(c.begin(ids_z, {}) == 0, "2b: a third conversation starts while the write is in flight");
        c.set(0, ids_z.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, ids_z.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        check(c.pool_consistent(), "2b: pool consistent with the in-flight write and a new chain");
    }   // dtor: the writer drains; the park is empty, nothing further persists
    {
        Fake c2(kParkBudget);
        c2.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("disk-first", true, std::nullopt, m, pw);
            return p;
        }();
        c2.spill_fp = fp_of("model-2b\nkv=fake\n");
        c2.spill_dir = refusal;
        c2.spill_cap = 1u << 30;
        c2.spill_min_free = 0;
        check(c2.spill_open() >= 2,
              "2b: the restart lists the multi-checkpoint snapshot and Z's shutdown one (accepted at open)");
        const int64_t reuse = c2.begin(a2b, {});
        check(reuse == 2 * kMid && c2.restore_source() == 2,
              "2b: A resumes from disk at its deepest checkpoint (2048 of 3072) - the reader accepted the chain");
        check(c2.pool_consistent(), "2b: pool consistent after the restart restore");
    }

    // 3. a foreign fingerprint: nothing lists, nothing restores (counted, not silent)
    const std::string foreign = test_dir("foreign").string();
    {
        Fake c(kParkBudget);   // park on: the cache must be enabled for the tier to serve it
        c.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("disk-first", true, std::nullopt, m, pw);
            return p;
        }();
        c.spill_fp = fp_of("model-B\nkv=fake\n");
        c.spill_dir = foreign;
        c.spill_cap = 1u << 30;
        c.spill_min_free = 0;
        check(c.spill_open() == 0, "a fresh folder opens empty");
        const auto a = ids_a();
        check(c.begin(a, {}) == 0, "a conversation starts");
        c.set(0, a.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, a.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
    }   // dtor persists into the foreign folder
    {
        Fake c(kParkBudget);   // (park on: enabled() gates the whole cache, tier included)
        c.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("disk-first", true, std::nullopt, m, pw);
            return p;
        }();
        c.spill_fp = fp_of("model-A\nkv=fake\n");   // the other engine's identity, same folder
        c.spill_dir = foreign;
        c.spill_cap = 1u << 30;
        c.spill_min_free = 0;
        check(c.spill_open() == 0, "the other engine's folder lists nothing for this one");
        check(c.spill_invalidations() >= 1, "the foreign files are counted as rejected, not silently kept");
    }

    // 4. conversation identity: begin()'s chat/chat_name ride the park's copies, the eviction's snapshot,
    // the tier's index and the labels the CACHE line reports - and they survive a restart (the pills and
    // the one-file-per-chat naming both read them).  Unnamed conversations report nothing.
    const std::string ident = test_dir("identity").string();
    {
        Fake c(kParkBudget);
        ConversationDiskPolicy policy;
        int64_t park_mib = kParkBudget >> 20;
        bool prewarm = false;
        check(policy.configure("hybrid", true, std::nullopt, park_mib, prewarm) == nullptr,
              "4: hybrid configures (park of one, tier on)");
        c.disk_policy = policy;
        c.spill_fp = fp_of("model-4\nkv=fake\n");
        c.spill_dir = ident;
        c.spill_cap = 1u << 30;
        c.spill_min_free = 0;
        check(c.spill_open() == 0, "4: tier starts empty");
        const std::string chat_a(64, '1'), chat_b(64, '2');
        const auto a = ids_a(), b = ids_b();
        check(c.begin(a, {}, 0, 0, nullptr, chat_a, "alpha-chat") == 0, "4: A starts named by its client");
        c.set(0, a.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, a.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        check(c.parked_chat_ids().empty() && c.parked_chat_labels().empty(),
              "4: nothing is parked yet: no ids, no labels");
        check(c.begin(b, {}, 0, 0, nullptr, chat_b, "beta-chat") == 0, "4: B starts (A parks in RAM)");
        c.set(0, b.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, b.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        check(c.parked_chat_ids() == chat_a, "4: the park reports A's identity hash");
        // hash:label:bytes - and the bytes are the park's own bookkeeping for this one: its K/V copy
        // (3072 cells x 16) plus its two checkpoints (kMid, kCells): the figure the pill's hover shows
        {
            LabelItem li;
            check(split_label(c.parked_chat_labels(), li) && li.hash == chat_a && li.label == "alpha-chat" &&
                      li.sized && li.bytes == (uint64_t) kCells * kKvPerCell + 2 * kCkpt,
                  "4: and A's client name plus its park bytes (B is live, not parked)");
        }
        std::vector<int64_t> ids_c;
        for (int64_t i = 0; i < kCells; ++i) ids_c.push_back(300 + i % 11);
        check(c.begin(ids_c, {}) == 0, "4: unnamed C starts (A evicted to the tier)");
        c.set(0, ids_c.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, ids_c.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        bool landed = false;
        for (int i = 0; i < 200 && !landed; ++i) {
            landed = c.spilled() > 0;
            if (!landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(landed, "4: the evicted A reached the disk tier");
        // the tier's item names the snapshot by its client id (index chat_name=) and carries the file's size:
        // the same bytes the tier's total reports, and the size of the file itself on disk
        {
            LabelItem li;
            check(split_label(c.spill_chat_labels(), li) && li.hash == chat_a && li.label == "alpha-chat" && li.sized &&
                      li.bytes > 0 && li.bytes == c.spill_bytes(),
                  "4: the tier's label carries the snapshot's client id and its file bytes");
        }
    }   // dtor persists B (parked) and C (live); their identity rides the snapshots
    {
        Fake c2(kParkBudget);
        c2.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("hybrid", true, std::nullopt, m, pw);
            return p;
        }();
        c2.spill_fp = fp_of("model-4\nkv=fake\n");
        c2.spill_dir = ident;
        c2.spill_cap = 1u << 30;
        c2.spill_min_free = 0;
        check(c2.spill_open() >= 2, "4: the restarted tier lists A's and B's snapshots (identity kept)");
        // the labels come back out of the index before any request runs: named chats show, the unnamed C does not
        const std::string labels = c2.spill_chat_labels();
        check(labels.find("alpha-chat") != std::string::npos && labels.find("beta-chat") != std::string::npos,
              "4: the index carried both client names across the restart");
        const std::string chat_a(64, '1');
        check(c2.begin(ids_a(), {}, 0, 0, nullptr, chat_a, "alpha-chat") == kMid,
              "4: A resumes from its snapshot through the same identity");
        check(c2.restore_source() == 2 || c2.disk_hits() >= 1, "4: the tier served that restore");
    }

    // 5. duplicated conversations: two chats, identical token prefixes, divergent tails - with distinct
    // client ids, with the same client id, and with no client id at all.  The 2026-11-27 crashes (memcpy
    // into a decommitted pool page during a disk restore) came from the park-refusal capture SHARING the
    // live session's checkpoint buffers: its release gave those pointers to the pool while the session
    // still held them; a later trim/shed decommitted pages another conversation's restore was copying
    // into.  Identity is beside the point - the pool must stay consistent with, without, and despite
    // duplicated ids.
    const std::string dup = test_dir("duplicates").string();
    const std::string chat_a(64, '1'), chat_b(64, '2');
    const auto ids_dup = ids_a();
    std::vector<int64_t> ids_c;
    for (int64_t i = 0; i < kCells; ++i) ids_c.push_back(300 + i % 11);
    std::vector<int64_t> ids_next;
    for (int64_t i = 0; i < kCells; ++i) ids_next.push_back(700 + i % 17);
    {
        Fake c(kParkBudget2);   // the park holds two: a third conversation forces the oldest out to the tier
        ConversationDiskPolicy policy;
        int64_t park_mib = kParkBudget2 >> 20;
        bool prewarm = false;
        check(policy.configure("hybrid", true, std::nullopt, park_mib, prewarm) == nullptr,
              "5: hybrid configures (park of two, tier on)");
        c.disk_policy = policy;
        c.spill_fp = fp_of("model-5\nkv=fake\n");
        c.spill_dir = dup;
        c.spill_cap = 1u << 30;
        c.spill_min_free = 0;
        check(c.spill_open() == 0, "5: tier starts empty");

        // A: named alpha
        check(c.begin(ids_dup, {}, 0, 0, nullptr, chat_a, "alpha") == 0, "5: A starts");
        c.set(0, ids_dup.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, ids_dup.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        check(c.pool_consistent(), "5: pool consistent after A");

        // B: the duplicate - distinct id, identical prompt: it continues the live session's identical
        // sequence from its deepest reusable checkpoint (shared-prefix restore), then diverges its tail
        check(c.begin(ids_dup, {}, 0, 0, nullptr, chat_b, "beta") == kMid,
              "5: the duplicate continues the identical prefix (shared-prefix restore)");
        const auto tail = ids_b();   // different tokens from kMid on
        c.set(kMid, tail.data(), kCells - kMid);
        c.checkpoint(kCells);
        check(c.pool_consistent(), "5: pool consistent with B live on a copied tail");

        // X: the park has room for one: B vacates into it (parked, named beta).  The next begin evicts
        // X (the LRU) - the eviction's snapshot carries B's chain, and the park stays at exactly one.
        std::vector<int64_t> ids_x;
        for (int64_t i = 0; i < kCells; ++i) ids_x.push_back(500 + i % 7);
        check(c.begin(ids_x, {}, 0, 0, nullptr, std::string(64, '9'), "xeno") == 0, "5: X starts (B parks)");
        c.set(0, ids_x.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, ids_x.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        {
            // the park reports B by name with its park bytes (the same K/V copy and two checkpoints as A: the
            // shared-prefix restore copies the chain, it does not thin it).  X has no name yet: begin() parks
            // the conversation it was serving, before the new one's client id reaches it.
            LabelItem li;
            check(split_label(c.parked_chat_labels(), li) && li.hash == chat_b && li.label == "beta" && li.sized &&
                      li.bytes == (uint64_t) kCells * kKvPerCell + 2 * kCkpt,
                  "5: the park reports B by its client name and its bytes");
        }

        // C: unnamed and different - X parks beside B; the park is then full.  C is given a chat hash
        // but no chat_name: the "distinct id, no name" case - its label falls back to the hash's 8 hex.
        check(c.begin(ids_c, {}, 0, 0, nullptr, std::string(64, '5'), "") == 0, "5: C starts (X parks beside B)");
        c.set(0, ids_c.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, ids_c.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        check(c.pool_consistent(), "5: pool consistent with two parked and C live");

        // E: a third conversation - the park is full: B (the LRU) leaves for the tier; E starts fresh.
        // E's own later vacate, and every eviction here, moves chains and queued snapshots through the
        // pool: the invariant to prove is the pool's, with names on some chats and none on others.
        check(c.begin(ids_next, {}, 0, 0, nullptr, chat_a, "alpha") == 0, "5: E starts (B evicted to the tier)");
        c.set(0, ids_next.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, ids_next.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);
        bool landed = false;
        for (int t = 0; t < 200 && !landed; ++t) {
            landed = c.spilled() >= 1;
            if (!landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(landed, "5: the evicted B reached the disk tier");
        check(c.pool_consistent(), "5: pool consistent after the eviction and its queued snapshot");
        check(c.parked_chat_labels().find("55555555") != std::string::npos,
              "5: a chat with an id but no name labels itself with the hash's 8 hex");
        // F: one more begin - the park is full (X and C): X (the LRU) leaves for the tier.  F is fully
        // unnamed: the eviction chain now carries a named chat (X), a hashed-id chat (C) and an
        // anonymous one (F) through the same buffers - ownership must not care.
        std::vector<int64_t> ids_f;
        for (int64_t i = 0; i < kCells; ++i) ids_f.push_back(800 + i % 19);
        check(c.begin(ids_f, {}, 0, 0, nullptr) == 0, "5: F starts fully unnamed (X evicted to the tier)");
        check(c.pool_consistent(), "5: pool consistent after the eviction chain");
        // wait for the writer to land the two queued snapshots (the queue drains in order: B, X)
        bool all_landed = false;
        for (int t = 0; t < 200 && !all_landed; ++t) {
            all_landed = c.spilled() >= 2;
            if (!all_landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(all_landed, "5: the evicted B and X reached the disk tier");
        // H: one more conversation - F's tokens with a fresh name: it continues F's sequence (the live
        // one), so the park does not grow; the tier still holds exactly B and X, and the pool has
        // carried three evictions' buffers through writer threads and a restore without fault
        std::vector<int64_t> ids_h;
        for (int64_t i = 0; i < kCells; ++i) ids_h.push_back(800 + i % 19);   // F's tokens
        check(c.begin(ids_h, {}, 0, 0, nullptr, std::string(64, '4'), "delta") >= 0,
              "5: H continues F's sequence (the park does not grow)");
        check(c.pool_consistent(), "5: pool consistent after the continuation");
        // E: still parked in RAM (it entered the park at F's begin): a continuation reports RAM
        check(c.begin(ids_next, {}, 0, 0, nullptr, chat_a, "alpha") == kMid && c.restore_source() == 1,
              "5: the parked E continues from RAM");
        check(c.pool_consistent(), "5: pool consistent after the RAM continuation");
        // B: the conversation the tier holds (evicted at E's begin, landed): its prompt is A's prefix
        // plus the divergent tail - the fetch picks it by token match, identity does not gate it, and
        // the pool stays intact through the restore
        std::vector<int64_t> b_prompt = ids_dup;
        for (int64_t i = kMid; i < kCells; ++i) b_prompt[(size_t) i] = ids_b()[(size_t) i];
        check(c.begin(b_prompt, {}, 0, 0, nullptr, chat_b, "beta") == kMid && c.restore_source() == 2,
              "5: the evicted B is restored from the tier");
        check(c.pool_consistent(), "5: pool consistent after the tier restore");
        // the tier's pills: named chats by name, hashed-id chats by the hash's 8 hex, the anonymous F
        // not at all - and never twice (dedup by identity, not by prefix)
        const std::string labels = c.spill_chat_labels();
        check(labels.find("xeno") != std::string::npos && labels.find("beta") != std::string::npos,
              "5: the tier names its chats: the client name when given (B, X); the anonymous F shows no pill");
        check(c.spill_conversations() <= c.spilled(), "5: conversations never exceed files");
        check(c.spilled() >= 2, "5: at least two snapshots on disk");
    }   // ~Fake drains the writer and persists the live F
    {
        // restart: the tier lists the chats it holds; names survive; no chat is listed twice
        Fake c2(kParkBudget2);
        c2.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("hybrid", true, std::nullopt, m, pw);
            return p;
        }();
        c2.spill_fp = fp_of("model-5\nkv=fake\n");
        c2.spill_dir = dup;
        c2.spill_cap = 1u << 30;
        c2.spill_min_free = 0;
        const size_t listed = c2.spill_open();
        check(listed >= 1, "5: the restarted tier lists the snapshots");
        const std::string l1 = c2.spill_chat_labels();
        check(l1.find("alpha") != std::string::npos || l1.find("beta") != std::string::npos ||
                  l1.find("gamma") != std::string::npos,
              "5: a name survives the restart");
        check(c2.pool_consistent(), "5: pool consistent on the restarted cache");
    }

    // 6. stress: concurrent writes, restores, evictions and RAM-reserve pressure - the pool must stay
    // consistent through every interleaving, and a capture that fails must not hand the session's buffers
    // to the pool either.
    const std::string stress = test_dir("stress").string();
    {
        Fake c(kParkBudget);
        ConversationDiskPolicy policy;
        int64_t park_mib = kParkBudget >> 20;
        bool prewarm = false;
        check(policy.configure("hybrid", true, std::nullopt, park_mib, prewarm) == nullptr,
              "6: hybrid configures (park of one)");
        c.disk_policy = policy;
        c.spill_fp = fp_of("model-6\nkv=fake\n");
        c.spill_dir = stress;
        c.spill_cap = 1u << 30;
        c.spill_min_free = 0;
        c.spill_open();
        // RAM-reserve pressure, alternating: one round the system is below the reserve (shed()
        // decommits every idle buffer, and admits decline new captures/restores - the crash's
        // environment), the next it is roomy again (restore must then get fresh, live pages).
        const std::vector<std::vector<int64_t>> chats = {ids_a(), ids_b()};
        const std::vector<std::string> ids64 = {std::string(64, '7'), std::string(64, '8')};
        bool all_ok = true;
        size_t expected = 0;   // evictions the stress has caused; the writer lands them asynchronously
        for (int round = 0; round < 16 && all_ok; ++round) {
            const int64_t spare = (round % 3 == 2)   ? (int64_t) -1
                                  : (round % 3 == 1) ? (int64_t) 42000      // below what the park plus a new
                                                     : (int64_t) 1 << 40;   // conversation needs: the park
            // refuses, and the refusal capture runs (the shared-
            // buffer path), while shed() stays quiet
            c.ram_spare = [spare] { return spare; };
            const int which = round % 2;
            const auto& v = chats[(size_t) which];
            all_ok = all_ok && c.begin(v, {}, 0, 0, nullptr, ids64[(size_t) which], which ? "b" : "a") >= 0;
            if (round > 0) ++expected;   // this vacate finds the park full: the LRU leaves for the tier
            c.set(0, v.data(), kMid);
            c.checkpoint(kMid);
            c.set(kMid, v.data() + kMid, kCells - kMid);
            c.checkpoint(kCells);
            if (round == 5) c.fail_ckpt = true;   // this round's park/capture K/V copy fails: buffers go back once
            c.shed();                             // below the reserve: idle buffers go back to the OS
            all_ok = all_ok && c.pool_consistent();
            std::vector<int64_t> other = chats[(size_t) (which + 1) % 2];
            if (round % 2)
                for (auto& t : other) t += 1000000;                      // half the rounds: a distinct third chat
            all_ok = all_ok && c.begin(other, {}, 0, 0, nullptr) >= 0;   // the vacate copies (or fails) here
            ++expected;                                                  // ... and evicts the park's one entry
            c.fail_ckpt = false;
            c.set(0, other.data(), kMid);
            c.checkpoint(kMid);
            c.set(kMid, other.data() + kMid, kCells - kMid);
            c.checkpoint(kCells);
            c.shed();
            all_ok = all_ok && c.pool_consistent();
            // let the writer land what it was given before the next round piles on (the queue is two
            // deep; pushing past it is a refusal, not a fault - but the stress wants the writes real)
            for (int t = 0; t < 80 && c.spilled() < expected; ++t)
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            all_ok = all_ok && c.pool_consistent();
        }
        check(all_ok, "6: 16 rounds of spill/evict/shed/restore kept the pool consistent");
        check(c.spilled() >= 1,
              "6: the tier took snapshots through the stress (named chats keep one entry each: dedup)");
        // one last roomy round: a restore from the tier must succeed after the sheds (fresh pages)
        c.ram_spare = [] { return (int64_t) 1 << 40; };
        const int64_t r = c.begin(ids_a(), {}, 0, 0, nullptr, std::string(64, '7'), "a");
        check((r == kMid && c.restore_source() == 2) || (r >= 0 && c.restore_source() != 2),
              "6: after the sheds a conversation either restores from the tier or re-prefills - no fault");
        check(c.pool_consistent(), "6: pool consistent after the final restore");
        check(c.disk_hits() >= 1, "6: at least one restore served from the tier after a shed");
    }

    // 7. shutdown captures carry the conversation's identity, and a grown complete capture of the same chat
    // supersedes the frozen partial one - the 2026-11-27 d3174ac0 case end to end: the disk-first refusal
    // capture froze a 258,048-cell head (named), the complete 676,256-cell capture went anonymous, and every
    // later switch restored the frozen depth.  Three fixes, one scenario: identity into persist_on_stop,
    // the same-chat supersession rule, and no manual deletion.
    const std::string frozen = test_dir("shutdown-identity").string();
    std::vector<int64_t> a_grown;   // A's grown prompt (one more turn), needed by both the capture and the restart
    {
        Fake c(0);   // disk-first: park budget 0, every vacate is a refusal capture
        c.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("disk-first", true, std::nullopt, m, pw);
            return p;
        }();
        c.spill_fp = fp_of("model-7\nkv=fake\n");
        c.spill_dir = frozen;
        c.spill_cap = 2u << 30;   // room for both chats' snapshots beside the in-flight replacement
        c.spill_min_free = 0;
        check(c.spill_open() == 0, "7: tier starts empty");
        const std::string chat7(64, 'a');
        const std::string chatB(64, 'b');
        const auto a = ids_a(), b = ids_b();
        // the freeze, reproduced: begin A, feed only the first half (the request is cut short - STOP, an
        // interrupted feed), then switch away: the vacate's refusal capture spills the half stream named.
        // B is fed to its end before its own vacate, so its capture is a complete one (a mid-feed B would
        // be a partial head against its own prompt, and a later B request could not resume from it)
        check(c.begin(a, {}, 0, 0, nullptr, chat7, "frozen-chat") == 0, "7: A starts named");
        c.set(0, a.data(), kMid);
        c.checkpoint(kMid);   // fed to half: the stream stops at kMid of a 3072-cell prompt
        check(c.begin(b, {}, 0, 0, nullptr, chatB, "other") == 0,
              "7: B starts (A's vacate: the half-stream refusal capture)");
        c.set(0, b.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, b.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);   // B complete at its prompt's end
        // A's head must be on the tier before its resume can restore from it: the writer is asynchronous,
        // and a resume that runs against a tier without the head re-prefills from zero - the session then
        // holds A whole with no disk_serial, and the recapture (scoped to restored conversations) never
        // arms.  B's own capture rides the resume's vacate and lands later; the >= 2 wait below covers it.
        bool head = false;
        for (int i = 0; i < 200 && !head; ++i) {
            head = c.spilled() >= 1;
            if (!head) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(head, "7: A's partial head reached the tier before its resume");
        check(c.begin(a, {}, 0, 0, nullptr, chat7, "frozen-chat") == kMid,
              "7: A resumes from its partial snapshot (the tier's best; B's vacate queues its capture)");
        bool landed = false;
        for (int i = 0; i < 200 && !landed; ++i) {
            landed = c.spilled() >= 2;
            if (!landed) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(landed, "7: A's partial head and B's whole stream both reached the tier (named)");
        // A stands in its session at the fetched depth, feeds the WHOLE prompt, and the request's end
        // checkpoint triggers the recapture (the stream outgrew the tier's copy): the tier takes the grown
        // snapshot, superseding the frozen head - same chat, newer revision, complete against the prompt
        c.set(kMid, a.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);   // the prompt's end: recapture_grown fires here (A is a restored session)
        // the entry list doesn't change (the recapture replaces A's entry in place), so wait for the write
        // to settle by the byte total the tier reports: A's entry grows from the 1024-cell head to the
        // 3072-cell whole stream while B's stays - the tier's bytes rise by the difference
        const uint64_t grown_from = c.spill_bytes();
        bool grown = false;
        for (int i = 0; i < 200 && !grown; ++i) {
            grown = c.spill_bytes() > grown_from;
            if (!grown) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(grown && c.spilled() == 2,
              "7: the grown recapture replaced the frozen head (same two chats, A's entry now whole)");
        check(c.pool_consistent(), "7: pool consistent through the recapture (capture-owned buffers)");
        // switch away and back with a GROWN prompt: the entry's end checkpoint (kCells) serves a longer
        // request at kCells.  A re-sent prompt would cap at the mid checkpoint by the engine's "one token
        // always left to process" rule, so the grown request is what shows the depth.  Had the frozen head
        // stood (no recapture), the deepest checkpoint would be kMid and this resume would fall back to it
        a_grown = a;   // same conversation, one more turn: the prompt grows
        for (int64_t i = kCells; i < kCells + 512; ++i) a_grown.push_back(100 + i % 7);
        const int64_t deep = c.begin(a_grown, {}, 0, 0, nullptr, chat7, "frozen-chat");
        check(deep == kCells,
              "7: A's grown prompt continues at the recaptured depth (the conversation is live in its session)");
        // and the shutdown capture of the live session carries identity: after a restart the entry is named
        // (index chat=/revision), not the anonymous line the old persist_on_stop wrote
    }   // ~Fake: persist_on_stop captures the live A (named now) and the parked B
    {
        Fake c2(0);
        c2.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("disk-first", true, std::nullopt, m, pw);
            return p;
        }();
        c2.spill_fp = fp_of("model-7\nkv=fake\n");
        c2.spill_dir = frozen;
        c2.spill_cap = 2u << 30;
        c2.spill_min_free = 0;
        check(c2.spill_open() >= 2, "7: the restart lists the shutdown captures (A grown-named, B)");
        const std::string labels = c2.spill_chat_labels();
        check(labels.find("frozen-chat") != std::string::npos,
              "7: the shutdown capture of a live session carries its chat identity across the restart");
        const int64_t deep = c2.begin(a_grown, {}, 0, 0, nullptr, std::string(64, 'a'), "frozen-chat");
        check(deep == kCells && c2.restore_source() == 2,
              "7: after the restart A still restores at the grown depth - automatic recovery, no deletion");
        check(c2.pool_consistent(), "7: pool consistent on the restarted cache");
    }

    // 8. an incomplete prefill never supersedes a valid snapshot: put()'s completeness gate, both directions.
    // The gate reads the capture's own expectation (begin's prompt length): a refusal capture whose stream
    // stops short of the prompt it served is a truncated head, and it must not bury an entry that holds at
    // least as much of the stream.  Driven through the park-refusal path directly (disk-first): a first
    // capture of a short prompt stands, and a later truncated head of the same chat is dropped unwritten.
    const std::string gate = test_dir("partial-gate").string();
    const std::string chat8(64, 'c');
    {
        Fake c(0);
        c.disk_policy = [] {
            ConversationDiskPolicy p;
            int64_t m = 0;
            bool pw = false;
            p.configure("disk-first", true, std::nullopt, m, pw);
            return p;
        }();
        c.spill_fp = fp_of("model-8\nkv=fake\n");
        c.spill_dir = gate;
        c.spill_cap = 2u << 30;
        c.spill_min_free = 0;
        c.spill_open();
        const auto a = ids_a();
        // first: A's whole stream captured at vacate (the refusal capture of a completed feed: the stream
        // reaches the prompt's end, complete against its own expectation)
        check(c.begin(a, {}, 0, 0, nullptr, chat8, "gate-chat") == 0, "8: A starts named");
        c.set(0, a.data(), kMid);
        c.checkpoint(kMid);
        c.set(kMid, a.data() + kMid, kCells - kMid);
        c.checkpoint(kCells);   // complete: stream == prompt's end
        check(c.begin(ids_b(), {}, 0, 0, nullptr) == 0, "8: B starts (A's vacate: the whole-stream capture)");
        bool whole = false;
        for (int i = 0; i < 200 && !whole; ++i) {
            whole = c.spilled() > 0;
            if (!whole) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(whole, "8: the complete capture reached the tier");
        // then: A resumes with a GROWN prompt and is cut short mid-feed; its vacate's refusal capture is
        // PARTIAL against that longer prompt (expected 3583, stream 3072) and shorter than the entry's
        // stream: put()'s gate must drop it unwritten.  The discrimination is the next grown request: if
        // the entry still holds the whole stream its end checkpoint (3072) serves the longer prompt to
        // 3072; had the truncated head replaced the entry, the deepest checkpoint left would be 1024 and
        // the resume would fall to the mid point (the production freeze: 258,048 of a 660K conversation)
        std::vector<int64_t> a2 = a;   // same conversation, one more turn: the prompt grows
        for (int64_t i = kCells; i < kCells + 512; ++i) a2.push_back(100 + i % 7);
        check(c.begin(a2, {}, 0, 0, nullptr, chat8, "gate-chat") == kCells,
              "8: A resumes at the whole entry's end checkpoint (the gate's baseline)");
        c.checkpoint(kCells);   // fed no further: the new 512 cells stay unread when the vacate comes
        check(c.begin(ids_b(), {}, 0, 0, nullptr) >= 0,
              "8: switch away: the mid-feed refusal capture (partial against the longer prompt)");
        // the tier must still hold the WHOLE stream: the grown prompt's next request resumes at its end
        const int64_t deep = c.begin(a2, {}, 0, 0, nullptr, chat8, "gate-chat");
        check(deep == kCells && c.spilled() == 1,
              "8: the partial capture never buried the complete snapshot (grown resume kept its depth, "
              "the truncated head left no entry of its own)");
        // the gate's other direction, through the refusal path: the same chat's NEXT capture, complete
        // against a longer prompt it fully fed, replaces the entry (the supersession an older build could
        // not do honestly: the new capture's stream reaches the prompt it served, so what it retires
        // offered nothing deeper).  Asserted by the following request's resume depth, not by bytes or
        // checkpoint counts - the chain cap reshuffles the grid, so only the depth is a stable measure
        std::vector<int64_t> a3 = a2;
        for (int64_t i = kCells + 512; i < kCells + 1024; ++i) a3.push_back(100 + i % 7);
        const int64_t resumed2 = c.begin(a3, {}, 0, 0, nullptr, chat8, "gate-chat");
        check(resumed2 == kCells, "8: A resumes at the entry's end checkpoint to feed the grown prompt");
        c.set(resumed2, a3.data() + resumed2, kCells + 1023 - resumed2);
        c.checkpoint(kCells + 1023);   // complete against a3: the recapture replaces the entry in place
        check(c.begin(ids_b(), {}, 0, 0, nullptr) >= 0, "8: switch away (A's complete grown capture queued)");
        for (int i = 0; i < 200; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        const int64_t deepest = c.begin(a3, {}, 0, 0, nullptr, chat8, "gate-chat");
        check(deepest == kCells + 1023 && c.restore_source() == 2,
              "8: the complete grown capture superseded the entry (deeper disk resume: 4095 of 4096)");
        check(c.pool_consistent(), "8: pool consistent through the gated supersession");
    }

    // 9. RAM park deduplication: one canonical entry per identified conversation.  In a one-session engine
    // the park cycles a single copy per chat (begin() takes the parked copy out before the session vacates
    // its own), so duplicates appear when a conversation lives in one session while an older copy sits in
    // the park - the shape multi-session serve produces, and the 2026-11-28 bd2d440f case: four entries for
    // one chat, the slot cap filled, an 8.4 GiB prewarmed chat evicted at 42% byte occupancy.  The matcher
    // must rank the deeper stream over the kind, and the park must not hold two copies of one chat.
    {
        const std::string dedup_dir = test_dir("dedup").string();
        const std::string chatA(64, '8'), chatB(64, '7');
        const auto a = ids_a(), b = ids_b();
        auto feed = [](Fake& c, const std::vector<int64_t>& ids) {
            c.set(0, ids.data(), kMid);
            c.checkpoint(kMid);
            c.set(kMid, ids.data() + kMid, (int64_t) ids.size() - kMid);
            c.checkpoint((int64_t) ids.size());
        };
        {
            // 9a. one session, plain alternation: the cycle must stay clean - one parked copy at a time,
            // every resume from RAM, nothing evicted, the tier untouched by the switches
            Fake c(kParkBudget2);
            ConversationDiskPolicy policy;
            int64_t park_mib = kParkBudget2 >> 20;
            bool prewarm = false;
            check(policy.configure("hybrid", true, std::nullopt, park_mib, prewarm) == nullptr,
                  "9a: hybrid configures");
            c.disk_policy = policy;
            c.spill_fp = fp_of("model-9a\nkv=fake\n");
            c.spill_dir = dedup_dir;
            c.spill_cap = 1u << 30;
            c.spill_min_free = 0;
            check(c.spill_open() == 0, "9a: tier starts empty");
            check(c.begin(a, {}, 0, 0, nullptr, chatA, "dedup-a") == 0, "9a: A starts");
            feed(c, a);
            check(c.begin(b, {}, 0, 0, nullptr, chatB, "dedup-b") == 0, "9a: B starts (A vacates)");
            feed(c, b);
            for (int round = 0; round < 3; ++round) {
                // the fake engine runs with whole_prompt off, so begin caps the match at ids.size()-1 and
                // the RAM resume lands on the mid checkpoint - the same depth case 5 asserts for a parked
                // conversation continued in RAM
                check(c.begin(a, {}, 0, 0, nullptr, chatA, "dedup-a") == kMid && c.restore_source() == 1,
                      "9a: A back from the park (RAM)");
                feed(c, a);
                check(c.begin(b, {}, 0, 0, nullptr, chatB, "dedup-b") == kMid && c.restore_source() == 1,
                      "9a: B back from the park (RAM)");
                feed(c, b);
                const auto st = c.state();
                check(st.parked == 1 && st.evictions == 0, "9a: the cycle holds one copy, evicts nothing");
            }
            check(c.spilled() == 0, "9a: the switches wrote no snapshot");
            check(c.pool_consistent(), "9a: pool consistent through the cycle");
        }
        {
            // 9b. two sessions: A in the park beside A in a session.  The matcher must rank the deeper
            // stream; the park must not keep a second copy of a chat whose canonical entry is live.
            Fake c(kParkBudget2, 2);   // the park holds two by bytes; Fake's park has no slot cap (slots 0)
            ConversationDiskPolicy policy;
            int64_t park_mib = kParkBudget2 >> 20;
            bool prewarm = false;
            check(policy.configure("hybrid", true, std::nullopt, park_mib, prewarm) == nullptr,
                  "9b: hybrid configures");
            c.disk_policy = policy;
            c.spill_fp = fp_of("model-9b\nkv=fake\n");
            c.spill_dir = dedup_dir;
            c.spill_cap = 1u << 30;
            c.spill_min_free = 0;
            check(c.spill_open() == 0, "9b: tier starts empty");
            check(c.begin(a, {}, 0, 0, nullptr, chatA, "dedup-a") == 0, "9b: A starts (s0)");
            feed(c, a);
            check(c.begin(b, {}, 0, 0, nullptr, chatB, "dedup-b") == 0, "9b: B starts (s1)");
            feed(c, b);
            check(c.state().parked == 0, "9b: both chats live in their sessions: nothing parked yet");
            // a third chat takes one session: its conversation vacates into the park
            std::vector<int64_t> ids_d;
            for (int64_t i = 0; i < kCells; ++i) ids_d.push_back(700 + i % 5);
            check(c.begin(ids_d, {}, 0, 0, nullptr, std::string(64, '6'), "dedup-d") == 0,
                  "9b: D starts: one session's chat vacates to the park");
            feed(c, ids_d);
            // the parked copy is one of the two chats displaced into D's session choice; assert it is
            // exactly one entry and that it names a real chat, not a count of who
            check(c.state().parked == 1, "9b: exactly one copy parked");
            // the park holds a copy of some chat; A's own session still holds A.  The matcher must rank
            // the deeper stream (A's session copy) over the park copy of another chat's lineage: A
            // continues in its session, and the resume depth is A's mid checkpoint (the fake engine's
            // whole_prompt is off, so begin caps the match at ids.size()-1 and the end checkpoint is out
            // of reach - the same 1024 every RAM resume in this test gives)
            check(c.begin(a, {}, 0, 0, nullptr, chatA, "dedup-a") == kMid && c.restore_source() == 1,
                  "9b: A continues in its session (RAM)");
            feed(c, a);
            check(c.begin(a, {}, 0, 0, nullptr, chatA, "dedup-a") == kMid && c.restore_source() == 1,
                  "9b: A again: still one canonical copy");
            feed(c, a);
            {
                const auto st = c.state();
                check(st.parked == 1 && st.evictions == 0, "9b: repeated requests add no park copy");
                const auto ids = c.parked_chat_ids();   // one entry, whichever chat it holds
                check(ids.size() == 64, "9b: the park names one chat");
            }
            // the grown A: its stream replaces the shallower copy wherever that stands - the park entry
            // count must not grow when A vacates deeper
            // the grown A: begin() cuts a taken conversation at its resume point, so the deeper stream must
            // be fed on top of A where A stands - its session.  Then a switch to B (whose copy sits in the
            // park) displaces A: its grown copy vacates into the park, superseding nothing of its own chat
            // (B's copy stands beside it: different chat), and the next A2 request resumes from the park's
            // grown entry.  Expected state before the switch: s0=D, s1=A, park=[B] (observed by dump)
            std::vector<int64_t> a2 = a;
            for (int64_t i = kCells; i < kCells + 512; ++i) a2.push_back(100 + i % 7);
            const int64_t grown_at = c.begin(a2, {}, 0, 0, nullptr, chatA, "dedup-a");
            // A stands in its session at 3072 with an end checkpoint there: a2 (3584 cells) continues it at
            // that end - begin caps the match at ids.size()-1, and 3072 is under it
            check(grown_at == kCells, "9b: A2 continues A's session from its end checkpoint");
            c.set(grown_at, a2.data() + grown_at, (int64_t) a2.size() - grown_at);
            c.checkpoint((int64_t) a2.size());
            // choose_start gives a fresh request the SMALLEST session, so A (the largest) is only displaced
            // once D's stream passes it: grow D to 3584, then a fresh E takes A's session - and A's grown
            // copy, with its end checkpoint at 3584, enters the park as A's single canonical entry
            check(c.begin(ids_d, {}, 0, 0, nullptr, std::string(64, '6'), "dedup-d") >= 0,
                  "9b: D continues in its session (no vacate)");
            c.set(kMid, ids_d.data() + kMid, kCells - kMid);
            c.checkpoint(kCells);
            for (int64_t i = kCells; i < kCells + 512; ++i) ids_d.push_back(700 + i % 5);
            c.set(kCells, ids_d.data() + kCells, 512);
            c.checkpoint((int64_t) ids_d.size());
            std::vector<int64_t> ids_e;
            for (int64_t i = 0; i < kCells; ++i) ids_e.push_back(900 + i % 3);
            check(c.begin(ids_e, {}, 0, 0, nullptr, std::string(64, '5'), "dedup-e") >= 0,
                  "9b: E starts: A's session (the smaller now) gives way");
            feed(c, ids_e);
            {
                const auto st = c.state();
                check(st.parked == 2 && st.evictions == 0,
                      "9b: the park holds exactly two: B's copy and A's grown entry");
                const std::string labels = c.parked_chat_labels();
                check(labels.find(":dedup-a:57536") != std::string::npos,
                      "9b: A stands in the park once, at the grown byte size (3584x16 + 3x64)");
                check(labels.find(":dedup-b:49280") != std::string::npos,
                      "9b: and B once, at its own size - no chat doubled");
            }
            const int64_t deep_at = c.begin(a2, {}, 0, 0, nullptr, chatA, "dedup-a");
            // begin() caps the match at ids.size()-1 (3583 for a2): the grown entry's checkpoint at 3584
            // stands above the cap, so the resume depth is 3072 - deeper than the 1024 any shallower copy
            // could ever offer, and from the park: the canonical entry served it
            check(deep_at == kCells && c.restore_source() == 1,
                  "9b: the grown canonical entry served the deeper resume (3072 from the park)");
            check(c.pool_consistent(), "9b: pool consistent: retired buffers given back exactly once");
        }
        {
            // the tier saw nothing from the switches or retirements: they free RAM, they do not write files
            Fake c2(kParkBudget2);
            c2.disk_policy = [] {
                ConversationDiskPolicy p;
                int64_t m = 0;
                bool pw = false;
                p.configure("hybrid", true, std::nullopt, m, pw);
                return p;
            }();
            c2.spill_fp = fp_of("model-9b\nkv=fake\n");   // 9b's fingerprint: its shutdown saves are listable
            c2.spill_dir = dedup_dir;
            c2.spill_cap = 1u << 30;
            c2.spill_min_free = 0;
            // 9b persisted four chats (A, B, D, E - two sessions and two park copies); the point of this
            // open is one entry per chat, never a pile of duplicate generations of one
            const size_t listed = c2.spill_open();
            check(listed == 4, "9: the tier lists one entry per chat, no duplicate generations");
        }
    }

    if (g_fail) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
