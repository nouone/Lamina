// include/lamina/core/conversation_spill.hpp - the disk tier under the prompt cache's RAM park.
//
// A parked conversation the RAM park evicts, refuses, or sheds is written to NVMe and read back when a request
// continues it, so a restart - or a conversation longer than the RAM budget - does not cost a full prompt read.
// The tier stores everything a parked conversation holds in host memory (conversation_cache.hpp's `Seq` image):
// its exact token ids and image keys, its checkpoint chain's buffers, and its K/V cell copy.  Token ids alone
// would still require recomputing the conversation.
//
// Identity: a file is usable only under the fingerprint it was written with - the model's shards (path, size,
// mtime), their geometry, the KV format, the rope configuration, the checkpoint and K/V layouts and the engine
// version.  A model, quantization, --kv, rope or engine change invalidates every entry automatically.  Matching
// an incoming prompt still runs the RAM park's rule on the stored tokens (reusable()): conversation ids are at
// most hints, the token prefix is the identity.
//
// Files: one per conversation - `<prefix>-<chat name>-<hash8>.spill` for a chat the client named, `<prefix>-
// <hash8>.spill` for an identified but unnamed one, `<prefix>-<serial>.spill` for a legacy identity-free entry.
// The name is the client's conversation id sanitized to [A-Za-z0-9_-] and capped at 64 chars; the hash suffix
// keeps it resolvable (old full-hash names still match; a hash8 collision is decided by the full hash in the
// index).  A file is written under a temporary name and renamed (an entry exists only once it is complete),
// every region CRC'd, and a trailing record naming the file's own length - an interrupted write leaves a file
// the reader rejects, and the next start removes it.  `index.txt` mirrors the entries (one line per written
// file); a line whose file is gone or unreadable-by-header is dropped at open.
//
// Budgets: the tier holds at most `cap` bytes and keeps `min_free` bytes free on its volume; a write reserves its
// estimate first (SpillBudget, after Niko1221/Strata's conversation_spill.hpp).  The cost rule (SpillCost) skips
// conversations whose re-read is cheaper than the disk round trip - measured as the engine runs.
//
// CPU-only and lock-guarded, so the serialization, validation, budget and eviction policy are testable without a
// device; `PromptCache` keeps the checkpoint/K/V allocator on its own thread and only hands snapshots in and out.
#pragma once

#include "lamina/core/conversation_cache.hpp"
#include "lamina/platform/spill.hpp"

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <functional>
#include <optional>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <cstring>

namespace lamina::core {

/// Page-aligned host memory for the K/V copies the tier reads and writes (direct I/O refuses anything else):
/// the same allocator the prompt cache's parked copies use (lamina/platform/spill.hpp).
template <class T>
struct SpillAllocator {
    using value_type = T;
    T* allocate(size_t n) {
        void* p = lamina::platform::spill_alloc(n * sizeof(T));
        if (p == nullptr) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) { lamina::platform::spill_free(p); }
    bool operator==(const SpillAllocator&) const { return true; }
    bool operator!=(const SpillAllocator&) const { return false; }
};
using SpillKv = std::vector<uint8_t, SpillAllocator<uint8_t>>;

/// A snapshot's K/V image: spill_alloc'd memory, either freshly read (the reader's buffer) or adopted whole
/// (a parked conversation's own copy, handed over without a second peak of the same gigabytes).  `drop`, when
/// set, runs before the buffer is freed (an engine releasing the device-side record of the copy).
struct KvImage {
    std::unique_ptr<uint8_t[], KvFree> buf;
    size_t bytes = 0;
    KvImage() = default;
    KvImage(KvImage&&) = default;
    KvImage& operator=(KvImage&&) = default;
    KvImage(const KvImage&) = delete;
    KvImage& operator=(const KvImage&) = delete;
    uint8_t* data() { return buf.get(); }
    const uint8_t* data() const { return buf.get(); }
    size_t size() const { return bytes; }
    bool empty() const { return bytes == 0; }
    operator bool() const { return bytes != 0; }
    void reset() { buf.reset(); bytes = 0; }
    /// A fresh spill_alloc'd copy of `src`.
    void assign(const uint8_t* src, size_t n) {
        reset();
        if (!n) return;
        buf = std::unique_ptr<uint8_t[], KvFree>((uint8_t*) lamina::platform::spill_alloc(n),
                                                 KvFree{[](void*, uint8_t* p) { lamina::platform::spill_free(p); }, nullptr});
        if (!buf) throw std::bad_alloc();
        bytes = n;
        std::memcpy(buf.get(), src, n);
    }
    /// Take an existing spill_alloc'd buffer (its deleter already carries the engine's kv_drop, as the
    /// park's copies do): the bytes move, nothing is copied.
    void adopt(std::unique_ptr<uint8_t[], KvFree>&& b, size_t n) {
        reset();
        buf = std::move(b);
        bytes = n;
    }
    /// Read `n` bytes into a fresh buffer (the reader fills it in place afterwards).
    void reserve_fresh(size_t n) {
        reset();
        if (!n) return;
        buf = std::unique_ptr<uint8_t[], KvFree>((uint8_t*) lamina::platform::spill_alloc(n),
                                                 KvFree{[](void*, uint8_t* p) { lamina::platform::spill_free(p); }, nullptr});
        if (!buf) throw std::bad_alloc();
        bytes = n;
    }
    /// A fresh buffer of `n` bytes, every one `v` (test fixtures and small synthetic conversations).
    void fill(size_t n, uint8_t v) {
        reserve_fresh(n);
        if (n) std::memset(buf.get(), v, n);
    }
    uint8_t& operator[](size_t i) { return buf[i]; }
    uint8_t operator[](size_t i) const { return buf[i]; }
    bool operator==(const KvImage& o) const {
        return bytes == o.bytes && (bytes == 0 || std::memcmp(buf.get(), o.buf.get(), bytes) == 0);
    }
};

/// The engine's identity for persisted sequence state.  Anything that changes the bytes of a checkpoint or of a
/// K/V cell copy, or their meaning, must change this: a mismatch is rejected at open and at read.
struct SpillFingerprint {
    std::string text;    // canonical, human-readable (the index's fingerprint column quotes it)
    uint64_t hash = 0;   // FNV-1a 64 of text; 0: unset

    static uint64_t hash_text(const std::string& s);
    bool valid() const { return hash != 0; }
};

/// A parked conversation as the disk tier stores it: the host-side image of `Seq`, owning its buffers.
struct SpillSnapshot {
    std::vector<int64_t> tokens;
    std::vector<ImgKey> imgs;
    std::vector<int64_t> ckpt_pos;                 // ascending, like Seq::ckpts
    std::vector<std::vector<uint8_t>> ckpts;       // one session_ckpt buffer each
    KvImage kv;                       // the K/V copy, `kv_bytes` of it
    int64_t kv_cells = 0;
    std::string chat;                       // the identity's full SHA-256 hex (64 chars), unchanged
    std::string chat_name;                  // the client's own conversation id, verbatim (sanitized for the
                                            // filename at save time; empty: no client id was given)
    uint64_t revision = 0;
    uint64_t previous_serial = 0;
    /// The prompt this capture's conversation was serving when it was taken: the cell count the request fed to the
    /// engine (SequenceCache::begin's ids.size()).  put()'s completeness rule compares it with the saved stream:
    /// a capture whose stream stops short of the prompt it was serving is an incomplete prefill - the engine had
    /// not read the whole conversation into the session when the park-refusal capture fired - and it must not
    /// supersede a complete snapshot of the same chat.  It is not stored in the file or the index (the format and
    /// index v2 are unchanged): the marker's effect is durable through the rule itself, and every restore's
    /// match_report already shows the saved-vs-incoming lengths.  0: no expectation known (a shutdown capture,
    /// a park eviction): completeness cannot be judged, and the entry stands as a normal one.
    int64_t expected_cells = 0;
    uint64_t bytes() const;
};

/// The RAM-resident half of a tier entry: everything matching needs (the park's rule on the stored tokens) plus
/// the file's location and size.  `reusable_parts()` matches it; the checkpoint positions are its own, no buffers.
struct SpillEntry {
    uint64_t serial = 0;
    std::filesystem::path file;
    std::string file_key;
    uint64_t bytes = 0;
    std::vector<int64_t> tokens;
    std::vector<ImgKey> imgs;
    std::vector<int64_t> ckpt_pos;   // ascending
    int64_t kv_cells = 0;
    uint64_t kv_bytes = 0;
    uint64_t stamp = 0;              // the tier's clock at its last use (the LRU's ordering)
    uint64_t idle_at = 0;            // wall-clock seconds when the idle timer last reset (first save, or a
                                     // successful reuse by a user request; 0: unknown, never expires)
    std::string chat;
    std::string chat_name;         // the sanitized client conversation id the filename's readable part carries
    uint64_t revision = 0;
    uint64_t idle_expiry = 0;        // the expiry in force when the timer last reset (0: none): a snapshot the
                                     // save-time rule already saw past its expiry retires when a request meets it
};

/// What the tier holds and has promised: `used` + `reserved` never pass `cap` (Strata's SpillBudget).
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    void finish(uint64_t reserved_n, uint64_t written) {   // a write ended: its reservation goes; `written` stays
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    void drop(uint64_t n) { used -= n < used ? n : used; }
    bool over() const { return used + reserved > cap; }
};

/// Whether a conversation is worth writing: re-reading its prompt must cost more than the disk round trip, with a
/// margin.  The speeds are this engine's own, learned as it runs (defaults: 2K prompt tok/s, 1 GB/s each way -
/// a mid-range card and NVMe).  The prompt speed blends only passes of at least kMinTokens fresh tokens, so a
/// request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
};

// The snapshot file's format (little-endian, all sizes bounded by the file's own length):
//   header : magic u32, format u32, fingerprint hash u64, fp text length u32, fp text
//   items  : repeated {tag u32, length u32, crc32 u32, bytes} - see conversation_spill.cpp
//   trailer: magic u32, u64 file length, u64 hash of the item stream
constexpr uint32_t kSpillMagic = 0x4C535031u;   // "1PSL"
// V1 uses IEEE CRC32 per payload and FNV-1a over the payload stream.
// V2 uses CRC32C per payload and FNV-1a over the ordered item headers.
// V3 stores its large K/V image in one aligned span. Payloads have no checksum.
constexpr uint32_t kSpillFormat = 3;

/// Writes `snap` to `path` atomically (a `.tmp` sibling, flushed, then renamed).  `written`: the file's bytes.
bool spill_write_file(const std::filesystem::path& path, const SpillSnapshot& snap, const SpillFingerprint& fp,
                      uint64_t& written, std::string& err);
/// Reads it back under `fp` and the file's own bounds: false (entry unusable) on a wrong magic, format,
/// fingerprint, checksum, truncated or over-large region.  `read`: bytes consumed.
using SpillReadProgress = std::function<void(uint64_t, uint64_t)>;

bool spill_read_file(const std::filesystem::path& path, const SpillFingerprint& fp, SpillSnapshot& snap,
                     uint64_t& read, std::string& err, const SpillReadProgress& progress = {});
/// A file's header only: its fingerprint hash and text length, for index validation at open.
bool spill_read_header(const std::filesystem::path& path, uint64_t& fp_hash, uint64_t& fp_text_len, std::string& err);

/// The tier's clock, shared by the park's stamps so a RAM hit and a disk hit age together.
uint64_t spill_tick();

/// Wall-clock seconds since the epoch: the idle timers' unit, stable across restarts.
uint64_t now_epoch();

/// The disk tier: entries listed in RAM, snapshots on NVMe, one lock around the list and the budget (files are
/// written and read outside it).  open() reads index.txt, drops stale lines, and removes files no line names and
/// files whose header does not match `fp` - so an interrupted write, a corrupted file or a changed model all
/// resolve themselves at start.
class ConversationSpill {
public:
    ConversationSpill();
    ~ConversationSpill();
    ConversationSpill(const ConversationSpill&) = delete;
    ConversationSpill& operator=(const ConversationSpill&) = delete;

    /// Returns how many entries were listed.  A directory that cannot be made, or a fingerprint that is unset,
    /// leaves the tier off.  Files with a foreign fingerprint are removed: the model changed, they are dead.
    /// `idle_expiry_s`: snapshots whose idle timer (reset by first save and by each successful reuse) passed
    /// this many seconds ago are removed at open and hidden from matching and pre-warm; 0: they never expire.
    size_t open(const std::filesystem::path& dir, const std::string& file_prefix, const SpillFingerprint& fp,
                uint64_t cap, uint64_t min_free_bytes, std::string& err, uint64_t idle_expiry_s = 0);
    void close();
    bool enabled() const;
    uint64_t cap() const;
    uint64_t bytes() const;
    size_t size() const;
    /// How many distinct chats the listed entries describe: several files can be states of one conversation,
    /// each a prefix-extended copy of an earlier one (size() >= conversations()).
    size_t conversations() const;
    uint64_t evictions() const;
    /// The bytes the LRU evictions gave back to the budget (the shutdown report's "reclaimed" line).
    uint64_t reclaimed_bytes() const;
    /// Older generations of chats retired when their newer snapshots committed (the shutdown report's
    /// "retired" line): not evictions - the space went to the same conversation's newer snapshot.
    size_t replacements() const;
    /// Entries rejected at open or on read: corrupted, interrupted, foreign, orphaned.
    size_t invalidations() const;
    /// Entries removed because their idle timer expired, at open or when a request met them.
    size_t expirations() const;
    SpillCost& cost();
    const SpillCost& cost() const;

    /// Writes `snap` as an entry (its serial in `serial_out`).  false: off, over the whole tier, not worth it,
    /// out of room after evicting, or the write failed (nothing of it is left on disk then).  Evicts the least
    /// recently used entries to fit, and refuses while the volume would fall under `min_free`.  `wrote_out`, when
    /// given, reports whether a file was actually written: an entry already on disk unchanged is a dedup hit, and
    /// it counts as saved while moving no bytes and taking no time -- a caller reporting progress needs to tell
    /// the two apart.
    /// Writes `snap` as an entry (its serial in `serial_out`).  false: off, over the whole tier, not worth it,
    /// out of room after evicting, or the write failed (nothing of it is left on disk then).  Evicts the least
    /// recently used entries to fit, and refuses while the volume would fall under `min_free`.  `wrote_out`, when
    /// given, reports whether a file was actually written: an entry already on disk unchanged is a dedup hit, and
    /// it counts as saved while moving no bytes and taking no time -- a caller reporting progress needs to tell
    /// the two apart.  The entry's own bytes are reported through `bytes_out`.
    /// Shutdown passes `prefer_capture` to replace a different disk generation with a complete resident capture.
    bool put(const SpillSnapshot& snap, uint64_t* serial_out, std::string& err,
             const std::function<void()>& before_write = {}, bool* wrote_out = nullptr,
             uint64_t* bytes_out = nullptr, bool prefer_capture = false);
    // Set before opening the tier. A disengaged result marks the start, zero marks a failed
    // write, and a positive result is the committed file size. Anonymous snapshots have no pill.
    using WriteObserver = std::function<void(const std::string&, const std::string&, std::optional<uint64_t>)>;
    void set_write_observer(WriteObserver observer);
    bool has_snapshot(const Seq& seq) const;
    uint64_t restore_bytes(uint64_t serial, uint64_t checkpoint_bytes) const;
    /// The best prefix the tier's stubs give the prompt (the park's rule; ties prefer the newest).  -1: none.
    int64_t best(const std::vector<int64_t>& ids, const std::vector<ImgKey>& imgs) const;
    /// The entry holding that best prefix (its serial; 0: none).
    uint64_t best_serial(const std::vector<int64_t>& ids, const std::vector<ImgKey>& imgs) const;
    /// Diagnostics (the pre-merge begin() log_match, restored): one line per tier entry that could serve
    /// this prompt - serial, file, saved tokens/images, identity (chat hash tail + client name), the raw
    /// token prefix, the image-checked prefix, and the checkpoint the match selects.  `min_prefix`: entries
    /// matching less are skipped.  `diverge`: when set and an entry wins (its serial == the best match),
    /// compares the entry's saved token stream with `ids` cell by cell and appends the first divergence
    /// report - the evidence for a snapshot whose stored stream went stale inside a reused prefix.
    std::string match_report(const std::vector<int64_t>& ids, const std::vector<ImgKey>& imgs,
                             int64_t min_prefix, bool diverge) const;
    /// Reads the entry back and removes it (one restore per file: it becomes a RAM conversation again).
    /// false: gone or unreadable - the entry is dropped either way, and the caller falls back to re-processing.
    bool take(uint64_t serial, SpillSnapshot& snap, uint64_t* read_bytes, std::string& err);
    /// Read a snapshot while retaining its disk copy.
    bool read(uint64_t serial, SpillSnapshot& snap, uint64_t* read_bytes, std::string& err,
              const SpillReadProgress& progress = {});
    /// A user request reused this conversation's cached state: its LRU stamp and its idle timer both reset.
    /// (Startup pre-warm reads without touching, so priming leaves the timer alone.)
    /// A serial the index no longer holds is a silent no-op: within a process the tier's serials only
    /// grow, so a fetched conversation's serial can never touch a different entry.
    void touch(uint64_t serial);
    /// The entry's idle timer, 0: none/expired-gone/untracked.  For the park's reuse bookkeeping.
    uint64_t idle_at(uint64_t serial) const;
    /// The expiry in force at the entry's last timer reset (0: none).
    uint64_t entry_idle_expiry(uint64_t serial) const;
    /// Whether this entry's idle timer reads expired right now (false: unknown, or expiry is off).
    bool expired(uint64_t serial) const;
    /// If this entry's idle timer reads expired, drop it and its file (counting the expiration): the runtime
    /// retirement step, idempotent.  true: the entry is gone (dropped now, already gone, or never listed).
    bool drop_if_expired(uint64_t serial);
    /// Drops the entry and its file without reading it.
    bool drop(uint64_t serial);
    /// Drops every entry and its files (after poisoned state: nothing persisted is trustworthy).
    size_t clear();
    /// Frees the tier to `cap` by evicting the least recently used entries.
    size_t enforce();
    /// The file bytes an incoming snapshot needs, reserved before writing (payload plus its own records).
    static uint64_t snap_bytes(const SpillSnapshot& s);
    /// Copies a parked `Seq` into a snapshot (its buffers: ckpt_bytes each, kv its own size).
    /// `steal_kv` (the park's own copy, about to be released or already leaving): the K/V buffer moves into
    /// the snapshot without a copy - no second peak of the same gigabytes.  The Seq is left with no K/V copy
    /// and `kv_bytes` 0; a caller that cannot hand the snapshot over must adopt the buffer back.
    SpillSnapshot snapshot_of(const Seq& s, uint64_t ckpt_bytes) const;
    SpillSnapshot snapshot_of(Seq& s, uint64_t ckpt_bytes, bool steal_kv) const;
    /// The listed entries (copies), for ranking and pre-warm.
    std::vector<SpillEntry> entries() const;

private:
    struct Impl;
    Impl* impl_;
};

/// Writes snapshots off the inference thread. If the bounded queue fills, callers skip new snapshots.
class SpillWriter {
public:
    static constexpr size_t kQueue = 2;
    explicit SpillWriter(std::function<void(const SpillSnapshot&)> write, uint64_t byte_budget = 0);
    bool can_accept(uint64_t bytes) const;
    ~SpillWriter();
    SpillWriter(const SpillWriter&) = delete;
    SpillWriter& operator=(const SpillWriter&) = delete;

    bool push(SpillSnapshot&& s);
    void discard_queued();
    void stop_and_drain();

private:
    void run();
    std::function<void(const SpillSnapshot&)> write_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<SpillSnapshot> queue_;
    bool stop_ = false;
    uint64_t byte_budget_ = 0;
    uint64_t in_flight_bytes_ = 0;
    bool can_accept_locked(uint64_t bytes) const;
    std::thread th_;
};

}  // namespace lamina::core
