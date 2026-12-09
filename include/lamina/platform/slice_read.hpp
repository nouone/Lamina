// include/lamina/platform/slice_read.hpp - a model file read in large pieces: runs of equal slices of a file copied to
// places a stride apart, past the OS file cache or through it, on several threads.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace lamina::platform {

/// `count` consecutive slices of `bytes` each from `offset` in the file at `path`, slice i copied to
/// base(group) + dst_off + i * stride, or with `places` to places[i] + dst_off (the group's base asked for all the
/// same: it may wait for the places to be made)
struct SliceRun {
    std::string path;
    uint64_t offset = 0, bytes = 0, dst_off = 0, stride = 0;
    int64_t count = 0;
    int group = 0;
    uint8_t* const* places = nullptr;
};

/// The runs read on `threads` threads in pieces of about `piece` bytes (whole slices), in the runs' order.  `uncached`:
/// past the OS file cache (unbuffered reads on Windows; on Linux each piece's pages dropped from the cache once read),
/// else through it.  `base(group)` is asked before each piece and returns where the group's places start (it may wait
/// for them; null: the read stops and fails).  `seconds`, if set, gets the time the reads took.  `done(group)`, if set,
/// is called once every piece of the group's runs is in place, on the thread that read its last (the groups in no
/// fixed order).
/// The pieces through the OS file cache: each is read into a thread's buffer and copied out of it, fastest at a few
/// MiB (this PC: Inkling 2's dense weights and experts at 14-15 GiB/s against 7.5-9.5 at 32 MiB, 12.5-13.3 at 1;
/// Flash-Next's experts at 9.4-9.6 against 7.5).
constexpr uint64_t kCachedPiece = (uint64_t) 2 << 20;
/// Past the cache the drive sets the rate: 8 to 64 MiB within 2% from a file in large extents, and from one in some
/// 150,000 (Hy4-flash's 105 GB shard here) 32 MiB 5% faster than 8.
constexpr uint64_t kUncachedPiece = (uint64_t) 32 << 20;
bool read_slices(const std::vector<SliceRun>& runs, int threads, bool uncached, uint64_t piece,
                 const std::function<uint8_t*(int)>& base, std::string& err, double* seconds = nullptr,
                 const std::function<void(int)>& done = nullptr);

/// A file read at given offsets by several threads at once, past the OS file cache (`uncached`: unbuffered reads, on
/// Windows through an aligned buffer of the calling thread's own; on Linux the pages dropped from the cache once read)
/// or through it.  A read takes a handle no other read holds (one is opened where none is free: under Windows a
/// synchronous handle's reads are serialized, and an overlapped one's cached reads leave the cache manager's fast path
/// where the pages wait on the standby list); none is held before the first read or after release().  Moves, does not
/// copy; released and closed while nothing reads.
class FileAt {
public:
    FileAt() = default;
    ~FileAt() { close(); }
    FileAt(const FileAt&) = delete;
    FileAt& operator=(const FileAt&) = delete;
    FileAt(FileAt&& o) noexcept;
    FileAt& operator=(FileAt&& o) noexcept;

    /// `path` (UTF-8) to read; false with the reason where it cannot be opened.
    bool open(const std::string& path, bool uncached, std::string& err);
    /// The handles no read holds closed (a later read opens one again): under Windows a cached handle held on a file
    /// slowed another reader's unbuffered reads of it (the PLE table's, 2.6 ms a verify window).
    void release();
    void close();
    /// `n` bytes at `offset` into `dst`; false with the reason where a read fails or the file ends before them.
    bool read(uint64_t offset, void* dst, uint64_t n, std::string& err) const;

private:
    mutable std::mutex mu_;
#if defined(_WIN32)
    mutable std::vector<void*> free_;   // the handles no read holds now
#else
    mutable std::vector<int> free_;
#endif
    bool uncached_ = false;
    std::string path_;
};

/// The groups' places made in order on a thread of their own while the reads go on: the maker says how many it has
/// made (made) and that it stopped (stop: no more will come); base(group) waits for its group's (wait).  What `made`
/// published before is seen by the thread that `wait` lets through.
class MadeGate {
public:
    void made(size_t n) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            made_ = n;
        }
        cv_.notify_all();
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
    }
    /// Until group i's places exist (true) or the maker stopped short of them (false).
    bool wait(size_t i) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return made_ > i || stopped_; });
        return made_ > i;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    size_t made_ = 0;
    bool stopped_ = false;
};

}   // namespace lamina::platform
