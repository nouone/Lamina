// src/platform/slice_read.cpp - see lamina/platform/slice_read.hpp.  A copy out of a mapped file faults its pages in a
// few at a time (the routed experts at 1.2-1.5 GiB/s from this PC's SSD); large reads go at the drive's rate (4.3-4.4
// GiB/s), and past the cache they leave the file's pages out of RAM the arena needs.
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/workers.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace lamina::platform {
namespace {

struct Piece {
    size_t run = 0;
    int64_t first = 0, n = 0;    // slices
    uint64_t off = 0, len = 0;   // a part of one slice larger than a piece (n = 1); len 0: the slices whole
};

constexpr uint64_t kSector = 4096;   // unbuffered reads: offset, length and buffer in whole sectors

#if defined(_WIN32)
std::wstring widen(const std::string& s) {
    std::wstring w((size_t) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), (int) w.size());
    if (!w.empty() && w.back() == L'\0') w.pop_back();
    return w;
}
#endif

/// A reading thread's open files (and on Windows its read buffer), closed when it ends, on an exception too.
struct ReaderFiles {
    ReaderFiles() = default;
    ReaderFiles(const ReaderFiles&) = delete;   // (one owner of the handles)
    ReaderFiles& operator=(const ReaderFiles&) = delete;
#if defined(_WIN32)
    std::map<std::string, HANDLE> handles;
    std::map<std::string, FILE*> files;
    uint8_t* buf = nullptr;
    ~ReaderFiles() {
        for (auto& [p, h] : handles)
            if (h != nullptr) CloseHandle(h);
        for (auto& [p, f] : files)
            if (f != nullptr) std::fclose(f);
        if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
    }
#else
    std::map<std::string, int> fds;
    ~ReaderFiles() {
        for (auto& [p, fd] : fds) ::close(fd);
    }
#endif
};

}   // namespace

bool read_slices(const std::vector<SliceRun>& runs, int threads, bool uncached, uint64_t piece,
                 const std::function<uint8_t*(int)>& base, std::string& err, double* seconds,
                 const std::function<void(int)>& done) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Piece> pieces;
    uint64_t largest = 0;
    for (size_t r = 0; r < runs.size(); ++r) {
        const SliceRun& s = runs[r];
        if (s.bytes == 0 || s.count <= 0) continue;
        if (s.bytes > piece) {   // a slice larger than a piece: in parts
            for (int64_t i = 0; i < s.count; ++i)
                for (uint64_t o = 0; o < s.bytes; o += piece)
                    pieces.push_back({r, i, 1, o, std::min(piece, s.bytes - o)});
            largest = std::max(largest, piece);
            continue;
        }
        const int64_t k = std::max<int64_t>(1, std::min<int64_t>(512, (int64_t) (piece / s.bytes)));
        for (int64_t i = 0; i < s.count; i += k) pieces.push_back({r, i, std::min(k, s.count - i), 0, 0});
        largest = std::max(largest, (uint64_t) k * s.bytes);
    }
    // with `done`: each group's pieces still to read, and each piece's group's counter
    std::map<int, size_t> group_slot;
    std::vector<size_t> piece_slot(done ? pieces.size() : 0);
    for (size_t p = 0; p < piece_slot.size(); ++p)
        piece_slot[p] = group_slot.emplace(runs[pieces[p].run].group, group_slot.size()).first->second;
    std::unique_ptr<std::atomic<int64_t>[]> left(new std::atomic<int64_t>[std::max<size_t>(1, group_slot.size())]);
    for (size_t g = 0; g < group_slot.size(); ++g) left[g].store(0);
    for (const size_t g : piece_slot) left[g].fetch_add(1);
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    std::mutex err_mu;
    auto fail = [&](const std::string& e) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!bad.exchange(true)) err = e;
    };
    auto worker = [&] {
        ReaderFiles own;
#if defined(_WIN32)
        std::map<std::string, HANDLE>& handles = own.handles;
        std::map<std::string, FILE*>& files = own.files;
        const size_t buf_bytes = (size_t) ((largest + 2 * kSector + kSector - 1) / kSector * kSector);
        own.buf = (uint8_t*) VirtualAlloc(nullptr, buf_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        uint8_t* const buf = own.buf;
        if (buf == nullptr) {
            fail("no memory for the read buffer");
            return;
        }
#else
        std::map<std::string, int>& fds = own.fds;
        std::vector<struct iovec> iov;
#endif
        for (size_t p; !bad && (p = next.fetch_add(1)) < pieces.size();) {
            const Piece& pc = pieces[p];
            const SliceRun& s = runs[pc.run];
            uint8_t* const group = base(s.group);
            if (group == nullptr) {
                fail("no memory for the routed experts");
                break;
            }
            // slice i's place: its own (places) or the run's stride
            auto place = [&](int64_t i) {
                return s.places ? s.places[pc.first + i] + s.dst_off + pc.off
                                : group + s.dst_off + (uint64_t) (pc.first + i) * s.stride + pc.off;
            };
            const uint64_t at = s.offset + (uint64_t) pc.first * s.bytes + pc.off;
            const uint64_t n = pc.len ? pc.len : (uint64_t) pc.n * s.bytes;   // bytes
            const uint64_t slice = pc.len ? pc.len : s.bytes;                 // one slice's (or part's)
#if defined(_WIN32)
            (void) slice;
            const uint8_t* src = nullptr;
            if (uncached) {
                HANDLE& h = handles[s.path];
                if (h == nullptr) {
                    h = CreateFileW(widen(s.path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                    if (h == INVALID_HANDLE_VALUE) {
                        fail("cannot open " + s.path);
                        h = nullptr;
                        break;
                    }
                }
                const uint64_t at0 = at / kSector * kSector, head = at - at0;
                const uint64_t len = (head + n + kSector - 1) / kSector * kSector;
                OVERLAPPED ov{};
                ov.Offset = (DWORD) at0;
                ov.OffsetHigh = (DWORD) (at0 >> 32);
                DWORD got = 0;
                if (!ReadFile(h, buf, (DWORD) len, &got, &ov) || got < head + n) {
                    fail("a read of " + s.path + " failed");
                    break;
                }
                src = buf + head;
            } else {
                FILE*& f = files[s.path];
                if (f == nullptr) f = std::fopen(s.path.c_str(), "rb");
                if (f == nullptr) {
                    fail("cannot open " + s.path);
                    break;
                }
                if (_fseeki64(f, (long long) at, SEEK_SET) != 0 || std::fread(buf, 1, (size_t) n, f) != (size_t) n) {
                    fail("a read of " + s.path + " failed");
                    break;
                }
                src = buf;
            }
            if (pc.n == 1 || (!s.places && s.stride == s.bytes)) {
                std::memcpy(place(0), src, (size_t) n);
            } else {
                for (int64_t i = 0; i < pc.n; ++i)
                    std::memcpy(place(i), src + (uint64_t) i * s.bytes, (size_t) s.bytes);
            }
#else
            int fd = -1;
            if (const auto it = fds.find(s.path); it != fds.end()) {
                fd = it->second;
            } else {
                fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) {
                    fail("cannot open " + s.path);
                    break;
                }
                (void) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                fds[s.path] = fd;
            }
            // the slices straight into their places, one forward read (a short read resumed where it stopped)
            iov.resize((size_t) pc.n);
            for (int64_t i = 0; i < pc.n; ++i) iov[(size_t) i] = {place(i), (size_t) slice};
            struct iovec* v = iov.data();
            int left_n = (int) pc.n;
            uint64_t pos = at;
            while (left_n > 0) {
                const ssize_t r = ::preadv(fd, v, left_n, (off_t) pos);
                if (r <= 0) break;
                pos += (uint64_t) r;
                for (size_t left = (size_t) r; left > 0 && left_n > 0;) {
                    if (left >= v->iov_len) {
                        left -= v->iov_len;
                        ++v;
                        --left_n;
                    } else {
                        v->iov_base = (uint8_t*) v->iov_base + left;
                        v->iov_len -= left;
                        left = 0;
                    }
                }
            }
            if (left_n > 0) {
                fail("a read of " + s.path + " failed");
                break;
            }
            if (uncached) (void) posix_fadvise(fd, (off_t) at, (off_t) n, POSIX_FADV_DONTNEED);
#endif
            if (done && left[piece_slot[p]].fetch_sub(1, std::memory_order_acq_rel) == 1) done(s.group);
        }
    };
    run_workers((size_t) std::max(1, threads), worker);
    if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return !bad;
}

// ---- FileAt

FileAt::FileAt(FileAt&& o) noexcept { *this = std::move(o); }

FileAt& FileAt::operator=(FileAt&& o) noexcept {
    if (this != &o) {
        close();
        free_ = std::exchange(o.free_, {});
        uncached_ = o.uncached_;
        path_ = std::move(o.path_);
    }
    return *this;
}

#if defined(_WIN32)
namespace {

constexpr uint64_t kFileAtPiece = (uint64_t) 8 << 20;   // an unbuffered read's most, through the thread's buffer

// the calling thread's sector-aligned buffer for unbuffered reads, grown as asked, freed with the thread
uint8_t* thread_buffer(size_t bytes) {
    struct Buffer {
        uint8_t* p = nullptr;
        size_t n = 0;
        ~Buffer() {
            if (p != nullptr) VirtualFree(p, 0, MEM_RELEASE);
        }
    };
    thread_local Buffer b;
    if (b.n < bytes) {
        if (b.p != nullptr) VirtualFree(b.p, 0, MEM_RELEASE);
        b.p = (uint8_t*) VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        b.n = b.p != nullptr ? bytes : 0;
    }
    return b.p;
}

// `path` opened to read synchronously (unbuffered where `uncached`)
HANDLE open_read(const std::string& path, bool uncached) {
    return CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                       uncached ? FILE_FLAG_NO_BUFFERING : 0, nullptr);
}

// `n` bytes at `at` into `buf` through the synchronous handle `h`: the bytes read (fewer at the file's end), or -1
// where the read failed
int64_t read_at(HANDLE h, uint64_t at, uint8_t* buf, DWORD n) {
    OVERLAPPED ov{};   // (the offset alone: the call returns once the bytes are read)
    ov.Offset = (DWORD) at;
    ov.OffsetHigh = (DWORD) (at >> 32);
    DWORD got = 0;
    if (!ReadFile(h, buf, n, &got, &ov)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
    return (int64_t) got;
}

}   // namespace

bool FileAt::open(const std::string& path, bool uncached, std::string& err) {
    close();
    HANDLE h = open_read(path, uncached);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot open " + path + " (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    CloseHandle(h);   // (none held until a read)
    uncached_ = uncached;
    path_ = path;
    return true;
}

void FileAt::release() {
    const std::lock_guard<std::mutex> lk(mu_);
    for (void* h : free_) CloseHandle((HANDLE) h);
    free_.clear();
}

bool FileAt::read(uint64_t offset, void* dst, uint64_t n, std::string& err) const {
    HANDLE h = INVALID_HANDLE_VALUE;   // a handle of this thread's alone while it reads
    {
        const std::lock_guard<std::mutex> lk(mu_);
        if (!free_.empty()) {
            h = (HANDLE) free_.back();
            free_.pop_back();
        }
    }
    if (h == INVALID_HANDLE_VALUE) h = open_read(path_, uncached_);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot open " + path_ + " (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    uint8_t* out = (uint8_t*) dst;
    uint64_t done = 0;
    while (done < n) {
        const uint64_t at = offset + done;
        if (!uncached_) {   // straight into its place
            const DWORD len = (DWORD) std::min<uint64_t>(n - done, (uint64_t) 1 << 30);
            const int64_t got = read_at(h, at, out + done, len);
            if (got <= 0) break;
            done += (uint64_t) got;
            continue;
        }
        // unbuffered: whole sectors into the thread's buffer, the asked part copied out
        const uint64_t at0 = at / kSector * kSector, head = at - at0;
        const uint64_t want = std::min(n - done, kFileAtPiece - head);
        const uint64_t len = (head + want + kSector - 1) / kSector * kSector;
        uint8_t* buf = thread_buffer((size_t) len);
        const int64_t got = buf != nullptr ? read_at(h, at0, buf, (DWORD) len) : -1;
        if (got <= (int64_t) head) break;
        const uint64_t take = std::min(want, (uint64_t) got - head);
        std::memcpy(out + done, buf + head, (size_t) take);
        done += take;
    }
    {
        const std::lock_guard<std::mutex> lk(mu_);
        free_.push_back(h);
    }
    if (done == n) return true;
    err = "a read of " + path_ + " failed";
    return false;
}
#else
bool FileAt::open(const std::string& path, bool uncached, std::string& err) {
    close();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path + " (" + std::strerror(errno) + ")";
        return false;
    }
    ::close(fd);   // (none held until a read)
    uncached_ = uncached;
    path_ = path;
    return true;
}

void FileAt::release() {
    const std::lock_guard<std::mutex> lk(mu_);
    for (const int fd : free_) ::close(fd);
    free_.clear();
}

bool FileAt::read(uint64_t offset, void* dst, uint64_t n, std::string& err) const {
    int fd = -1;   // a descriptor of this read's alone
    {
        const std::lock_guard<std::mutex> lk(mu_);
        if (!free_.empty()) {
            fd = free_.back();
            free_.pop_back();
        }
    }
    if (fd < 0) fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path_ + " (" + std::strerror(errno) + ")";
        return false;
    }
    uint64_t done = 0;
    while (done < n) {
        const ssize_t got = ::pread(fd, (uint8_t*) dst + done, (size_t) (n - done), (off_t) (offset + done));
        if (got <= 0) break;
        done += (uint64_t) got;
    }
    if (uncached_) (void) posix_fadvise(fd, (off_t) offset, (off_t) done, POSIX_FADV_DONTNEED);
    {
        const std::lock_guard<std::mutex> lk(mu_);
        free_.push_back(fd);
    }
    if (done == n) return true;
    err = "a read of " + path_ + " failed";
    return false;
}
#endif

void FileAt::close() {
    release();
    path_.clear();
}

}   // namespace lamina::platform
