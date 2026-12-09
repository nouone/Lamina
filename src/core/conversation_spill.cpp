// src/core/conversation_spill.cpp - the disk tier under the RAM park (see the header).
#include "lamina/core/conversation_spill.hpp"

#include <cstdio>
#include <shared_mutex>

#include "lamina/core/hash.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <optional>
#include <sstream>
#include <system_error>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(_M_X64)
#include <intrin.h>
#include <nmmintrin.h>
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace lamina::core {

namespace {

// File item tags.
constexpr uint32_t kItemTokens = 1, kItemImgs = 2, kItemCkptPos = 3, kItemCkptBase = 4, kItemKv = 1000,
                   kItemMeta = 1001;
constexpr uint64_t kMaxItem = 1ull << 31;   // one region's sanity bound (a 350K conversation's K/V is far under)
constexpr uint64_t kMaxFile = 64ull << 30;
constexpr uint32_t kLegacySpillFormat = 1;
constexpr uint32_t kChecksummedSpillFormat = 2;
bool supported_spill_format(uint32_t version) {
    return version == kLegacySpillFormat || version == kChecksummedSpillFormat || version == kSpillFormat;
}
uint64_t kv_file_offset(uint64_t metadata_end, uint64_t kv_size) {
    if (kv_size < kDirectKvThreshold) return metadata_end;
    return (metadata_end + kSpillAlignment - 1) & ~(uint64_t(kSpillAlignment) - 1);
}
constexpr uint64_t kFnv0 = 1469598103934665603ull;

void put32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back((uint8_t) (x >> (8 * i)));
}
void put64(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back((uint8_t) (x >> (8 * i)));
}
void put64v(uint8_t* p, uint64_t x) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t) (x >> (8 * i));
}
uint32_t get32(const uint8_t* p) {
    uint32_t x = 0;
    for (int i = 0; i < 4; ++i) x |= (uint32_t) p[i] << (8 * i);
    return x;
}
uint64_t get64(const uint8_t* p) {
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x |= (uint64_t) p[i] << (8 * i);
    return x;
}

namespace {

/// The slicing-by-8 position tables, built once and shared by every walker below. T[s][i] is what byte value
/// i, arriving at position s of an eight-byte group, contributes to the CRC state: built by definition (a
/// zero-seeded byte walk with i at position s, zeros elsewhere), not by a slice recurrence - the recurrence
/// form exists in the wild for a different slice ordering, and mixing the two silently corrupts checksums.
/// This layout was derived numerically before being written down; the test binary re-checks it against the
/// byte-at-a-time reference for every length and alignment.
template <uint32_t Polynomial> const std::array<uint32_t, 8 * 256>& crc_tables() {
    static const std::array<uint32_t, 8 * 256> t = [] {
        std::array<uint32_t, 8 * 256> tab{};
        auto step = [](uint32_t c, uint8_t b) {
            for (int k = 0; k < 8; ++k) {
                const uint32_t bit = ((c ^ b) & 1u);
                c >>= 1;
                if (bit) c ^= Polynomial;
                b >>= 1;
            }
            return c;
        };
        for (uint32_t s = 0; s < 8; ++s)
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = 0;
                for (uint32_t k = 0; k < 8; ++k) c = step(c, (uint8_t) (k == s ? i : 0));
                tab[s * 256 + i] = c;
            }
        return tab;
    }();
    return t;
}

/// The plain 256-entry byte table - the reference walk's own - for the at-most-seven-byte tails.
template <uint32_t Polynomial> const std::array<uint32_t, 256>& crc_byte_table() {
    static const std::array<uint32_t, 256> tab = [] {
        std::array<uint32_t, 256> v{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? Polynomial ^ (c >> 1) : c >> 1;
            v[i] = c;
        }
        return v;
    }();
    return tab;
}

}   // namespace

template <uint32_t Polynomial> uint32_t sliced_crc(const uint8_t* p, size_t n) {
    // slicing-by-8: same polynomial and same result as the byte-at-a-time table walk, eight bytes per round.
    // The byte loop ran at roughly a byte per cycle and capped the spill write path near 250 MB/s while a Gen5
    // NVMe takes the same bytes at ~5 GB/s; the tables (8 x 1 KB) stay in L1.
    const auto& tabs = crc_tables<Polynomial>();
    const auto& bytes = crc_byte_table<Polynomial>();
    uint32_t c = 0xFFFFFFFFu;
    for (; n >= 8; n -= 8, p += 8) {
        // byte-aligned form: slice s consumes data byte s XORed with byte s of the state. (The word form seen
        // in the wild - ((c >> 8) ^ lo) & 0xFF - pairs c's bytes with the wrong data bytes under this table
        // definition; the agreement test catches that mix-up.)
        const uint32_t lo = get32(p), hi = get32(p + 4);
        c = tabs[0 * 256 + ((c ^ lo) & 0xFF)] ^ tabs[1 * 256 + (((c >> 8) ^ (lo >> 8)) & 0xFF)] ^
            tabs[2 * 256 + (((c >> 16) ^ (lo >> 16)) & 0xFF)] ^ tabs[3 * 256 + (((c >> 24) ^ (lo >> 24)) & 0xFF)] ^
            tabs[4 * 256 + (hi & 0xFF)] ^ tabs[5 * 256 + ((hi >> 8) & 0xFF)] ^ tabs[6 * 256 + ((hi >> 16) & 0xFF)] ^
            tabs[7 * 256 + ((hi >> 24) & 0xFF)];
    }
    for (; n; --n)   // the tail: the plain byte walk, at most seven bytes, through the plain byte table
        c = bytes[((c ^ *p++) & 0xFF)] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

uint32_t crc32(const uint8_t* p, size_t n) { return sliced_crc<0xEDB88320u>(p, n); }

#if defined(_WIN32) && defined(_M_X64)
constexpr size_t kCrcStripe = 4096;

uint32_t advance_crc32c(uint32_t crc) {
    // A zero-filled fixed-length stripe is a linear transform of the CRC state.
    static const auto table = [] {
        std::array<std::array<uint32_t, 256>, 4> advance{};
        for (size_t byte = 0; byte < advance.size(); ++byte) {
            for (uint32_t bit = 1; bit < 256; bit <<= 1) {
                uint64_t state = bit << (8 * byte);
                for (size_t i = 0; i < kCrcStripe; i += sizeof(uint64_t)) state = _mm_crc32_u64(state, 0);
                for (uint32_t value = 0; value < bit; ++value)
                    advance[byte][bit | value] = static_cast<uint32_t>(state) ^ advance[byte][value];
            }
        }
        return advance;
    }();
    return table[0][crc & 255] ^ table[1][(crc >> 8) & 255] ^ table[2][(crc >> 16) & 255] ^ table[3][crc >> 24];
}

uint64_t crc32c_word(uint64_t crc, const uint8_t* p) {
    uint64_t word;
    std::memcpy(&word, p, sizeof word);
    return _mm_crc32_u64(crc, word);
}
#endif

uint32_t spill_crc32c(const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
#if defined(_WIN32) && defined(_M_X64)
    static const bool hardware = [] {
        int info[4];
        __cpuid(info, 1);
        return (info[2] & (1 << 20)) != 0;
    }();
    if (hardware) {
        uint64_t crc = 0xFFFFFFFFu;
        for (; n >= 3 * kCrcStripe; n -= 3 * kCrcStripe, p += 3 * kCrcStripe) {
            // Independent chains keep the CRC instruction busy while previous
            // results are pending. Recombine the contiguous stripes in order.
            uint64_t first = crc, second = 0, third = 0;
            for (size_t i = 0; i < kCrcStripe; i += sizeof(uint64_t)) {
                first = crc32c_word(first, p + i);
                second = crc32c_word(second, p + kCrcStripe + i);
                third = crc32c_word(third, p + 2 * kCrcStripe + i);
            }
            crc = advance_crc32c(advance_crc32c(static_cast<uint32_t>(first)) ^ static_cast<uint32_t>(second)) ^
                  static_cast<uint32_t>(third);
        }
        for (; n >= 8; n -= 8, p += 8) crc = crc32c_word(crc, p);
        for (; n; --n) crc = _mm_crc32_u8(static_cast<uint32_t>(crc), *p++);
        return static_cast<uint32_t>(crc) ^ 0xFFFFFFFFu;
    }
#endif
    return sliced_crc<0x82F63B78u>(p, n);
}

uint64_t fnv(const void* p, size_t n, uint64_t h) {
    // left as the byte chain: unlike CRC, FNV-1a's xor-then-multiply does not fold into a wider step
    // (multiply does not distribute over xor), so there is no slicing equivalent; its serial 5-cycle
    // multiply is the floor of this hash, ~0.8 GB/s
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

/// The two hashes a snapshot region carries, walked together. The point is not the byte count saved - it is
/// hiding the CRC table lookups under the FNV multiply's latency: FNV is a serial dependency chain ~5 cycles
/// per byte with the ALU otherwise idle, and the CRC's independent xor-chain runs alongside it for free.
/// Run separately, the two cost their sum (~0.8 + ~5 GB/s); fused, they cost FNV's ~0.8 GB/s.
std::pair<uint32_t, uint64_t> hash_region(const void* p, size_t n, uint64_t fnv_seed) {
    const auto& tabs = crc_tables<0xEDB88320u>();
    const uint8_t* b = (const uint8_t*) p;
    uint32_t c = 0xFFFFFFFFu;
    uint64_t h = fnv_seed;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint32_t lo = get32(b + i), hi = get32(b + i + 4);
        c = tabs[0 * 256 + ((c ^ lo) & 0xFF)] ^ tabs[1 * 256 + (((c >> 8) ^ (lo >> 8)) & 0xFF)] ^
            tabs[2 * 256 + (((c >> 16) ^ (lo >> 16)) & 0xFF)] ^ tabs[3 * 256 + (((c >> 24) ^ (lo >> 24)) & 0xFF)] ^
            tabs[4 * 256 + (hi & 0xFF)] ^ tabs[5 * 256 + ((hi >> 8) & 0xFF)] ^ tabs[6 * 256 + ((hi >> 16) & 0xFF)] ^
            tabs[7 * 256 + ((hi >> 24) & 0xFF)];
        uint64_t x = h;
        for (int k = 0; k < 8; ++k) x = (x ^ b[i + k]) * 1099511628211ull;   // unrolled by the compiler
        h = x;
    }
    for (; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
        c = crc_byte_table<0xEDB88320u>()[((c ^ b[i]) & 0xFF)] ^ (c >> 8);
    }
    return {c ^ 0xFFFFFFFFu, h};
}

/// The tokens region's payload offset in a snapshot file: right after the fixed header and the fingerprint text.
constexpr uint64_t kHeaderBytes = 4 + 4 + 8 + 4;
constexpr uint64_t kItemHeaderBytes = 4 + 4 + 4;

#if defined(_WIN32)
// Windows requires aligned buffers and offsets for unbuffered I/O. Pack the
// existing byte stream into a bounded ring so the file layout stays unchanged.
class QueuedSnapshotOutput {
    static constexpr size_t kBlock = 8u << 20;
    static constexpr size_t kDepth = 4;
    static constexpr size_t kAlignment = 64u << 10;
    struct Slot {
        OVERLAPPED io{};
        DWORD submitted = 0;
    };

public:
    explicit QueuedSnapshotOutput(const std::filesystem::path& path) {
        buffer_ = static_cast<char*>(VirtualAlloc(nullptr, kBlock * kDepth, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!buffer_) return;
        for (auto& slot : slots_) {
            slot.io.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!slot.io.hEvent) return;
        }
        file_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    }
    ~QueuedSnapshotOutput() {
        if (file_ != INVALID_HANDLE_VALUE) {
            CancelIoEx(file_, nullptr);
            for (auto& slot : slots_) (void) wait(slot);
            CloseHandle(file_);
        }
        for (auto& slot : slots_)
            if (slot.io.hEvent) CloseHandle(slot.io.hEvent);
        if (buffer_) VirtualFree(buffer_, 0, MEM_RELEASE);
    }
    QueuedSnapshotOutput(const QueuedSnapshotOutput&) = delete;
    QueuedSnapshotOutput& operator=(const QueuedSnapshotOutput&) = delete;

    explicit operator bool() const { return file_ != INVALID_HANDLE_VALUE && good_; }
    void write(const char* data, size_t size) {
        while (size && good_) {
            if (!used_ && !wait(slots_[current_])) {
                good_ = false;
                break;
            }
            const size_t count = std::min(size, kBlock - used_);
            std::memcpy(buffer_ + current_ * kBlock + used_, data, count);
            used_ += count;
            data += count;
            size -= count;
            if (used_ == kBlock) good_ = submit(kBlock);
        }
    }

    void write_kv(const char* data, size_t size) {
        if (good_ && used_ && used_ % kAlignment == 0) good_ = submit(used_);
        while (good_ && !used_ && size >= kBlock && reinterpret_cast<uintptr_t>(data) % kAlignment == 0) {
            good_ = wait(slots_[current_]) && submit(kBlock, data);
            if (!good_) return;
            data += kBlock;
            size -= kBlock;
        }
        write(data, size);
    }

    bool finish(const std::filesystem::path& path, uint64_t size) {
        if (!*this) return false;
        const bool padded = used_ % kAlignment != 0;
        if (used_) {
            const size_t aligned = (used_ + kAlignment - 1) / kAlignment * kAlignment;
            std::memset(buffer_ + current_ * kBlock + used_, 0, aligned - used_);
            if (!submit(aligned)) return false;
        }
        for (auto& slot : slots_)
            if (!wait(slot)) return false;
        if (!padded) return FlushFileBuffers(file_) != 0;

        CloseHandle(file_);
        file_ = INVALID_HANDLE_VALUE;
        HANDLE tail =
            CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (tail == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER end{};
        end.QuadPart = size;
        const bool ok =
            SetFilePointerEx(tail, end, nullptr, FILE_BEGIN) && SetEndOfFile(tail) && FlushFileBuffers(tail);
        CloseHandle(tail);
        return ok;
    }

private:
    bool wait(Slot& slot) {
        if (!slot.submitted) return true;
        DWORD done = 0;
        const bool ok = GetOverlappedResult(file_, &slot.io, &done, TRUE) && done == slot.submitted;
        slot.submitted = 0;
        return ok;
    }
    bool submit(size_t size, const char* data = nullptr) {
        auto& slot = slots_[current_];
        slot.io.Offset = static_cast<DWORD>(offset_);
        slot.io.OffsetHigh = static_cast<DWORD>(offset_ >> 32);
        if (!WriteFile(file_, data ? data : buffer_ + current_ * kBlock, static_cast<DWORD>(size), nullptr, &slot.io) &&
            GetLastError() != ERROR_IO_PENDING)
            return false;
        slot.submitted = static_cast<DWORD>(size);
        offset_ += size;
        current_ = (current_ + 1) % kDepth;
        used_ = 0;
        return true;
    }

    HANDLE file_ = INVALID_HANDLE_VALUE;
    char* buffer_ = nullptr;
    std::array<Slot, kDepth> slots_{};
    uint64_t offset_ = 0;
    size_t current_ = 0;
    size_t used_ = 0;
    bool good_ = true;
};

class BufferedSnapshotInput {
public:
    explicit BufferedSnapshotInput(const std::filesystem::path& path)
        : handle_(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                              FILE_FLAG_SEQUENTIAL_SCAN, nullptr)) {}
    ~BufferedSnapshotInput() {
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
    }
    BufferedSnapshotInput(const BufferedSnapshotInput&) = delete;
    BufferedSnapshotInput& operator=(const BufferedSnapshotInput&) = delete;

    bool read(char* bytes, size_t size) {
        while (size) {
            const auto request = static_cast<DWORD>(std::min<size_t>(size, 128u << 20));
            DWORD count = 0;
            if (!ReadFile(handle_, bytes, request, &count, nullptr) || count != request) return false;
            bytes += count;
            size -= count;
        }
        return true;
    }
    bool seek(uint64_t size) {
        LARGE_INTEGER offset{};
        offset.QuadPart = size;
        return SetFilePointerEx(handle_, offset, nullptr, FILE_BEGIN) != 0;
    }

private:
    HANDLE handle_;
};
// Keep several aligned reads in flight, then copy their bytes into the parser's
// destination in file order. The final read may stop at an unaligned EOF.
class QueuedSnapshotInput {
    static constexpr size_t kBlock = 8u << 20;
    static constexpr size_t kDepth = 4;
    struct Slot {
        OVERLAPPED io{};
        DWORD expected = 0;
    };

public:
    QueuedSnapshotInput(const std::filesystem::path& path, uint64_t size) : size_(size) {
        if (size < (64ull << 20)) return;
        buffer_ = static_cast<char*>(VirtualAlloc(nullptr, kBlock * kDepth, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!buffer_) return;
        for (auto& slot : slots_) {
            slot.io.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!slot.io.hEvent) return;
        }
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (file_ != INVALID_HANDLE_VALUE) {
            for (size_t i = 0; i < kDepth && good_; ++i) good_ = submit(i);
        }
    }
    ~QueuedSnapshotInput() {
        if (file_ != INVALID_HANDLE_VALUE) {
            CancelIoEx(file_, nullptr);
            for (auto& slot : slots_)
                if (slot.expected) {
                    DWORD count = 0;
                    (void) GetOverlappedResult(file_, &slot.io, &count, TRUE);
                }
            CloseHandle(file_);
        }
        for (auto& slot : slots_)
            if (slot.io.hEvent) CloseHandle(slot.io.hEvent);
        if (buffer_) VirtualFree(buffer_, 0, MEM_RELEASE);
    }
    QueuedSnapshotInput(const QueuedSnapshotInput&) = delete;
    QueuedSnapshotInput& operator=(const QueuedSnapshotInput&) = delete;

    template <class Sink> size_t transfer(size_t size, Sink sink) {
        if (file_ == INVALID_HANDLE_VALUE) return 0;
        size_t moved = 0;
        while (moved < size && good_) {
            if (available_ == 0) {
                auto& slot = slots_[current_];
                DWORD count = 0;
                if (!slot.expected || !GetOverlappedResult(file_, &slot.io, &count, TRUE) || count != slot.expected) {
                    good_ = false;
                    break;
                }
                slot.expected = 0;
                available_ = count;
                consumed_ = 0;
            }
            const size_t count = std::min(size - moved, available_);
            sink(buffer_ + current_ * kBlock + consumed_, count);
            available_ -= count;
            consumed_ += count;
            moved += count;
            if (available_ == 0) {
                good_ = submit(current_);
                current_ = (current_ + 1) % kDepth;
            }
        }
        return moved;
    }

private:
    bool submit(size_t index) {
        if (next_ >= size_) return true;
        auto& slot = slots_[index];
        slot.io.Offset = static_cast<DWORD>(next_);
        slot.io.OffsetHigh = static_cast<DWORD>(next_ >> 32);
        if (!ReadFile(file_, buffer_ + index * kBlock, static_cast<DWORD>(kBlock), nullptr, &slot.io) &&
            GetLastError() != ERROR_IO_PENDING)
            return false;
        slot.expected = static_cast<DWORD>(std::min<uint64_t>(size_ - next_, kBlock));
        next_ += kBlock;
        return true;
    }

    const uint64_t size_;
    HANDLE file_ = INVALID_HANDLE_VALUE;
    char* buffer_ = nullptr;
    std::array<Slot, kDepth> slots_{};
    uint64_t next_ = 0;
    size_t current_ = 0;
    size_t available_ = 0;
    size_t consumed_ = 0;
    bool good_ = true;
};

class SnapshotInput {
public:
    SnapshotInput(const std::filesystem::path& path, uint64_t size) : path_(path) { direct_.emplace(path, size); }
    bool read(char* bytes, size_t size) {
        char* dest = bytes;
        const size_t moved = direct_ ? direct_->transfer(size,
                                                         [&](const char* data, size_t count) {
                                                             std::memcpy(dest, data, count);
                                                             dest += count;
                                                         })
                                     : 0;
        position_ += moved;
        if (moved == size) return true;
        if (!open_buffered() || !buffered_->read(bytes + moved, size - moved)) return false;
        position_ += size - moved;
        return true;
    }
    template <class Allocator> bool read_into(std::vector<uint8_t, Allocator>& dest, size_t size) {
        const size_t moved = direct_ ? direct_->transfer(size,
                                                         [&](const char* data, size_t count) {
                                                             const auto* begin = reinterpret_cast<const uint8_t*>(data);
                                                             dest.insert(dest.end(), begin, begin + count);
                                                         })
                                     : 0;
        position_ += moved;
        if (moved == size) return true;
        if (!open_buffered()) return false;
        const size_t offset = dest.size();
        dest.resize(offset + size - moved);
        if (!buffered_->read(reinterpret_cast<char*>(dest.data() + offset), size - moved)) return false;
        position_ += size - moved;
        return true;
    }
    bool seek_buffered(uint64_t offset) {
        if (!open_buffered() || !buffered_->seek(offset)) return false;
        position_ = offset;
        return true;
    }

    bool skip(uint32_t size) {
        const size_t moved = direct_ && size <= (8u << 20) ? direct_->transfer(size, [](const char*, size_t) {}) : 0;
        position_ += moved;
        if (moved == size) return true;
        if (!open_buffered() || !buffered_->seek(position_ + size - moved)) return false;
        position_ += size - moved;
        return true;
    }

private:
    bool open_buffered() {
        if (buffered_) return true;
        direct_.reset();
        buffered_.emplace(path_);
        return buffered_->seek(position_);
    }

    const std::filesystem::path& path_;
    std::optional<QueuedSnapshotInput> direct_;
    std::optional<BufferedSnapshotInput> buffered_;
    uint64_t position_ = 0;
};
// The caller owns the destination until this function has drained every request.
bool read_aligned_kv(const std::filesystem::path& path, uint64_t offset, uint8_t* dest, size_t size,
                     const std::function<void(size_t)>& report) {
    constexpr size_t block = 8u << 20;
    constexpr size_t depth = 4;
    struct Requests {
        HANDLE file;
        std::array<OVERLAPPED, depth> io{};
        std::array<DWORD, depth> expected{};
        ~Requests() {
            CancelIoEx(file, nullptr);
            for (size_t i = 0; i < depth; ++i) {
                if (expected[i]) {
                    DWORD done = 0;
                    (void) GetOverlappedResult(file, &io[i], &done, TRUE);
                }
                if (io[i].hEvent) CloseHandle(io[i].hEvent);
            }
            CloseHandle(file);
        }
        bool wait(size_t i) {
            if (!expected[i]) return true;
            DWORD done = 0;
            const bool valid = GetOverlappedResult(file, &io[i], &done, TRUE) && done == expected[i];
            expected[i] = 0;
            return valid;
        }
    };
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    Requests queue{file};
    for (auto& io : queue.io) {
        io.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!io.hEvent) return false;
    }
    for (size_t pos = 0; pos < size; pos += block) {
        const size_t i = pos / block % depth;
        if (!queue.wait(i)) return false;
        if (pos >= block * depth) report(block);
        auto& io = queue.io[i];
        const uint64_t absolute = offset + pos;
        io.Offset = static_cast<DWORD>(absolute);
        io.OffsetHigh = static_cast<DWORD>(absolute >> 32);
        const auto count = static_cast<DWORD>(std::min(block, size - pos));
        if (!ReadFile(file, dest + pos, count, nullptr, &io) && GetLastError() != ERROR_IO_PENDING) return false;
        queue.expected[i] = count;
    }
    for (size_t i = 0; i < depth; ++i)
        if (!queue.wait(i)) return false;
    return true;
}
#endif

bool flush_file(const std::filesystem::path& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = FlushFileBuffers(h) != 0;
    CloseHandle(h);
    return ok;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd == -1) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

bool publish_file(const std::filesystem::path& from, const std::filesystem::path& to, bool replace) {
#if defined(_WIN32)
    return MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_WRITE_THROUGH | (replace ? MOVEFILE_REPLACE_EXISTING : 0)) !=
           0;
#else
    if (replace) {
        if (::rename(from.c_str(), to.c_str()) != 0) return false;
    } else {
        if (::link(from.c_str(), to.c_str()) != 0) return false;
        ::unlink(from.c_str());
    }
    const int fd = ::open(to.parent_path().c_str(), O_RDONLY | O_DIRECTORY);
    if (fd != -1) {
        (void) ::fsync(fd);
        ::close(fd);
    }
    return true;
#endif
}

bool volume_free(const std::filesystem::path& p, uint64_t& bytes) {
#if defined(_WIN32)
    ULARGE_INTEGER free_by_user, total, free_all;
    if (GetDiskFreeSpaceExW(p.c_str(), &free_by_user, &total, &free_all) == 0) return false;
    bytes = std::min(free_by_user.QuadPart, free_all.QuadPart);
    return true;
#else
    struct statvfs st;
    if (::statvfs(p.string().c_str(), &st) != 0) return false;
    bytes = (uint64_t) st.f_bavail * st.f_frsize;
    return true;
#endif
}

void restrict_to_owner(const std::filesystem::path& p) {
#if !defined(_WIN32)
    (void) ::chmod(p.c_str(), 0600);
#else
    (void) p;   // the drive's own ACLs; a personal cache under the user's directory
#endif
}

std::string q(const std::string& s) {   // the index's quoted column
    std::string o = "\"";
    for (char c : s) {
        if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else {
            if (c == '"' || c == '\\') o += '\\';
            o += c;
        }
    }
    return o + '"';
}
bool unq(const std::string& s, std::string& out) {
    if (s.size() < 2 || s.front() != '"' || s.back() != '"') return false;
    out.clear();
    for (size_t i = 1; i + 1 < s.size(); ++i) {
        if (s[i] == '\\') {
            if (++i >= s.size() - 1) return false;
            if (s[i] == 'n' || s[i] == 'r') {
                out += s[i] == 'n' ? '\n' : '\r';
                continue;
            }
            if (s[i] != '"' && s[i] != '\\') return false;
        }
        out += s[i];
    }
    return true;
}

/// Reads a file's tokens region (the ids matching needs in RAM) without touching its K/V or chains.
bool spill_read_tokens(const std::filesystem::path& path, uint64_t fp_text_len, std::vector<int64_t>& tokens,
                       std::string& err) {
    const uint64_t at = kHeaderBytes + fp_text_len;
    uint8_t ih[kItemHeaderBytes];
    uint8_t header[8];
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(header), sizeof header) || get32(header) != kSpillMagic) {
        err = "not a snapshot";
        return false;
    }
    const uint32_t format = get32(header + 4);
    if (!supported_spill_format(format)) {
        err = "snapshot format version";
        return false;
    }
    if (!f.seekg((std::streamoff) at) || !f.read((char*) ih, sizeof ih)) {
        err = "snapshot: no token region";
        return false;
    }
    if (get32(ih) != kItemTokens) {
        err = "snapshot: the token region is out of order";
        return false;
    }
    const uint32_t len = get32(ih + 4), crc = get32(ih + 8);
    if (len == 0 || len % 8 || len > kMaxItem) {
        err = "snapshot: a bad token region";
        return false;
    }
    std::vector<uint8_t> buf(len);
    if (!f.read((char*) buf.data(), (std::streamsize) len)) {
        err = "snapshot: the token region is truncated";
        return false;
    }
    const uint32_t actual_crc = format == kLegacySpillFormat        ? crc32(buf.data(), len)
                                : format == kChecksummedSpillFormat ? spill_crc32c(buf.data(), len)
                                                                    : 0;
    if (actual_crc != crc) {
        err = "snapshot: the token region's checksum fails";
        return false;
    }
    tokens.resize(len / 8);
    std::memcpy(tokens.data(), buf.data(), len);
    return true;
}

}   // namespace

uint64_t SpillFingerprint::hash_text(const std::string& s) { return fnv(s.data(), s.size(), kFnv0); }

uint64_t SpillSnapshot::bytes() const {
    uint64_t n = tokens.size() * 8 + imgs.size() * 16 + ckpt_pos.size() * 8 + kv.size();
    for (const std::vector<uint8_t>& c : ckpts) n += c.size();
    return n;
}

uint64_t spill_tick() {
    static std::atomic<uint64_t> clock_{0};
    return clock_.fetch_add(1, std::memory_order_relaxed) + 1;
}

/// Wall-clock seconds since the epoch: the idle timers' unit, so they mean the same across restarts (unlike the
/// tier's logical use-clock, which orders the LRU and resets each start).
uint64_t now_epoch() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// ---------------------------------------------------------------- the snapshot file

static uint64_t metadata_end(const SpillSnapshot& snap, const SpillFingerprint& fp) {
    return kHeaderBytes + fp.text.size() + (5 + snap.ckpts.size()) * kItemHeaderBytes +
           (snap.bytes() - snap.kv.size()) + 16;
}

static uint64_t file_bytes(const SpillSnapshot& snap, const SpillFingerprint& fp) {
    return kv_file_offset(metadata_end(snap, fp), snap.kv.size()) + snap.kv.size() + 20;
}

static bool writable_snapshot(const SpillSnapshot& snap, const SpillFingerprint& fp) {
    // the chain must be strictly ascending: the reader rejects a file whose positions are not, so writing
    // one would fill the tier with snapshots that can never be restored
    for (size_t i = 1; i < snap.ckpt_pos.size(); ++i)
        if (snap.ckpt_pos[i] <= snap.ckpt_pos[i - 1]) return false;
    return snap.ckpts.size() == snap.ckpt_pos.size() && snap.ckpts.size() <= kItemKv - kItemCkptBase &&
           fp.text.size() <= UINT32_MAX && snap.tokens.size() <= kMaxItem / 8 && snap.imgs.size() <= kMaxItem / 16 &&
           file_bytes(snap, fp) <= kMaxFile &&
           std::all_of(snap.ckpts.begin(), snap.ckpts.end(), [](const auto& c) { return c.size() <= kMaxItem; });
}

bool spill_write_file(const std::filesystem::path& path, const SpillSnapshot& snap, const SpillFingerprint& fp,
                      uint64_t& written, std::string& err) {
    written = 0;
    if (!writable_snapshot(snap, fp)) {
        err = "snapshot exceeds its format limits";
        return false;
    }
    const uint64_t total = file_bytes(snap, fp);
    auto write_snapshot = [&](auto& f) {
        std::vector<uint8_t> buf;
        buf.reserve(kHeaderBytes + fp.text.size());
        put32(buf, kSpillMagic);
        put32(buf, kSpillFormat);
        put64(buf, fp.hash);
        put32(buf, (uint32_t) fp.text.size());
        buf.insert(buf.end(), fp.text.begin(), fp.text.end());

        f.write((const char*) buf.data(), (std::streamsize) buf.size());

        uint64_t stream = kFnv0;   // inexpensive structural check over item headers
        auto item = [&](uint32_t tag, const void* p, size_t n) {
            if (!f) return;
            buf.clear();
            put32(buf, tag);
            put32(buf, (uint32_t) n);
            put32(buf, 0);
            stream = fnv(buf.data(), buf.size(), stream);
            f.write((const char*) buf.data(), (std::streamsize) buf.size());
            if (n) f.write((const char*) p, (std::streamsize) n);
        };
        item(kItemTokens, snap.tokens.data(), snap.tokens.size() * sizeof(int64_t));
        item(kItemImgs, snap.imgs.data(), snap.imgs.size() * sizeof(ImgKey));
        item(kItemCkptPos, snap.ckpt_pos.data(), snap.ckpt_pos.size() * sizeof(int64_t));
        for (size_t i = 0; i < snap.ckpts.size(); ++i)
            item(kItemCkptBase + (uint32_t) i, snap.ckpts[i].data(), snap.ckpts[i].size());
        uint8_t meta[16];
        put64v(meta, (uint64_t) snap.kv_cells);
        put64v(meta + 8, (uint64_t) snap.kv.size());
        item(kItemMeta, meta, sizeof meta);
        item(kItemKv, nullptr, 0);
        const auto end = metadata_end(snap, fp);
        const auto padding = kv_file_offset(end, snap.kv.size()) - end;
        if (padding) {
            static const std::array<char, kSpillAlignment> zeros{};
            f.write(zeros.data(), (std::streamsize) padding);
        }
        if (!snap.kv.empty()) {
            const auto* data = reinterpret_cast<const char*>(snap.kv.data());
#if defined(_WIN32)
            if constexpr (requires { f.write_kv(data, snap.kv.size()); }) f.write_kv(data, snap.kv.size());
            else
#endif
                f.write(data, (std::streamsize) snap.kv.size());
        }
        buf.clear();
        put32(buf, kSpillMagic);
        put64(buf, total);
        put64(buf, stream);
        f.write((const char*) buf.data(), (std::streamsize) buf.size());
    };
#if defined(_WIN32)
    if (total >= (64ull << 20)) {
        QueuedSnapshotOutput direct(path);
        if (direct) {
            write_snapshot(direct);
            if (direct.finish(path, total)) {
                written = total;
                return true;
            }
        }
        // Some volumes reject unbuffered I/O. Drain outstanding requests, then
        // retry through buffered I/O on the same unpublished temporary file.
    }
#endif
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot open " + path.string();
        return false;
    }
    restrict_to_owner(path);
    write_snapshot(f);
    f.close();
    if (!f || !flush_file(path)) {
        err = "cannot write or flush " + path.string();
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return false;
    }
    written = total;
    return true;
}

bool spill_read_file(const std::filesystem::path& path, const SpillFingerprint& fp, SpillSnapshot& snap, uint64_t& read,
                     std::string& err, const SpillReadProgress& progress) {
    read = 0;
    err.clear();
    std::error_code ec;
    const uint64_t fsz = (uint64_t) std::filesystem::file_size(path, ec);
    if (ec || fsz < kHeaderBytes + 40 || fsz > kMaxFile) {
        err = "snapshot file unreadable";
        return false;
    }
#if defined(_WIN32)
    SnapshotInput f(path, fsz);
#else
    std::ifstream f(path, std::ios::binary);
#endif
    uint64_t at = 0, reported = 0;
    if (progress) progress(0, fsz);
    auto advance = [&](size_t n) {
        at += n;
        if (progress && (at == fsz || at - reported >= (128ull << 20))) {
            progress(at, fsz);
            reported = at;
        }
    };
    auto read_region = [&](uint8_t* data, size_t n) {
        if (n > fsz - at || !f.read((char*) data, (std::streamsize) n)) return false;
        advance(n);
        return true;
    };
    uint8_t header[kHeaderBytes];
    if (!read_region(header, sizeof header) || get32(header) != kSpillMagic) {
        err = "not a snapshot";
        return false;
    }
    const uint32_t format = get32(header + 4);
    const bool legacy = format == kLegacySpillFormat;
    const bool aligned = format == kSpillFormat;
    if (!supported_spill_format(format)) {
        err = "snapshot format version";
        return false;
    }
    const uint64_t fp_hash = get64(header + 8);
    const uint32_t fp_len = get32(header + 16);
    if (fp_hash != fp.hash || fp_len != fp.text.size() || fp_len > fsz - at) {
        err = "snapshot: another model or configuration";
        return false;
    }
#if defined(_WIN32)
    const bool skipped = f.skip(fp_len);
#else
    const bool skipped = bool(f.seekg(fp_len, std::ios::cur));
#endif
    if (!skipped) {
        err = "snapshot: truncated fingerprint";
        return false;
    }
    at += fp_len;

    SpillSnapshot s;
    std::unordered_map<uint32_t, std::vector<uint8_t>> ckpts;
    uint64_t stream = kFnv0;
    bool saw_kv = false, saw_tokens = false, saw_meta = false;
    uint64_t expected_kv = 0;
    std::vector<uint8_t> region;
    SpillKv kvbuf;   // the non-aligned (legacy) K/V append buffer; the aligned extent lands straight in s.kv

    auto checksum = [legacy](const void* data, size_t size, uint64_t seed) {
        if (legacy) return hash_region(data, size, seed);
        return std::pair{spill_crc32c(data, size), seed};
    };
    // Only K/V regions run on the worker. The vector reserves space for all remaining file
    // bytes on its first nonempty chunk, so subsequent reads cannot invalidate a queued pointer.
    // Keep the future inside the lifetime of the snapshot, including on early returns.
    std::future<std::pair<uint32_t, uint64_t>> pending;
    uint32_t pending_crc = 0;
    auto finish_hash = [&] {
        if (!pending.valid()) return true;
        const auto [crc, next_stream] = pending.get();
        stream = next_stream;
        if (crc == pending_crc) return true;
        err = "snapshot: a region's checksum fails";
        return false;
    };
    for (;;) {
        uint8_t item_header[kItemHeaderBytes];
        if (!read_region(item_header, 4)) {
            err = "snapshot: missing trailer";
            return false;
        }
        const uint32_t tag = get32(item_header);
        if (tag == kSpillMagic) break;
        if (!read_region(item_header + 4, sizeof item_header - 4)) {
            err = "snapshot: truncated item";
            return false;
        }
        const uint32_t len = get32(item_header + 4);
        const uint32_t crc = get32(item_header + 8);
        if (len > kMaxItem || len > fsz - at) {
            err = "snapshot: a region runs past the file";
            return false;
        }
        uint8_t* payload = nullptr;
        if (aligned && tag == kItemKv) {
            const uint64_t offset = kv_file_offset(at, expected_kv);
            if (!saw_meta || saw_kv || len || crc || offset > fsz || fsz - offset < 20 ||
                expected_kv != fsz - offset - 20 || expected_kv > SIZE_MAX) {
                err = "snapshot: invalid K/V extent";
                return false;
            }
            s.kv.reserve_fresh((size_t) expected_kv);
            at = offset;
#if defined(_WIN32)
            bool loaded = false;
            if (expected_kv >= kDirectKvThreshold) {
                const uint64_t direct_size = expected_kv & ~(uint64_t(kSpillAlignment) - 1);
                uint64_t completed = 0;
                loaded = read_aligned_kv(path, offset, s.kv.data(), (size_t) direct_size, [&](size_t bytes) {
                    completed += bytes;
                    if (progress && offset + completed - reported >= (128ull << 20)) {
                        progress(offset + completed, fsz);
                        reported = offset + completed;
                    }
                });
                if (loaded) {
                    at += direct_size;
                    loaded = f.seek_buffered(at) &&
                             (expected_kv == direct_size ||
                              read_region(s.kv.data() + direct_size, (size_t) (expected_kv - direct_size)));
                }
            }
            if (!loaded) {
                at = offset;
                if (!f.seek_buffered(offset) || (expected_kv && !read_region(s.kv.data(), (size_t) expected_kv))) {
                    err = "snapshot: truncated K/V";
                    return false;
                }
            }
#else
            if (!f.seekg(offset) || (expected_kv && !read_region(s.kv.data(), (size_t) expected_kv))) {
                err = "snapshot: truncated K/V";
                return false;
            }
#endif
            stream = fnv(item_header, sizeof item_header, stream);
            saw_kv = true;
            continue;
        }
        if (tag == kItemKv) {
            if (saw_meta) {
                err = "snapshot: K/V after metadata";
                return false;
            }
            const size_t offset = kvbuf.size();
            if (!saw_kv && len) kvbuf.reserve((size_t) (fsz - at));
            if (len) {
#if defined(_WIN32)
                // Append directly from the I/O ring. Resizing first would touch each page twice.
                if (!f.read_into(kvbuf, len)) return false;
                advance(len);
#else
                kvbuf.resize(offset + len);
                if (!read_region(kvbuf.data() + offset, len)) return false;
#endif
                payload = kvbuf.data() + offset;
            }
        } else {
            region.resize(len);
            payload = region.data();
            if (len && !read_region(payload, len)) return false;
        }
        if (!finish_hash()) return false;
        if (!legacy) stream = fnv(item_header, sizeof item_header, stream);
        if (!aligned && tag == kItemKv && len >= (8u << 20)) {
            // Overlap validation with reading the next region. Check the result
            // before advancing the ordered stream checksum.
            try {
                pending = std::async(std::launch::async, checksum, payload, len, stream);
                pending_crc = crc;
                saw_kv = true;
                continue;
            } catch (const std::system_error&) {
                // Restore synchronously if the OS cannot start a worker.
            }
        }
        const auto [crc_of, next_stream] = aligned ? std::pair{0u, stream} : checksum(payload, len, stream);
        stream = next_stream;
        if (crc_of != crc) {
            err = "snapshot: a region's checksum fails";
            return false;
        }
        const uint8_t* p = payload;
        switch (tag) {
            case kItemTokens:
                if (len % 8) {
                    err = "snapshot: a bad token region";
                    return false;
                }
                s.tokens.resize(len / 8);
                if (len) std::memcpy(s.tokens.data(), p, len);
                saw_tokens = true;
                break;
            case kItemImgs:
                if (len % 16) {
                    err = "snapshot: a bad image-key region";
                    return false;
                }
                s.imgs.resize(len / 16);
                if (len) std::memcpy(s.imgs.data(), p, len);
                break;
            case kItemCkptPos:
                if (len % 8) {
                    err = "snapshot: a bad chain region";
                    return false;
                }
                s.ckpt_pos.resize(len / 8);
                if (len) std::memcpy(s.ckpt_pos.data(), p, len);
                break;
            case kItemKv: saw_kv = true; break;
            case kItemMeta:
                if (len != 16) {
                    err = "snapshot: a bad meta region";
                    return false;
                }
                saw_meta = true;
                s.kv_cells = (int64_t) get64(p);
                expected_kv = get64(p + 8);
                if ((uint64_t) s.kv_cells > s.tokens.size() || (!aligned && expected_kv != kvbuf.size())) {
                    err = "snapshot: its meta disagrees with its regions";
                    return false;
                }
                break;
            default:
                if (tag >= kItemCkptBase && tag < kItemCkptBase + 4096) ckpts[tag] = std::move(region);
                else {
                    err = "snapshot: an unknown region";
                    return false;
                }
        }
    }
    if (!finish_hash()) return false;
    if (!saw_tokens || !saw_kv || !saw_meta) {
        err = "snapshot: incomplete";
        return false;
    }
    uint8_t trailer[16];
    if (!read_region(trailer, sizeof trailer)) {
        err = "snapshot: truncated trailer";
        return false;
    }
    const uint64_t total = get64(trailer);
    const uint64_t want = get64(trailer + 8);
    if (total != fsz || at != fsz) {
        err = "snapshot: its length record disagrees";
        return false;
    }
    if (stream != want) {
        err = "snapshot: the stream checksum fails";
        return false;
    }
    if (!aligned && !kvbuf.empty()) s.kv.assign(kvbuf.data(), kvbuf.size());   // v1/v2 path: one copy into the image

    s.ckpts.reserve(s.ckpt_pos.size());
    uint64_t ckpt_bytes = 0;
    for (size_t i = 0; i < s.ckpt_pos.size(); ++i) {
        const auto o = ckpts.find(kItemCkptBase + (uint32_t) i);
        if (o == ckpts.end()) {
            err = "snapshot: a checkpoint buffer is missing";
            return false;
        }
        if (i == 0) ckpt_bytes = o->second.size();
        else if (o->second.size() != ckpt_bytes) {
            err = "snapshot: checkpoint buffers of different sizes";
            return false;
        }
        s.ckpts.push_back(std::move(o->second));
    }
    if (s.ckpt_pos.empty()) {
        err = "snapshot: an empty chain";
        return false;
    }
    for (size_t i = 0; i < s.ckpt_pos.size(); ++i) {
        const int64_t p = s.ckpt_pos[i];
        if (p <= 0 || p > (int64_t) s.tokens.size() || (i > 0 && p <= s.ckpt_pos[i - 1])) {
            err = "snapshot: its chain's positions are wrong";
            return false;
        }
    }
    snap = std::move(s);
    read = fsz;
    return true;
}

bool spill_read_header(const std::filesystem::path& path, uint64_t& fp_hash, uint64_t& fp_text_len, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    uint8_t h[kHeaderBytes];
    if (!f || !f.read((char*) h, (std::streamsize) sizeof h)) {
        err = "snapshot header unreadable";
        return false;
    }
    const auto format = get32(h + 4);
    if (get32(h) != kSpillMagic || !supported_spill_format(format)) {
        err = "not a snapshot";
        return false;
    }
    fp_hash = get64(h + 8);
    fp_text_len = get32(h + 16);
    return true;
}

// ---------------------------------------------------------------- the tier

/// The filename's readable part: the client's own conversation id, kept to characters that are safe in a
/// filename on every platform ([A-Za-z0-9_-], anything else becomes '-'), capped at 64 chars.
std::string sanitize_chat_name(std::string_view raw) {
    std::string out;
    for (size_t i = 0; i < raw.size() && i < 64; ++i) {
        const char c = raw[i];
        const bool safe =
            (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        out += safe ? c : '-';
    }
    return out;
}

/// The file key names the chat readably and stays resolvable: `<name>-<hash8>`, or `<hash8>` when the client
/// gave no id.  The hash computation is unchanged - only its use in the name is truncated; the index line
/// still carries the full 64-hex hash, so two chats sharing a hash8 prefix are told apart there, and the
/// colliding chat falls back to its full hash in the filename.
std::string short_file_key(const std::string& name, const std::string& chat) {
    const std::string key = name.empty() ? chat.substr(0, 8) : name + "-" + chat.substr(0, 8);
    // the id must not make a name so long the tier's own limits stop fitting
    if (key.size() > 128) return chat.substr(0, 8);
    return key;
}

/// A full identity hash as it appears in the index: exactly 64 hex chars.
bool is_hex64(std::string_view key) {
    return key.size() == 64 && key.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

/// Whether a file key is a short name: filename-safe characters, and either the conversation's id itself (the
/// tier's name-keyed file, at most the sanitizer's 64 characters) or the legacy `<name>-<hash8>` shape whose
/// tail after the last '-' is exactly the 8-hex hash prefix.  Names this rejects are never written.
bool is_short_key(std::string_view value) {
    if (value.empty() || value.size() > 140) return false;
    for (const char c : value)
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'))
            return false;
    const size_t dash = value.find_last_of('-');
    if (dash != std::string_view::npos) {
        const std::string_view tail = value.substr(dash + 1);
        if (tail.size() == 8 && tail.find_first_not_of("0123456789abcdef") == std::string_view::npos) return true;
    }
    return value.size() <= 64;
}

struct ConversationSpill::Impl {
    WriteObserver write_observer;
    mutable std::mutex mu;
    std::mutex writes;
    std::shared_mutex published_paths;
    std::filesystem::path dir;
    std::string prefix = "conv";
    SpillFingerprint fp;
    SpillBudget budget;
    uint64_t min_free = 0;
    SpillCost cost;
    std::vector<SpillEntry> entries;              // oldest serial first
    std::unordered_map<uint64_t, size_t> index;   // serial -> position
    uint64_t next_serial = 1;
    uint64_t use_clock = 0;
    uint64_t generation = 0;
    uint64_t idle_expiry = 0;   // seconds an untouched snapshot survives; 0: never expires
    size_t expirations = 0;
    size_t evictions = 0;
    uint64_t reclaimed = 0;    // bytes the LRU evictions gave back to the budget
    size_t replacements = 0;   // older generations of a chat retired when its newer snapshot committed
    size_t invalidations = 0;
    size_t conversations = 0;   // distinct chats the entries describe (recomputed by reindex)

    bool expired_now(const SpillEntry& e) const {
        // an entry retires when it has passed either the expiry in force now or the one in force at its last
        // timer reset (a flag raised later does not resurrect a snapshot that had already run out).  A missing
        // timer (0) never expires: the safe side of "chat history stays intact"
        const uint64_t now = now_epoch();
        if (e.idle_at == 0) return false;
        if (idle_expiry > 0 && e.idle_at + idle_expiry <= now) return true;
        return e.idle_expiry > 0 && e.idle_at + e.idle_expiry <= now;
    }

    void reindex() {
        index.clear();
        for (size_t i = 0; i < entries.size(); ++i) index[entries[i].serial] = i;
        count_conversations();
    }
    /// How many distinct chats the entries belong to.  Two states are the same chat when one's token ids are a
    /// prefix of the other's (a conversation saved again as it grew), so the count can be below the number of
    /// files while every file still describes a different moment.  Grouped transitively, which is what the
    /// prefix relation means here: states of one chat form a chain, not a clique.
    void count_conversations() {
        const size_t n = entries.size();
        conversations = n;
        if (n < 2) return;
        std::vector<size_t> parent(n);
        for (size_t i = 0; i < n; ++i) parent[i] = i;
        const auto root = [&](size_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j) {
                if (entries[i].chat != entries[j].chat) continue;
                const std::vector<int64_t>& a = entries[i].tokens;
                const std::vector<int64_t>& b = entries[j].tokens;
                const size_t m = std::min(a.size(), b.size());
                if (!std::equal(a.begin(), a.begin() + (std::ptrdiff_t) m, b.begin(), b.begin() + (std::ptrdiff_t) m))
                    continue;
                const size_t ra = root(i), rb = root(j);
                if (ra != rb) {
                    parent[ra] = rb;
                    --conversations;
                }
            }
    }
    size_t find(uint64_t serial) const {
        const auto it = index.find(serial);
        return it == index.end() ? SIZE_MAX : it->second;
    }
    std::filesystem::path file_for(uint64_t serial) const {
        return dir / (prefix + "-" + std::to_string(serial) + ".spill");
    }
    std::filesystem::path stable_file(const SpillEntry& e) const {
        return dir / (prefix + "-" + e.file_key + ".spill");
    }
    std::filesystem::path pending_file(const SpillEntry& e) const {
        auto path = stable_file(e);
        path += "." + std::to_string(e.serial) + ".pending";
        return path;
    }
    bool write_index_locked() {
        const std::filesystem::path p = dir / "index.txt";
        auto t = p;
        t += ".tmp";
        std::ostringstream index_text;
        index_text << "# lamina conversation spill index v2\n"
                   << "fingerprint " << q(fp.text) << "\n";
        for (const SpillEntry& e : entries) {
            index_text << "entry " << e.serial << " " << e.bytes << " " << e.stamp << " " << e.idle_at << " "
                       << e.idle_expiry << " " << e.tokens.size() << " " << e.kv_cells << " " << e.kv_bytes << " "
                       << e.ckpt_pos.size() << " " << e.imgs.size();
            for (const int64_t pos : e.ckpt_pos) index_text << " " << pos;
            for (const ImgKey& im : e.imgs) index_text << " " << im.start << ":" << im.hash;
            if (!e.chat.empty()) index_text << " " << e.chat << " " << e.revision;
            // the name is only a label: if it ever equals the chat hash it would confuse the line parser
            // (the chat field must be immediately followed by the revision), so it is dropped from the index
            if (!e.chat_name.empty() && e.chat_name != e.chat) index_text << " chat_name=" << e.chat_name;
            if (!e.file_key.empty()) index_text << " file=" << e.file_key;
            index_text << "\n";
        }
        const std::string contents = std::move(index_text).str();
        uint64_t free_now = 0;
        if (!volume_free(dir, free_now) || free_now < min_free || contents.size() + 65536 > free_now - min_free)
            return false;
        std::ofstream f(t, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(contents.data(), (std::streamsize) contents.size());
        f.close();
        if (f && flush_file(t) && publish_file(t, p, true)) return true;
        std::error_code ec;
        std::filesystem::remove(t, ec);
        return false;
    }
    bool drop_locked(size_t i) {
        std::error_code ec;
        std::filesystem::remove(entries[i].file, ec);
        if (ec) return false;
        budget.drop(entries[i].bytes);
        entries.erase(entries.begin() + (std::ptrdiff_t) i);
        reindex();
        return true;
    }
    bool evict_lru_locked(const std::string& protected_chat = {}, uint64_t protected_serial = 0) {
        size_t pick = entries.size();
        for (size_t i = 0; i < entries.size(); ++i)
            if (entries[i].serial != protected_serial &&
                (protected_chat.empty() || entries[i].chat != protected_chat) &&
                (pick == entries.size() || entries[i].stamp < entries[pick].stamp))
                pick = i;
        if (pick == entries.size()) return false;
        const uint64_t gone = entries[pick].bytes;   // before the drop erases it
        if (!drop_locked(pick)) return false;
        ++evictions;
        reclaimed += gone;
        return true;
    }
};

ConversationSpill::ConversationSpill() : impl_(new Impl()) {}
ConversationSpill::~ConversationSpill() { delete impl_; }

size_t ConversationSpill::open(const std::filesystem::path& dir, const std::string& file_prefix,
                               const SpillFingerprint& fp, uint64_t cap, uint64_t min_free_bytes, std::string& err,
                               uint64_t idle_expiry_s) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    Impl& in = *impl_;
    in.dir.clear();
    in.entries.clear();
    in.index.clear();
    in.budget = SpillBudget{cap, 0, 0};
    in.min_free = min_free_bytes;
    in.idle_expiry = idle_expiry_s;
    in.fp = fp;
    in.prefix = file_prefix.empty() ? "conv" : file_prefix;
    if (!fp.valid() || cap == 0) {
        err = "the disk tier is off";
        return 0;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec || !std::filesystem::is_directory(dir, ec)) {
        err = "spill folder " + dir.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
        return 0;
    }
    in.dir = dir;

    // 1. the index: its fingerprint line must match this engine's; entry lines are parsed and verified against
    //    their file (present, sized, same fingerprint in its header).  Foreign or unreadable files are removed.
    std::vector<SpillEntry> listed;
    {
        std::ifstream f(dir / "index.txt", std::ios::binary);
        std::string line;
        bool fp_seen = false;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string key;
            ls >> key;
            if (key == "fingerprint") {
                std::string rest;
                std::getline(ls, rest);
                const size_t b = rest.find_first_not_of(" \t");
                if (b != std::string::npos) rest = rest.substr(b);
                std::string text;
                // Older writers placed literal newlines inside this quoted field.
                while (!unq(rest, text) && rest.size() < in.fp.text.size() * 2 + 2 && std::getline(f, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    rest += '\n';
                    rest += line;
                }
                fp_seen = unq(rest, text) && SpillFingerprint::hash_text(text) == in.fp.hash;
                continue;
            }
            if (key != "entry" || !fp_seen) continue;
            SpillEntry e;
            uint64_t serial = 0, bytes = 0, stamp = 0, idle_at = 0;
            int64_t tokens = 0, kv_cells = 0;
            uint64_t kv_bytes = 0;
            uint32_t n_ckpts = 0, n_imgs = 0;
            // v2 carries the idle timer's wall-clock reset and the expiry in force at that reset, between the
            // stamp and the token count; v1 carries neither.  Epoch seconds are >= 1e9 and a token count never
            // is (the format caps ids far below), so the next field's magnitude tells the two apart.  v1 lines
            // take the timer from the snapshot file's own last write: first save, never rewritten in place.
            uint64_t a = 0;
            if (!(ls >> serial >> bytes >> stamp >> a)) continue;
            if (a >= 1000000000ull) {
                idle_at = a;
                if (!(ls >> e.idle_expiry >> tokens)) continue;
            } else tokens = (int64_t) a;
            if (!(ls >> kv_cells >> kv_bytes >> n_ckpts >> n_imgs)) continue;
            if (serial == 0 || bytes == 0 || tokens <= 0 || tokens > (int64_t) (kMaxItem / 8) || n_ckpts == 0 ||
                n_ckpts > 4096)
                continue;
            e.serial = serial;
            e.bytes = bytes;
            e.stamp = stamp;
            e.idle_at = idle_at;
            e.kv_cells = kv_cells;
            e.kv_bytes = kv_bytes;
            bool bad = false;
            for (uint32_t i = 0; i < n_ckpts; ++i) {
                int64_t p = 0;
                if (!(ls >> p) || p <= 0 || p > tokens) {
                    bad = true;
                    break;
                }
                e.ckpt_pos.push_back(p);
            }
            if (bad) continue;
            for (uint32_t i = 0; i < n_imgs; ++i) {
                std::string tok;
                if (!(ls >> tok)) {
                    bad = true;
                    break;
                }
                const size_t colon = tok.find(':');
                if (colon == std::string::npos) {
                    bad = true;
                    break;
                }
                e.imgs.push_back({std::atoll(tok.substr(0, colon).c_str()),
                                  std::strtoull(tok.substr(colon + 1).c_str(), nullptr, 10)});
            }
            if (bad) continue;
            std::string field;
            if (ls >> field && is_hex64(field)) {
                if (ls >> e.revision && e.revision != 0) e.chat = field;
                field.clear();
                ls >> field;
            }
            // chat_name= is optional, between the identity pair and file=; the spill layer never parses
            // it beyond keeping it for the filename, and it was already sanitized when written
            if (field.compare(0, 10, "chat_name=") == 0) {
                e.chat_name = field.substr(10);
                field.clear();
                ls >> field;
            }
            // file= takes either the old full-64-hex key or the new short key (readable id plus hex tail);
            // anything else names no file of ours, and the entry falls back to its serial name
            if (field.compare(0, 5, "file=") == 0) {
                const std::string_view value = std::string_view(field).substr(5);
                if (is_hex64(value) || is_short_key(value)) e.file_key = std::string(value);
            }
            e.file = e.file_key.empty() ? in.file_for(serial) : in.stable_file(e);
            if (!e.file_key.empty()) {
                const auto pending = in.pending_file(e);
                std::error_code pending_error;
                if (std::filesystem::is_regular_file(pending, pending_error) && !publish_file(pending, e.file, true))
                    e.file = pending;
            }
            listed.push_back(std::move(e));
        }
    }
    // the matching rule reads the actual token ids, so the listed stubs take theirs from each file's token region
    uint64_t used = 0;
    for (auto it = listed.begin(); it != listed.end();) {
        std::error_code e2;
        const uint64_t fsz = (uint64_t) std::filesystem::file_size(it->file, e2);
        uint64_t fh = 0, fl = 0;
        std::string e3;
        if (e2 || it->bytes != fsz || !spill_read_header(it->file, fh, fl, e3) || fh != in.fp.hash) {
            std::filesystem::remove(it->file, e2);
            ++in.invalidations;
            it = listed.erase(it);
            continue;
        }
        // a v1 line carried no idle timer: the snapshot file's own last write is its first save, under the
        // expiry in force now
        if (it->idle_at == 0) {
            it->idle_expiry = in.idle_expiry;
            const auto wt = std::filesystem::last_write_time(it->file, e2);
            if (!e2) {
                // file_clock is not the system clock: convert, then bound by the file's age (the mtime can
                // predate this tool's epoch after a copy or a clock change - an unknown-fresh entry expires
                // never, which is the safe side of "chat history stays intact")
                long long secs = -1;
                try {
                    secs = (long long) std::chrono::duration_cast<std::chrono::seconds>(
                               std::chrono::clock_cast<std::chrono::system_clock>(wt).time_since_epoch())
                               .count();
                } catch (const std::exception&) {
                    secs = -1;
                }
                if (secs < 0) it->idle_at = now_epoch();
                else {
                    // convert both sides to system_clock before subtracting: file_clock's epoch is not 1970
                    const auto wt_sys = std::chrono::clock_cast<std::chrono::system_clock>(wt);
                    const auto age = std::chrono::system_clock::now() - wt_sys;   // positive: written in the past
                    long long age_s = (long long) std::chrono::duration_cast<std::chrono::seconds>(age).count();
                    if (age_s < 0) age_s = 0;
                    if (age_s > 31557600ll)
                        age_s = 31557600ll;   // a year: a bogus mtime reads as old-but-not-forgotten
                    it->idle_at = now_epoch() - (uint64_t) age_s;
                }
            }
        }
        std::string e4;
        if (!spill_read_tokens(it->file, fl, it->tokens, e4)) {
            // a token region that will not read cleanly: the entry is unverifiable, drop it and its file
            std::filesystem::remove(it->file, e2);
            ++in.invalidations;
            it = listed.erase(it);
            continue;
        }
        // the chain's positions must be within the ids the file actually holds
        bool ok = !it->ckpt_pos.empty() && (int64_t) it->tokens.size() >= it->ckpt_pos.back();
        for (const int64_t p : it->ckpt_pos)
            if (p > (int64_t) it->tokens.size()) ok = false;
        if (!ok) {
            std::filesystem::remove(it->file, e2);
            ++in.invalidations;
            it = listed.erase(it);
            continue;
        }
        used += it->bytes;
        ++it;
    }
    // a shrunk budget: evict the least recently used until the listed entries fit
    std::sort(listed.begin(), listed.end(),
              [](const SpillEntry& a, const SpillEntry& b) { return a.serial < b.serial; });
    in.entries = listed;
    in.reindex();
    in.budget.used = used;
    while (in.budget.used > in.budget.cap && in.evict_lru_locked()) {}
    // idle expiry: a snapshot no user request has reused within `idle_expiry` seconds of its last reset goes -
    // disk and index line both.  Chat history is untouched: the worst case is the prompt reading again.
    if (in.idle_expiry > 0) {
        bool dropped_any = false;
        for (size_t i = in.entries.size(); i > 0; --i)
            if (in.expired_now(in.entries[i - 1])) {
                if (in.drop_locked(i - 1)) {
                    ++in.expirations;
                    dropped_any = true;
                }
            }
        if (dropped_any) in.write_index_locked();
    }
    // 2. orphans: any `<prefix>-*` spill file (complete or half-written) no surviving line names goes - an
    //    interrupted write, a stale entry, a foreign leftover
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.rfind(in.prefix + "-", 0) != 0) continue;
        const std::string_view tail = std::string_view(name).substr(in.prefix.size() + 1);
        const size_t split = tail.find(".spill");
        if (split == std::string_view::npos) continue;
        const auto key = tail.substr(0, split);
        const auto suffix = tail.substr(split + 6);
        const auto decimal = [](std::string_view value) {
            return !value.empty() && value.find_first_not_of("0123456789") == std::string_view::npos;
        };
        const bool stable = is_hex64(key) || is_short_key(key);
        const size_t marker = suffix.find(".pending");
        const bool pending = stable && marker != std::string_view::npos && marker > 1 && suffix.front() == '.' &&
                             decimal(suffix.substr(1, marker - 1)) &&
                             (suffix.substr(marker) == ".pending" || suffix.substr(marker) == ".pending.tmp");
        if (!(pending || ((stable || decimal(key)) && (suffix.empty() || suffix == ".tmp")))) continue;
        bool named = false;
        for (const SpillEntry& e : in.entries)
            if (e.file.filename() == it->path().filename()) {
                named = true;
                break;
            }
        std::error_code remove_error;
        if (!named && std::filesystem::is_regular_file(it->symlink_status(remove_error)) &&
            std::filesystem::remove(it->path(), remove_error)) {
            ++in.invalidations;
        }
    }
    // Existing snapshots already occupy disk space. Limit new growth to the
    // current headroom after cleanup, while preserving readable snapshots.
    uint64_t available = 0;
    const bool measured = volume_free(in.dir, available);
    const uint64_t headroom = measured && available > in.min_free ? available - in.min_free : 0;
    const uint64_t retained = std::min(in.budget.used, cap);
    in.budget.cap = retained + std::min(headroom, cap - retained);
    if (in.budget.cap == 0)
        err = measured ? "no startup space above the disk reserve" : "cannot query spill volume free space";

    uint64_t mx = 0;
    for (const SpillEntry& e : in.entries) mx = std::max(mx, e.serial);
    in.next_serial = mx + 1;
    in.use_clock = 0;
    for (const SpillEntry& e : in.entries) in.use_clock = std::max(in.use_clock, e.stamp);
    return in.entries.size();
}

void ConversationSpill::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->entries.clear();
    impl_->reindex();
    impl_->budget.used = impl_->budget.reserved = 0;
    impl_->dir.clear();
}

bool ConversationSpill::enabled() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return !impl_->dir.empty() && impl_->budget.cap > 0;
}
uint64_t ConversationSpill::cap() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->budget.cap;
}
uint64_t ConversationSpill::bytes() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->budget.used;
}
size_t ConversationSpill::size() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->entries.size();
}
size_t ConversationSpill::conversations() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->conversations;
}
uint64_t ConversationSpill::evictions() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->evictions;
}
uint64_t ConversationSpill::reclaimed_bytes() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->reclaimed;
}
size_t ConversationSpill::replacements() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->replacements;
}
size_t ConversationSpill::invalidations() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->invalidations;
}
size_t ConversationSpill::expirations() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->expirations;
}
SpillCost& ConversationSpill::cost() { return impl_->cost; }
const SpillCost& ConversationSpill::cost() const { return impl_->cost; }

uint64_t ConversationSpill::snap_bytes(const SpillSnapshot& s) { return s.bytes() + 65536; }

SpillSnapshot ConversationSpill::snapshot_of(const Seq& s, uint64_t ckpt_bytes) const {
    return snapshot_of(const_cast<Seq&>(s), ckpt_bytes, false);
}

SpillSnapshot ConversationSpill::snapshot_of(Seq& s, uint64_t ckpt_bytes, bool steal_kv) const {
    SpillSnapshot out;
    out.tokens = s.tokens;
    out.imgs = s.imgs;
    out.kv_cells = s.kv_cells;
    out.chat = s.chat;
    out.chat_name = s.chat_name;
    out.revision = s.revision;
    out.expected_cells = s.expected_cells;   // put()'s completeness rule: what prompt this stream was serving
    out.previous_serial = s.disk_serial;
    for (const Ckpt& c : s.ckpts) {
        out.ckpt_pos.push_back(c.pos);
        std::vector<uint8_t> b(ckpt_bytes);
        if (c.host) std::memcpy(b.data(), c.host, ckpt_bytes);
        out.ckpts.push_back(std::move(b));
    }
    if (steal_kv && s.kv) {
        out.kv.adopt(std::move(s.kv), s.kv_bytes);
        s.kv_bytes = 0;
    }   // the buffer moves; the Seq is left empty
    else if (s.kv)
        out.kv.assign(s.kv.get(), s.kv_bytes);
    // the identity: a caller's 64-hex hash rides as it is; otherwise it is derived into one.  The derivation keys
    // on the conversation's STABLE identity - its canonical id, carried as chat_name on both the live and the park
    // path - so a conversation keeps ONE snapshot across turns and restarts.  Deriving it from the token stream
    // (as an earlier build did) re-keyed the snapshot on every turn, because the stream grows: that was the churn.
    // Only an anonymous conversation (no id at all) falls back to its stream's fingerprint, which moves as it
    // grows - the anonymous case's cost, and the only case left that does.
    const bool hex64 = out.chat.size() == 64 && out.chat.find_first_not_of("0123456789abcdef") == std::string::npos;
    if (!hex64) {
        uint64_t h;
        if (!s.chat_name.empty()) {
            h = fnv1a(s.chat_name.data(), s.chat_name.size());
        } else if (!s.chat.empty() && s.chat.find_first_not_of("0123456789") == std::string::npos) {
            h = fnv1a(s.chat.data(), s.chat.size());   // the park's numeric stream fingerprint
        } else {
            h = fnv1a(s.tokens.data(), s.tokens.size() * sizeof(int64_t));
            h = fnv1a(&h, sizeof h, fnv1a(s.imgs.data(), s.imgs.size() * sizeof(ImgKey)));
        }
        const uint64_t h2 = fnv1a(&h, sizeof h, h ^ 0x9E3779B97F4A7C15ull);
        char hex[65];
        std::snprintf(hex, sizeof hex, "%016llx%016llx%016llx%016llx", (unsigned long long) h, (unsigned long long) h2,
                      (unsigned long long) (h ^ h2), (unsigned long long) fnv1a(&h, sizeof h, h2));
        out.chat = hex;
    }
    if (out.revision == 0) out.revision = 1;   // put()'s same-chat rule needs a stamp
    return out;
}

void ConversationSpill::set_write_observer(WriteObserver observer) {
    std::lock_guard<std::mutex> lock(impl_->writes);
    impl_->write_observer = std::move(observer);
}

bool ConversationSpill::put(const SpillSnapshot& snap, uint64_t* serial_out, std::string& err,
                            const std::function<void()>& before_write, bool* wrote_out, uint64_t* bytes_out,
                            bool prefer_capture) {
    Impl& in = *impl_;
    if (wrote_out) *wrote_out = false;   // set once the file is committed; a dedup hit leaves it false
    if (bytes_out) *bytes_out = 0;
    std::lock_guard<std::mutex> write_lock(in.writes);
    SpillEntry e;
    std::filesystem::path tmp;
    uint64_t generation = 0;
    uint64_t legacy_serial = 0;
    {
        std::lock_guard<std::mutex> lk(in.mu);
        if (in.dir.empty() || in.budget.cap == 0) {
            err = "the disk tier is off";
            return false;
        }
        if (!writable_snapshot(snap, in.fp)) {
            err = "snapshot exceeds its format limits";
            return false;
        }
        if (!snap.chat.empty() && (snap.chat.size() != 64 || snap.revision == 0 ||
                                   snap.chat.find_first_not_of("0123456789abcdef") != std::string::npos)) {
            err = "invalid snapshot chat identity";
            return false;
        }
        const uint64_t need = file_bytes(snap, in.fp);
        if (need > in.budget.cap) {
            err = "larger than the whole disk tier";
            return false;
        }

        // Leave room for allocation rounding and the temporary index beside the old index.
        uint64_t overhead = 65536 + in.fp.text.size() * 4 + 128 + snap.ckpt_pos.size() * 24 + snap.imgs.size() * 48;
        for (const SpillEntry& entry : in.entries)
            overhead += 128 + entry.ckpt_pos.size() * 24 + entry.imgs.size() * 48;
        uint64_t free_now = 0;
        if (!volume_free(in.dir, free_now)) {
            err = "cannot query spill volume free space";
            return false;
        }
        const uint64_t room = free_now >= in.min_free ? free_now - in.min_free : 0;
        const uint64_t deficit = overhead + need > room ? overhead + need - room : 0;
        const uint64_t reserve_deficit = in.min_free > free_now ? in.min_free - free_now : 0;
        if (reserve_deficit > in.budget.used || deficit > in.budget.used - reserve_deficit) {
            err = "the disk tier's volume is below its free-space reserve";
            return false;
        }
        if (!snap.chat.empty() && snap.previous_serial != 0) {
            const size_t i = in.find(snap.previous_serial);
            if (i != SIZE_MAX && in.entries[i].chat.empty()) {
                const auto& legacy = in.entries[i];
                int64_t image_prefix = 0;
                reusable_parts(legacy.tokens, legacy.imgs, legacy.ckpt_pos, snap.tokens, snap.imgs, false, nullptr,
                               &image_prefix);
                const size_t longer = std::max(legacy.tokens.size(), snap.tokens.size());
                // Adopt only the legacy file actually used to resume this nearly identical prompt.
                if ((size_t) image_prefix >= longer - longer / 100) legacy_serial = legacy.serial;
            }
        }
        uint64_t replacing = 0;
        // Completeness against the prompt this capture was serving (SequenceCache::begin's ids: the
        // park-refusal capture of a 660K prompt whose engine had fed 258,048 cells is `partial` - its stream
        // is a truncated head, not a generation of the chat).  Two rules, one per direction:
        //   * a partial capture never supersedes an entry that holds at least as much of the stream as it
        //     does: the deeper entry stands and the truncated capture is dropped unwritten.  Without this a
        //     refusal capture could bury a bigger snapshot and freeze the lineage one level down - the
        //     2026-11-27 d3174ac0 case, run the other way.  (A legacy complete entry - written before any
        //     capture carried an expectation - that is shorter than this partial head still loses: nothing
        //     can tell it was fuller once, and it holds less now.  That is the accepted, narrow exception.)
        //   * a complete capture replaces every older entry of its chat (the revision clock orders them);
        //     its stream reaches the prompt it served, so what it retires offered nothing deeper - this is
        //     how the frozen 258,048-cell head of 2026-11-27 gives way to the grown capture without anyone
        //     deleting a snapshot.
        // expected_cells == 0: nothing was known short of the prompt;
        // the entry stands as it always did - backward compatible with every pre-identity and v1/v2 flow.
        // The entry's side of the comparison is its token count only: no checkpoint-position or byte-size
        // proxy for quality (a refusal capture's chain ends AT its truncated stream, so a position test
        // misreads a frozen head as complete).  What the capture's own expectation says is all either side
        // can legitimately know.  One cell of tolerance: the feed's last checkpoint sits at n-1 or n-2 (the
        // prompt's last token is often processed by the first decode window), so a stream at expected-1 is
        // whole for the request - the same convention SequenceCache::recapture_grown applies.
        const bool partial = snap.expected_cells > 0 && (int64_t) snap.tokens.size() < snap.expected_cells - 1;
        const std::string snap_name = sanitize_chat_name(snap.chat_name);
        for (const SpillEntry& entry : in.entries) {
            if (entry.serial == legacy_serial) {
                replacing += entry.bytes;
                continue;
            }
            // The conversation's stable id pairs two saves of one chat even when their 64-hex identities
            // differ (an older build keyed the snapshot on a stream fingerprint that moved as the chat grew).
            const bool same_chat = !snap_name.empty() && entry.chat_name == snap_name;
            if (!same_chat && entry.chat != snap.chat) continue;
            if (!snap.chat.empty()) {
                if (partial && entry.tokens.size() >= snap.tokens.size()) {
                    if (prefer_capture) {
                        err = "the resident capture is incomplete; kept the existing snapshot";
                        return false;
                    }
                    if (serial_out) *serial_out = entry.serial;
                    if (bytes_out) *bytes_out = entry.bytes;
                    return true;   // the fuller entry stands; the truncated capture is dropped unwritten
                }
                if (same_chat) {
                    const bool identical = entry.tokens == snap.tokens && entry.imgs == snap.imgs &&
                                           entry.ckpt_pos == snap.ckpt_pos && entry.kv_cells == snap.kv_cells;
                    if (identical || (!prefer_capture && !partial && entry.tokens.size() > snap.tokens.size())) {
                        if (serial_out) *serial_out = entry.serial;
                        if (bytes_out) *bytes_out = entry.bytes;
                        return true;   // unchanged, or a fuller generation of the same chat stands: no rewrite
                    }
                    replacing += entry.bytes;
                    continue;   // this capture supersedes; its file replaces the old one atomically
                }
                if (!prefer_capture && entry.revision >= snap.revision) {
                    if (serial_out) *serial_out = entry.serial;
                    if (bytes_out) *bytes_out = entry.bytes;
                    return true;   // the newer capture stands; this entry leaves with it
                }
                replacing += entry.bytes;
                continue;
            }
            // the pre-identity dedup, unchanged: an anonymous snapshot identical to a listed entry is that entry
            if (entry.tokens == snap.tokens && entry.imgs == snap.imgs && entry.ckpt_pos == snap.ckpt_pos) {
                if (serial_out) *serial_out = entry.serial;
                if (bytes_out) *bytes_out = entry.bytes;
                return true;
            }
        }
        e.chat = snap.chat;
        e.revision = snap.revision;
        e.chat_name = sanitize_chat_name(snap.chat_name);   // sanitized again at the boundary: an index token
        e.tokens = snap.tokens;
        e.imgs = snap.imgs;
        e.kv_cells = snap.kv_cells;
        e.kv_bytes = snap.kv.size();
        e.stamp = ++in.use_clock;
        e.idle_at = now_epoch();   // the idle timer starts at the snapshot's first save
        e.idle_expiry = in.idle_expiry;
        generation = in.generation;
        e.ckpt_pos = snap.ckpt_pos;
        e.serial = in.next_serial++;
        if (!e.chat.empty()) {
            // One file per conversation, named by its stable id: a named chat always rewrites the same
            // `conv-<id>.spill`, so an update atomically replaces that one file and the older generation's
            // file goes with the replaced-entry cleanup below.  A nameless chat keeps the hash-shaped key;
            // two whose hash8 collide are decided by the full hash the index holds - the later one falls
            // back to its full hash, exactly like the old format.
            if (!e.chat_name.empty()) {
                e.file_key = e.chat_name;
            } else {
                e.file_key = short_file_key("", e.chat);
                for (const SpillEntry& o : in.entries)
                    if (o.file_key == e.file_key && o.chat != e.chat) {
                        e.file_key = e.chat;
                        break;
                    }
            }
        }
        e.file = e.file_key.empty() ? in.file_for(e.serial) : in.pending_file(e);
        tmp = e.file;
        tmp += ".tmp";
        while (in.budget.used - replacing > in.budget.cap - need || free_now < in.min_free ||
               free_now - in.min_free < overhead + need) {
            if (!in.evict_lru_locked(snap.chat, legacy_serial) || !volume_free(in.dir, free_now)) {
                err = "cannot reclaim enough space for the snapshot";
                return false;
            }
        }
    }
    uint64_t written = 0;
    if (before_write) before_write();
    // This scope covers the file write and commit, and reports completion after the index lock
    // is released but before another writer can begin.
    struct WriteReport {
        const WriteObserver& observer;
        const std::string& chat;
        uint64_t committed_bytes = 0;

        void notify(std::optional<uint64_t> result, const std::string& label = {}) const noexcept {
            if (!observer || chat.empty()) return;
            try {
                observer(chat, label, result);
            } catch (...) {}   // telemetry must not affect snapshot persistence
        }
        ~WriteReport() { notify(committed_bytes); }
    } report{in.write_observer, snap.chat};
    report.notify(std::nullopt, e.chat_name);
    if (!spill_write_file(tmp, snap, in.fp, written, err)) return false;
    std::unique_lock paths(in.published_paths);
    std::lock_guard<std::mutex> lk(in.mu);
    uint64_t free_now = 0;
    if (generation != in.generation || !volume_free(in.dir, free_now) || free_now < in.min_free ||
        !publish_file(tmp, e.file, false)) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        err = "the snapshot could not be committed";
        return false;
    }
    // Keep the previous files until the replacement index is published.
    std::vector<SpillEntry> replaced;
    if (!e.chat.empty()) {
        replaced.reserve(in.entries.size());
        for (size_t i = in.entries.size(); i > 0; --i) {
            // a named chat retires by its id, whatever 64-hex identity each generation carried; a nameless
            // one still retires by its hash, plus any legacy entry this fetch adopted
            const bool mine =
                e.chat_name.empty() ? in.entries[i - 1].chat == e.chat : in.entries[i - 1].chat_name == e.chat_name;
            if (!mine && in.entries[i - 1].serial != legacy_serial) continue;
            in.budget.drop(in.entries[i - 1].bytes);
            replaced.push_back(std::move(in.entries[i - 1]));
            in.entries.erase(in.entries.begin() + (std::ptrdiff_t) (i - 1));
        }
    }
    e.bytes = written;
    in.entries.push_back(std::move(e));
    in.reindex();
    in.budget.used += written;
    // subsumed generations: a conversation saved again as it grew leaves the older snapshot behind.  It is
    // useless once the newer one covers everything it could ever offer: its ids a strict prefix of the new
    // ones, its images all present, and its checkpoint positions all present too (a checkpoint only the old
    // one holds could win a restore for a prompt that diverges before the new chain reaches it, so that case
    // keeps both).  The retirement waits for the index commit that lists the new entry: a failed commit
    // rolls back only the new one, and the covered generation survives to be tried again next time.
    std::vector<uint64_t> covered;
    {
        const SpillEntry& nu = in.entries.back();
        for (const SpillEntry& o : in.entries)
            if (o.serial != nu.serial && o.chat.empty() && nu.chat.empty() && o.tokens.size() < nu.tokens.size() &&
                std::equal(o.tokens.begin(), o.tokens.end(), nu.tokens.begin())) {
                bool ok = true;
                for (const ImgKey& im : o.imgs)
                    if (std::find(nu.imgs.begin(), nu.imgs.end(), im) == nu.imgs.end()) {
                        ok = false;
                        break;
                    }
                if (ok)
                    for (int64_t p : o.ckpt_pos)
                        if (std::find(nu.ckpt_pos.begin(), nu.ckpt_pos.end(), p) == nu.ckpt_pos.end()) {
                            ok = false;
                            break;
                        }
                if (ok) covered.push_back(o.serial);
            }
    }
    if (!in.write_index_locked()) {
        in.drop_locked(in.entries.size() - 1);
        for (SpillEntry& old : replaced) {
            in.budget.used += old.bytes;
            in.entries.push_back(std::move(old));
        }
        in.reindex();
        err = "the snapshot index could not be committed";
        return false;
    }
    // The committed index names this serial's pending file if the final rename was interrupted.
    SpillEntry& current = in.entries.back();
    if (!current.file_key.empty()) {
        const auto stable = in.stable_file(current);
        if (publish_file(current.file, stable, true)) current.file = stable;
    }
    for (const SpillEntry& old : replaced) {
        if (old.file == current.file) continue;
        std::error_code ec;
        std::filesystem::remove(old.file, ec);
        ++in.replacements;   // the chat's older generation, retired by this one (not an eviction: the space was
                             // given back to the same conversation's newer snapshot)
    }
    for (uint64_t serial : covered) {
        const size_t i = in.find(serial);
        if (i != SIZE_MAX) {
            in.drop_locked(i);
            ++in.replacements;
        }   // re-resolve: drops shift positions
    }
    if (!covered.empty()) in.write_index_locked();
    if (serial_out) *serial_out = in.entries.back().serial;
    if (wrote_out) *wrote_out = true;
    if (bytes_out) *bytes_out = written;
    report.committed_bytes = written;
    return true;
}

bool ConversationSpill::has_snapshot(const Seq& seq) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (const SpillEntry& entry : impl_->entries) {
        if (entry.tokens != seq.tokens || entry.imgs != seq.imgs || entry.kv_cells != seq.kv_cells ||
            entry.kv_bytes != seq.kv_bytes || entry.ckpt_pos.size() != seq.ckpts.size() || impl_->expired_now(entry))
            continue;
        if (std::equal(entry.ckpt_pos.begin(), entry.ckpt_pos.end(), seq.ckpts.begin(),
                       [](int64_t pos, const Ckpt& ckpt) { return pos == ckpt.pos; }))
            return true;
    }
    return false;
}

uint64_t ConversationSpill::restore_bytes(uint64_t serial, uint64_t checkpoint_bytes) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t index = impl_->find(serial);
    if (index == SIZE_MAX) return 0;
    const SpillEntry& entry = impl_->entries[index];
    return entry.bytes + entry.ckpt_pos.size() * checkpoint_bytes;
}

int64_t ConversationSpill::best(const std::vector<int64_t>& ids, const std::vector<ImgKey>& imgs) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    int64_t best = -1;
    for (const SpillEntry& e : impl_->entries) {
        if (impl_->expired_now(e)) continue;   // an expired snapshot answers no request
        const int64_t r = reusable_parts(e.tokens, e.imgs, e.ckpt_pos, ids, imgs, false);
        if (r > best) best = r;
    }
    return best;
}

uint64_t ConversationSpill::best_serial(const std::vector<int64_t>& ids, const std::vector<ImgKey>& imgs) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    int64_t best = -1;
    uint64_t serial = 0;
    for (const SpillEntry& e : impl_->entries) {
        if (impl_->expired_now(e)) continue;   // an expired snapshot answers no request
        const int64_t r = reusable_parts(e.tokens, e.imgs, e.ckpt_pos, ids, imgs, false);
        if (r >= best && r > 0) {
            best = r;
            serial = e.serial;
        }   // ties prefer the newer entry
    }
    return serial;
}

std::string ConversationSpill::match_report(const std::vector<int64_t>& ids, const std::vector<ImgKey>& imgs,
                                            int64_t min_prefix, bool diverge) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    int64_t win = -1;
    uint64_t win_serial = 0;
    for (const SpillEntry& e : impl_->entries)
        if (!impl_->expired_now(e)) {
            const int64_t r = reusable_parts(e.tokens, e.imgs, e.ckpt_pos, ids, imgs, false);
            if (r >= win && r > 0) {
                win = r;
                win_serial = e.serial;
            }
        }
    std::string out;
    char line[512];
    for (const SpillEntry& e : impl_->entries) {
        if (impl_->expired_now(e)) continue;
        int64_t token_prefix = 0, image_prefix = 0;
        const int64_t r = reusable_parts(e.tokens, e.imgs, e.ckpt_pos, ids, imgs, false, &token_prefix, &image_prefix);
        if (r < min_prefix) continue;
        int64_t sel = -1;
        for (const int64_t p : e.ckpt_pos)
            if (p <= image_prefix && p > sel) sel = p;
        std::snprintf(line, sizeof line,
                      "entry %llu file=%s tokens=%zu imgs=%zu chat=%s name=%s "
                      "token_prefix=%lld image_prefix=%lld match=%lld selected_ckpt=%lld ckpts=%zu\n",
                      (unsigned long long) e.serial, e.file.filename().string().c_str(), e.tokens.size(), e.imgs.size(),
                      e.chat.empty() ? "-" : e.chat.substr(0, 8).c_str(),
                      e.chat_name.empty() ? "-" : e.chat_name.c_str(), (long long) token_prefix,
                      (long long) image_prefix, (long long) r, (long long) sel, e.ckpt_pos.size());
        out += line;
        // the saved stream vs. the incoming one: where they first part, with both cells shown -
        // a stale prefix reuse leaves the snapshot's tokens diverging inside what the match spans
        if (diverge && e.serial == win_serial && token_prefix > 0) {
            const int64_t m = std::min<int64_t>((int64_t) e.tokens.size(), (int64_t) ids.size());
            int64_t d = 0;
            while (d < m && e.tokens[(size_t) d] == ids[(size_t) d]) ++d;
            std::snprintf(line, sizeof line, "entry %llu stream: saved=%zu incoming=%zu first_divergence=%lld (%s)\n",
                          (unsigned long long) e.serial, e.tokens.size(), ids.size(), (long long) d,
                          d < m ? ("saved[" + std::to_string((long long) d) +
                                   "]=" + std::to_string((long long) e.tokens[(size_t) d]) +
                                   " vs incoming=" + std::to_string((long long) ids[(size_t) d]))
                                      .c_str()
                                : "identical to min length");
            out += line;
            // a short context window around the parting point, both sides
            if (d < m && d + 1 < m) {
                std::string saved, came;
                for (int64_t i = std::max<int64_t>(0, d - 3); i <= std::min(m - 1, d + 3); ++i) {
                    saved +=
                        (i == d ? "[" : "") + std::to_string((long long) e.tokens[(size_t) i]) + (i == d ? "]" : " ");
                    came += (i == d ? "[" : "") + std::to_string((long long) ids[(size_t) i]) + (i == d ? "]" : " ");
                }
                out += "entry " + std::to_string((unsigned long long) e.serial) + " around " +
                       std::to_string((long long) d) + ": saved " + saved + "| incoming " + came + "\n";
            }
        }
    }
    return out;
}

bool ConversationSpill::take(uint64_t serial, SpillSnapshot& snap, uint64_t* read_bytes, std::string& err) {
    Impl& in = *impl_;
    std::filesystem::path f;
    {
        std::lock_guard<std::mutex> lk(in.mu);
        const size_t i = in.find(serial);
        if (i == SIZE_MAX) {
            err = "no such disk entry";
            return false;
        }
        f = in.entries[i].file;
        in.budget.drop(in.entries[i].bytes);
        if (read_bytes) *read_bytes = in.entries[i].bytes;
        in.entries.erase(in.entries.begin() + (std::ptrdiff_t) i);
        in.reindex();
        in.write_index_locked();
    }
    uint64_t read = 0;
    const bool ok = spill_read_file(f, in.fp, snap, read, err);
    std::error_code ec;
    std::filesystem::remove(f, ec);   // one restore per file: it is a RAM conversation again
    if (!ok) {
        std::lock_guard<std::mutex> lk(in.mu);
        ++in.invalidations;
    }
    return ok;
}

bool ConversationSpill::read(uint64_t serial, SpillSnapshot& snap, uint64_t* read_bytes, std::string& err,
                             const SpillReadProgress& progress) {
    Impl& in = *impl_;
    std::shared_lock paths(in.published_paths);
    std::filesystem::path file;
    std::string chat, chat_name;
    uint64_t revision = 0;
    {
        std::lock_guard<std::mutex> lk(in.mu);
        const size_t i = in.find(serial);
        if (i == SIZE_MAX) return false;
        if (in.expired_now(in.entries[i])) {
            // met by a request after its idle timer ran out: it goes, and the prompt reads again
            if (in.drop_locked(i)) ++in.expirations;
            in.write_index_locked();
            err = "the snapshot's idle timer expired";
            return false;
        }
        file = in.entries[i].file;
        chat = in.entries[i].chat;
        chat_name = in.entries[i].chat_name;
        revision = in.entries[i].revision;
    }
    uint64_t bytes = 0;
    if (!spill_read_file(file, in.fp, snap, bytes, err, progress)) return false;
    snap.chat = std::move(chat);
    snap.chat_name = std::move(chat_name);
    snap.revision = revision;
    if (read_bytes) *read_bytes = bytes;
    return true;
}

void ConversationSpill::touch(uint64_t serial) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t i = impl_->find(serial);
    if (i == SIZE_MAX) return;
    impl_->entries[i].stamp = ++impl_->use_clock;
    impl_->entries[i].idle_at = now_epoch();   // a user request reused it: the idle timer resets
    impl_->entries[i].idle_expiry = impl_->idle_expiry;
    // the timer and the LRU stamp persist: a restart right after a reuse must not see the pre-reuse clock,
    // or the snapshot expires against a use that really happened
    impl_->write_index_locked();
}

uint64_t ConversationSpill::idle_at(uint64_t serial) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t i = impl_->find(serial);
    return i == SIZE_MAX ? 0 : impl_->entries[i].idle_at;
}

uint64_t ConversationSpill::entry_idle_expiry(uint64_t serial) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t i = impl_->find(serial);
    return i == SIZE_MAX ? 0 : impl_->entries[i].idle_expiry;
}

bool ConversationSpill::expired(uint64_t serial) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t i = impl_->find(serial);
    return i != SIZE_MAX && impl_->expired_now(impl_->entries[i]);
}

bool ConversationSpill::drop_if_expired(uint64_t serial) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t i = impl_->find(serial);
    if (i == SIZE_MAX) return true;
    if (!impl_->expired_now(impl_->entries[i])) return false;
    if (impl_->drop_locked(i)) ++impl_->expirations;
    impl_->write_index_locked();
    return true;
}

bool ConversationSpill::drop(uint64_t serial) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t i = impl_->find(serial);
    if (i == SIZE_MAX) return false;
    if (!impl_->drop_locked(i)) return false;
    impl_->write_index_locked();
    return true;
}

size_t ConversationSpill::clear() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    ++impl_->generation;
    const size_t n = impl_->entries.size();
    for (size_t i = n; i > 0; --i) impl_->drop_locked(i - 1);
    impl_->write_index_locked();
    return n - impl_->entries.size();
}

size_t ConversationSpill::enforce() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    size_t n = 0;
    while (impl_->budget.used > impl_->budget.cap && impl_->evict_lru_locked()) ++n;
    if (n) impl_->write_index_locked();
    return n;
}

std::vector<SpillEntry> ConversationSpill::entries() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->entries;
}

// ---------------------------------------------------------------- the background writer

SpillWriter::SpillWriter(std::function<void(const SpillSnapshot&)> write, uint64_t byte_budget)
    : write_(std::move(write)), byte_budget_(byte_budget), th_([this] { run(); }) {}

SpillWriter::~SpillWriter() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        queue_.clear();
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

bool SpillWriter::can_accept_locked(uint64_t bytes) const {
    if (stop_ || queue_.size() >= kQueue) return false;
    if (byte_budget_ == 0) return true;
    // Only the QUEUED snapshots count against the byte budget: in disk-first every vacate spills, and one
    // big conversation's own write (10 GiB at 600k cells) would otherwise sit in flight and decline the
    // next - the cap exists to bound pending work, not to forbid the next spill while one runs.
    uint64_t held = 0;
    for (const auto& pending : queue_) held += pending.bytes();
    return held <= byte_budget_ && bytes <= byte_budget_ - held;
}

bool SpillWriter::can_accept(uint64_t bytes) const {
    std::lock_guard<std::mutex> lk(mu_);
    return can_accept_locked(bytes);
}

bool SpillWriter::push(SpillSnapshot&& s) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!can_accept_locked(s.bytes())) return false;
    queue_.push_back(std::move(s));
    cv_.notify_one();
    return true;
}

void SpillWriter::discard_queued() {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.clear();
}

void SpillWriter::stop_and_drain() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_one();
    if (th_.joinable()) th_.join();
}

void SpillWriter::run() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) return;
        SpillSnapshot snapshot = std::move(queue_.front());
        queue_.pop_front();
        in_flight_bytes_ = snapshot.bytes();
        lk.unlock();
        try {
            write_(snapshot);
        } catch (const std::exception&) {}
        snapshot = SpillSnapshot{};
        lk.lock();
        in_flight_bytes_ = 0;
    }
}

}   // namespace lamina::core
