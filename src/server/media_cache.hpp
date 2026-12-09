// src/server/media_cache.hpp - pictures' and videos' bytes kept in a folder by their hash, across restarts.
//
// The vision section's "cache_dir" (--vision-cache-dir): the uploads (POST /v1/media) and the bytes of the picture and
// video URLs the server downloads, each a file named by its id (32 hex digits of its SHA-256: an upload's lamina-media:
// id, the key a URL's bytes are known by), and for each URL a record of the id its last download had, with its
// server's validators and freshness (a file named by the URL's hash: the URL itself is not written).  A request naming
// an upload, or a URL whose bytes are there, has them read from the folder: after a restart too.  The folder's files
// stay within a size, the least recently used leaving first (a file's time is set each time it is used); a file larger
// than the whole size is not kept.  Servers may share a folder: a file is written under a name of its own and renamed
// into place.  Only files named as these are counted and removed: anything else in the folder stays as it is.
#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace lamina {

/// the cache folder's size where the section sets none
inline constexpr uint64_t kMediaCacheBytesDefault = (uint64_t) 1 << 30;

class MediaCache {
public:
    /// `busy`: whether this process still reads a file (its path as find() and put() give it), which no pruning
    /// removes. The folder is made where it is not there; std::runtime_error where it cannot be, or `max_bytes` is 0.
    MediaCache(const std::string& dir, uint64_t max_bytes, std::function<bool(const std::string&)> busy = {});
    const std::string& dir() const { return dir_; }
    /// whether `id` is one (32 hex digits, lowercase): a request's reference names a file only then
    static bool is_id(std::string_view id);
    /// the file of `id`, made the most recently used; "" where the folder has none
    std::string find(const std::string& id);
    /// `bytes` kept as `id` (where the folder has them already: that file, made the most recently used) -> its file;
    /// "" where they are not kept (`err`: why: over the folder's size, or the drive refused them)
    std::string put(const std::string& id, std::string_view bytes, std::string& err);
    /// the file `path` (a temporary of this process's) taken in as `id`: renamed, else copied and removed -> its file
    /// in the folder; "" where it is not taken (`err`: why; `path` stays)
    std::string adopt(const std::string& id, const std::string& path, std::string& err);
    /// a URL's last download: its bytes' id, its server's validators and caching headers, until when it is fresh
    struct UrlRecord {
        std::string key, etag, modified, cache_control, expires;
        double fresh_until = 0;   ///< seconds since 1970
    };
    /// `url`'s record, made the most recently used; none where the folder has none
    std::optional<UrlRecord> url(const std::string& url);
    void put_url(const std::string& url, const UrlRecord& r);
    /// the files over the folder's size removed, the least recently used first, never `keep` nor a busy one; a file
    /// left half written (a server that ended while writing it) an hour ago removed too
    void prune(const std::string& keep = {});
    struct Usage {
        size_t files = 0;
        uint64_t bytes = 0;
    };
    /// the files it counts, and their bytes
    Usage usage();

private:
    std::string path_of(std::string_view name) const;
    void prune_locked(const std::string& keep);
    std::string dir_;
    uint64_t max_;
    std::function<bool(const std::string&)> busy_;
    std::mutex mu_;   ///< this process's writes and prunes
};

}   // namespace lamina
