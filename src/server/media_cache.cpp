// src/server/media_cache.cpp - pictures' and videos' bytes kept in a folder by their hash (media_cache.hpp).
#include "media_cache.hpp"

#include "json.hpp"
#include "lamina/platform/whole_file.hpp"
#include "process.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace lamina {
namespace fs = std::filesystem;
namespace {

constexpr size_t kIdLen = 32;
constexpr std::string_view kUrlExt = ".url", kPartExt = ".part";
/// a half-written file this old is a server's that ended while writing it
constexpr auto kPartAge = std::chrono::hours(1);

enum class Kind { other, media, record, part };

bool hex32(std::string_view s) {
    return s.size() == kIdLen &&
           std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

/// what a file of the folder is, by its name: <id>, <id>.url, or either's <name>.<hex>.part while it is written
Kind kind_of(std::string_view name) {
    if (name.size() < kIdLen || !hex32(name.substr(0, kIdLen))) return Kind::other;
    const std::string_view rest = name.substr(kIdLen);
    if (rest.empty()) return Kind::media;
    if (rest == kUrlExt) return Kind::record;
    if (rest.size() > kPartExt.size() && rest.front() == '.' &&
        rest.compare(rest.size() - kPartExt.size(), kPartExt.size(), kPartExt) == 0)
        return Kind::part;
    return Kind::other;
}

void touch(const fs::path& p) {
    std::error_code ec;
    fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
}

}   // namespace

MediaCache::MediaCache(const std::string& dir, uint64_t max_bytes, std::function<bool(const std::string&)> busy)
    : max_(max_bytes), busy_(std::move(busy)) {
    if (max_bytes == 0) throw std::runtime_error("its size is 0");
    std::error_code ec;
    fs::path p = fs::absolute(u8_path(dir), ec).lexically_normal();
    if (!p.has_filename() && p.has_relative_path()) p = p.parent_path();   // ("/srv/cache/": the folder)
    fs::create_directories(p, ec);
    if (!fs::is_directory(p, ec)) throw std::runtime_error(u8_str(p) + " is not a folder and cannot be made one");
    dir_ = u8_str(p);
}

bool MediaCache::is_id(std::string_view id) { return hex32(id); }

std::string MediaCache::path_of(std::string_view name) const { return u8_str(u8_path(dir_) / u8_path(name)); }

std::string MediaCache::find(const std::string& id) {
    if (!is_id(id)) return {};
    const std::string path = path_of(id);
    std::error_code ec;
    if (!fs::is_regular_file(u8_path(path), ec)) return {};
    touch(u8_path(path));
    return path;
}

std::string MediaCache::put(const std::string& id, std::string_view bytes, std::string& err) {
    if (!is_id(id)) {
        err = "not a picture's or video's id";
        return {};
    }
    if (bytes.size() > max_) {
        err = "larger than the cache folder's " + std::to_string(max_ >> 20) + " MiB";
        return {};
    }
    const std::lock_guard<std::mutex> lk(mu_);
    if (std::string have = find(id); !have.empty()) return have;   // (the same bytes: the same name)
    const std::string path = path_of(id);
    const fs::path part = u8_path(path_of(id + "." + random_hex(12) + std::string(kPartExt)));
    std::error_code ec;
    try {
        write_file(part, bytes);
    } catch (const std::exception& e) {
        fs::remove(part, ec);
        err = e.what();
        return {};
    }
    fs::rename(part, u8_path(path), ec);
    if (ec) {
        err = ec.message();
        std::error_code e2;
        fs::remove(part, e2);
        return find(id);   // (another server's rename of the same bytes may have come first)
    }
    prune_locked(path);
    return path;
}

std::string MediaCache::adopt(const std::string& id, const std::string& path, std::string& err) {
    std::error_code ec;
    if (!is_id(id)) {
        err = "not a picture's or video's id";
        return {};
    }
    const uintmax_t size = fs::file_size(u8_path(path), ec);
    if (ec) {
        err = ec.message();
        return {};
    }
    if (size > max_) {
        err = "larger than the cache folder's " + std::to_string(max_ >> 20) + " MiB";
        return {};
    }
    const std::lock_guard<std::mutex> lk(mu_);
    std::string out = find(id);
    if (out.empty()) {
        fs::rename(u8_path(path), u8_path(path_of(id)), ec);
        if (ec) {   // another drive: copied under a name of its own, then renamed into place
            const fs::path part = u8_path(path_of(id + "." + random_hex(12) + std::string(kPartExt)));
            fs::copy_file(u8_path(path), part, ec);
            if (!ec) fs::rename(part, u8_path(path_of(id)), ec);
            if (ec) {
                err = ec.message();
                std::error_code e2;
                fs::remove(part, e2);
            }
        }
        out = find(id);   // (where this failed, another server's rename of the same bytes may have come first)
        if (out.empty()) return {};
        prune_locked(out);
    }
    fs::remove(u8_path(path), ec);   // (renamed: there is none)
    return out;
}

std::optional<MediaCache::UrlRecord> MediaCache::url(const std::string& url) {
    const fs::path p = u8_path(path_of(sha256_hex(url).substr(0, kIdLen) + std::string(kUrlExt)));
    json j;
    std::string text;
    if (!lamina::platform::read_whole_file(p, text) || !py_loads(text, j) || !j.is_object() || !is_id(jstr(j, "key")))
        return std::nullopt;
    touch(p);
    UrlRecord r;
    r.key = jstr(j, "key");
    r.etag = jstr(j, "etag");
    r.modified = jstr(j, "last_modified");
    r.cache_control = jstr(j, "cache_control");
    r.expires = jstr(j, "expires");
    if (const json& f = jget(j, "fresh_until"); f.is_number()) r.fresh_until = f.get<double>();
    return r;
}

void MediaCache::put_url(const std::string& url, const UrlRecord& r) {
    const json j = {{"key", r.key},
                    {"etag", r.etag},
                    {"last_modified", r.modified},
                    {"cache_control", r.cache_control},
                    {"expires", r.expires},
                    {"fresh_until", r.fresh_until}};
    const std::string name = sha256_hex(url).substr(0, kIdLen) + std::string(kUrlExt);
    const fs::path part = u8_path(path_of(name + "." + random_hex(12) + std::string(kPartExt)));
    std::error_code ec;
    try {
        write_file(part, py_dumps(j) + "\n");
    } catch (const std::exception&) {
        fs::remove(part, ec);
        return;
    }
    fs::rename(part, u8_path(path_of(name)), ec);
    if (ec) fs::remove(part, ec);
}

void MediaCache::prune(const std::string& keep) {
    const std::lock_guard<std::mutex> lk(mu_);
    prune_locked(keep);
}

void MediaCache::prune_locked(const std::string& keep) {
    struct File {
        fs::file_time_type time;
        std::string path;
        uintmax_t bytes;
    };
    std::vector<File> files;
    uint64_t total = 0;
    const auto now = fs::file_time_type::clock::now();
    std::error_code ec;
    for (fs::directory_iterator it(u8_path(dir_), ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = u8_str(it->path().filename());
        const Kind k = kind_of(name);
        std::error_code e2;
        if (k == Kind::other || !it->is_regular_file(e2)) continue;
        const std::string path = path_of(name);
        const auto t = fs::last_write_time(it->path(), e2);
        if (e2) continue;
        if (k == Kind::part) {
            if (now - t > kPartAge) fs::remove(it->path(), e2);
            continue;
        }
        const uintmax_t bytes = fs::file_size(it->path(), e2);
        if (e2) continue;
        files.push_back({t, path, bytes});
        total += bytes;
    }
    if (total <= max_) return;
    std::stable_sort(files.begin(), files.end(), [](const File& a, const File& b) { return a.time < b.time; });
    for (const File& f : files) {
        if (total <= max_) break;
        if (f.path == keep || (busy_ && busy_(f.path))) continue;
        std::error_code e2;
        if (fs::remove(u8_path(f.path), e2) && !e2) total -= f.bytes;   // (one another server holds open stays)
    }
}

MediaCache::Usage MediaCache::usage() {
    Usage u;
    std::error_code ec;
    for (fs::directory_iterator it(u8_path(dir_), ec), end; !ec && it != end; it.increment(ec)) {
        const Kind k = kind_of(u8_str(it->path().filename()));
        std::error_code e2;
        if ((k != Kind::media && k != Kind::record) || !it->is_regular_file(e2)) continue;
        const uintmax_t bytes = fs::file_size(it->path(), e2);
        if (e2) continue;
        ++u.files;
        u.bytes += bytes;
    }
    return u;
}

}   // namespace lamina
