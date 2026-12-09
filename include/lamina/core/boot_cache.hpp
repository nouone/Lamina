// include/lamina/core/boot_cache.hpp - what a start measured of the PC's GPUs, kept until the next boot or driver:
// lines of a text file in the user's cache folder, each one's first word the boot's key.
#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace lamina::core {

/// This boot and driver: the boot's time to 100 s (Windows) or its boot_id (Linux), then the CUDA driver's version;
/// empty where the boot has none (nothing is read or kept then).
std::string boot_key();
/// The file `name` in the user's cache folder (%LOCALAPPDATA%\lamina, $XDG_CACHE_HOME/lamina or ~/.cache/lamina), or
/// the one the environment variable `env` names; none (empty) where `env` is 0 or there is no such folder.
std::filesystem::path boot_cache_file(const char* name, const char* env);
/// The file's lines of boot `key`, each without the key and the space after it; none where `key` is empty.
std::vector<std::string> boot_cache_read(const std::filesystem::path& file, const std::string& key);
/// The file written again: its lines of boot `key` that `keep` keeps (given without the key), then `lines`, each after
/// the key; other boots' lines dropped.  Through a file of this process's own, renamed over it (another process may
/// write the file meanwhile); nothing where `file` or `key` is empty.
void boot_cache_write(const std::filesystem::path& file, const std::string& key,
                      const std::function<bool(const std::string&)>& keep, const std::vector<std::string>& lines);

}   // namespace lamina::core
