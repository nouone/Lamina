// src/core/boot_cache.cpp - see lamina/core/boot_cache.hpp.
#include "lamina/core/boot_cache.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "lamina/platform/spawn.hpp"
#include "lamina/platform/text.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace lamina::core {
namespace {

// a line's key, and the rest after the white space that follows it
bool split_key(const std::string& line, std::string& key, std::string& rest) {
    std::istringstream in(line);
    rest.clear();   // (getline leaves it as it was where the key ends the line)
    if (!(in >> key)) return false;
    std::getline(in, rest);
    rest = std::string(platform::trim(rest));
    return true;
}

#if defined(_WIN32)
// The boot's time as the kernel keeps it (NtQuerySystemInformation's SystemTimeOfDayInformation, whose first field it
// is), in seconds since 1601; 0 where it cannot be read.  Kept, so every read gives the same: the time less the ticks
// since the boot, read at once, gave two a second apart.
long long kernel_boot_seconds() {
    using Query = LONG(WINAPI*)(ULONG, void*, ULONG, ULONG*);
    constexpr ULONG kTimeOfDay = 3;                   // SystemTimeOfDayInformation
    constexpr size_t kTimeOfDayBytes = 48;            // (winternl.h's SYSTEM_TIMEOFDAY_INFORMATION)
    constexpr long long kTicksPerSecond = 10000000;   // (100 ns units)
    static const auto query = reinterpret_cast<Query>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation")));
    unsigned char info[kTimeOfDayBytes] = {};
    ULONG got = 0;
    long long boot = 0;
    if (query == nullptr || query(kTimeOfDay, info, (ULONG) sizeof info, &got) < 0 || got < sizeof boot) return 0;
    std::memcpy(&boot, info, sizeof boot);
    return boot / kTicksPerSecond;
}
#endif

}   // namespace

std::string boot_key() {
#if defined(_WIN32)
    // the boot's time to 100 s (a clock set moves it)
    const long long boot = kernel_boot_seconds();
    std::string key = boot > 0 ? "boot" + std::to_string(boot / 100) : std::string();
#else
    std::ifstream f("/proc/sys/kernel/random/boot_id");
    std::string key;
    std::getline(f, key);
    key = std::string(platform::trim(key));
#endif
    if (key.empty()) return key;   // (no boot of its own: nothing kept, as a cache kept past the boot would be)
    int drv = 0;
    if (cudaDriverGetVersion(&drv) != cudaSuccess) (void) cudaGetLastError();
    return key + "/" + std::to_string(drv);
}

std::filesystem::path boot_cache_file(const char* name, const char* env) {
    if (const char* v = std::getenv(env); v != nullptr && *v)
        return std::strcmp(v, "0") == 0 ? std::filesystem::path() : std::filesystem::path(v);
#if defined(_WIN32)
    const char* base = std::getenv("LOCALAPPDATA");
    if (base == nullptr || !*base) return {};
    return std::filesystem::path(base) / "lamina" / name;
#else
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x != nullptr && *x)
        return std::filesystem::path(x) / "lamina" / name;
    const char* home = std::getenv("HOME");
    if (home == nullptr || !*home) return {};
    return std::filesystem::path(home) / ".cache" / "lamina" / name;
#endif
}

std::vector<std::string> boot_cache_read(const std::filesystem::path& file, const std::string& key) {
    std::vector<std::string> out;
    if (file.empty() || key.empty()) return out;
    std::ifstream f(file);
    std::string line, k, rest;
    while (std::getline(f, line))
        if (split_key(line, k, rest) && k == key) out.push_back(rest);
    return out;
}

void boot_cache_write(const std::filesystem::path& file, const std::string& key,
                      const std::function<bool(const std::string&)>& keep, const std::vector<std::string>& lines) {
    if (file.empty() || key.empty()) return;
    std::vector<std::string> kept;
    for (const std::string& rest : boot_cache_read(file, key))
        if (keep(rest)) kept.push_back(rest);
    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(), ec);
    const std::filesystem::path tmp = file.string() + "." + std::to_string(platform::self_process_id()) + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return;
        for (const std::string& l : kept) f << key << " " << l << "\n";
        for (const std::string& l : lines) f << key << " " << l << "\n";
        f.close();
        if (!f) {   // (a full disk: the file stays as it was, not cut, its last line read as a number)
            std::filesystem::remove(tmp, ec);
            return;
        }
    }
    std::filesystem::rename(tmp, file, ec);
    if (ec) std::filesystem::remove(tmp, ec);
}

}   // namespace lamina::core
