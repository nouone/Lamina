// src/platform/nvml.cpp - see include/lamina/platform/nvml.hpp.
#include "lamina/platform/nvml.hpp"

#include <mutex>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <string>
#else
#include <dlfcn.h>
#endif

namespace lamina::platform {
namespace {

#if defined(_WIN32)
// `%ProgramFiles%\NVIDIA Corporation\NVSMI\nvml.dll` as a full path (an older driver's place for it)
std::wstring nvsmi_path() {
    std::wstring dir(MAX_PATH, L'\0');
    const DWORD n = GetEnvironmentVariableW(L"ProgramFiles", dir.data(), (DWORD) dir.size());
    dir = n > 0 && n < dir.size() ? dir.substr(0, n) : std::wstring(L"C:\\Program Files");
    if (dir.back() != L'\\' && dir.back() != L'/') dir += L'\\';
    const std::wstring path = dir + L"NVIDIA Corporation\\NVSMI\\nvml.dll";
    std::wstring full(MAX_PATH, L'\0');
    const DWORD got = GetFullPathNameW(path.c_str(), (DWORD) full.size(), full.data(), nullptr);
    return got > 0 && got < full.size() ? full.substr(0, got) : path;
}

void* open_library() {
    if (HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) return h;
    return LoadLibraryExW(nvsmi_path().c_str(), nullptr,
                          LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
}

void* find(void* lib, const char* name) { return reinterpret_cast<void*>(GetProcAddress((HMODULE) lib, name)); }
#else
void* open_library() {
    for (const char* n : {"libnvidia-ml.so.1", "libnvidia-ml.so"})
        if (void* h = dlopen(n, RTLD_NOW | RTLD_LOCAL)) return h;
    return nullptr;
}

void* find(void* lib, const char* name) { return dlsym(lib, name); }
#endif

void* library() {
    static void* const lib = open_library();
    return lib;
}

}   // namespace

void* nvml_symbol(const char* name, const char* fallback) {
    void* const lib = library();
    if (lib == nullptr) return nullptr;
    void* p = find(lib, name);
    return p == nullptr && fallback != nullptr ? find(lib, fallback) : p;
}

bool nvml_ready() {
    static std::mutex mu;
    static bool ready = false;
    const std::lock_guard<std::mutex> lk(mu);
    if (!ready) {
        const auto init = (int (*)()) nvml_symbol("nvmlInit_v2", "nvmlInit");
        ready = init != nullptr && init() == 0;
    }
    return ready;
}

}   // namespace lamina::platform
