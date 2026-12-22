// src/socket/library.cpp - see library.hpp.
#include "library.hpp"

#include <filesystem>
#include <map>
#include <mutex>
#include <system_error>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace lamina::socket {
namespace {

std::filesystem::path program_folder() {
#ifdef _WIN32
    std::wstring at(32768, L'\0');
    at.resize(GetModuleFileNameW(nullptr, at.data(), DWORD(at.size())));
    return std::filesystem::path(at).parent_path();
#else
    std::error_code ec;
    return std::filesystem::read_symlink("/proc/self/exe", ec).parent_path();
#endif
}

std::filesystem::path of_utf8(const std::string& s) {
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

void* open_file(const std::filesystem::path& file, std::string& why) {
#ifdef _WIN32
    // the DLLs beside it are its own: found in its folder, not in the program's
    HMODULE h = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (h == nullptr) {
        const DWORD e = GetLastError();
        why = e == ERROR_MOD_NOT_FOUND ? "a DLL it needs is missing (CUDA's cublas64_13.dll, or one of its own folder's)"
                                       : "Windows error " + std::to_string(e);
    }
    return reinterpret_cast<void*>(h);
#else
    void* h = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) why = dlerror();
    return h;
#endif
}

lamina_engine_entry_fn entry_of(void* h) {
#ifdef _WIN32
    return reinterpret_cast<lamina_engine_entry_fn>(
        reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h), LAMINA_ENGINE_ENTRY)));
#else
    return reinterpret_cast<lamina_engine_entry_fn>(dlsym(h, LAMINA_ENGINE_ENTRY));
#endif
}

}   // namespace

std::string library_file(const std::string& name) {
#ifdef _WIN32
    const std::string file = "lamina-" + name + ".dll";
#else
    const std::string file = "liblamina-" + name + ".so";
#endif
    const std::u8string at = (program_folder() / "engines" / name / file).u8string();
    return std::string(at.begin(), at.end());
}

const lamina_engine_api* load_library(const std::string& file, std::string& why) {
    static std::mutex mu;
    static std::map<std::string, const lamina_engine_api*> loaded;
    const std::lock_guard<std::mutex> lk(mu);
    if (const auto it = loaded.find(file); it != loaded.end()) return it->second;
    std::error_code ec;
    const std::filesystem::path path = std::filesystem::absolute(of_utf8(file), ec);
    if (ec || !std::filesystem::is_regular_file(path, ec)) {
        why = "the engine's file is missing: " + file;
        return nullptr;
    }
    void* const h = open_file(path, why);
    if (h == nullptr) {
        why = "the engine " + file + " cannot be loaded: " + why;
        return nullptr;
    }
    const lamina_engine_entry_fn entry = entry_of(h);
    const lamina_engine_api* const api = entry != nullptr ? entry(LAMINA_ENGINE_ABI) : nullptr;
    if (api == nullptr || api->abi != LAMINA_ENGINE_ABI || api->size < sizeof(lamina_engine_api)) {
        why = "the engine " + file + " was built for another version of Lamina";
        return nullptr;
    }
    return loaded[file] = api;
}

}   // namespace lamina::socket
