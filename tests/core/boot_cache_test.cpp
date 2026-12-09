// tests/core/boot_cache_test.cpp - boot_cache.hpp: a boot's lines read back without their key, this boot's lines kept
// or replaced as the caller says, other boots' dropped at a write, a write that fails leaving the file as it was
// (POSIX: a file size limit), the file an environment variable names (or none: 0). CPU only: a file in the temporary
// folder.
#include "lamina/core/boot_cache.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "lamina/platform/env.hpp"

#if !defined(_WIN32)
#include <sys/resource.h>

#include <csignal>
#endif

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

std::string joined(const std::vector<std::string>& v) {
    std::string out;
    for (const std::string& s : v) out += (out.empty() ? "" : "|") + s;
    return out;
}

}   // namespace

int main() {
    using namespace lamina::core;
    namespace fs = std::filesystem;
    const fs::path file = fs::temp_directory_path() / "lamina_boot_cache_test" / "links.txt";
    std::error_code ec;
    fs::remove_all(file.parent_path(), ec);

    const std::string own = boot_key();
#if defined(_WIN32)
    const bool has_boot = true;
#else
    std::string boot_id;
    std::getline(std::ifstream("/proc/sys/kernel/random/boot_id"), boot_id);
    const bool has_boot = !boot_id.empty();
#endif
    check(has_boot ? own.find('/') != std::string::npos : own.empty(),
          "the boot's key names a boot and a driver, none without a boot id: " + own);
    const std::string key = own.empty() ? std::string("test/1") : own;   // (the lines' cases below)

    lamina::platform::set_env("LAMINA_BOOT_CACHE_TEST", file.string());
    check(boot_cache_file("x.txt", "LAMINA_BOOT_CACHE_TEST") == file, "the variable names the file");
    lamina::platform::set_env("LAMINA_BOOT_CACHE_TEST", "0");
    check(boot_cache_file("x.txt", "LAMINA_BOOT_CACHE_TEST").empty(), "0: none");
    lamina::platform::set_env("LAMINA_BOOT_CACHE_TEST", "");
    check(boot_cache_file("x.txt", "LAMINA_BOOT_CACHE_TEST").filename() == "x.txt" ||
              boot_cache_file("x.txt", "LAMINA_BOOT_CACHE_TEST").empty(),
          "unset: the file in the user's cache folder");

    check(boot_cache_read(file, key).empty(), "no file: no lines");
    boot_cache_write(fs::path(), key, [](const std::string&) { return true; }, {"a 1"});   // none: nothing written
    auto all = [](const std::string&) { return true; };
    boot_cache_write(file, "old/1", all, {"a 1", "b 2"});
    check(boot_cache_read(file, key).empty() && joined(boot_cache_read(file, "old/1")) == "a 1|b 2",
          "the lines of one boot read back without their key");
    boot_cache_write(file, key, all, {"a 3", "b 4"});
    check(boot_cache_read(file, "old/1").empty(), "another boot's lines dropped at a write");
    check(joined(boot_cache_read(file, key)) == "a 3|b 4", "this boot's lines");
    // a line the caller replaces left out, the others kept before the new ones
    boot_cache_write(file, key, [](const std::string& l) { return l.rfind("a ", 0) != 0; }, {"a 5"});
    check(joined(boot_cache_read(file, key)) == "b 4|a 5", "this boot's lines kept or replaced");
    boot_cache_write(file, "", all, {"e 8"});
    check(boot_cache_read(file, "").empty() && joined(boot_cache_read(file, key)) == "b 4|a 5",
          "no key (a boot without an id): nothing read or written");
    // a line of another form: white space around the key and its words, a key alone
    {
        std::ofstream f(file, std::ios::app);
        f << "  " << key << "   c 6  \n" << key << "\n";
    }
    check(joined(boot_cache_read(file, key)) == "b 4|a 5|c 6|", "a key's line read as its words after it");
#if !defined(_WIN32)
    {   // a write the disk does not take (a file size limit fails it as a full disk does): the file as it was
        rlimit was{};
        getrlimit(RLIMIT_FSIZE, &was);
        std::signal(SIGXFSZ, SIG_IGN);   // (a write past the limit fails instead)
        rlimit lim = was;
        lim.rlim_cur = (rlim_t) fs::file_size(file) + 64;
        setrlimit(RLIMIT_FSIZE, &lim);
        boot_cache_write(file, key, all, std::vector<std::string>(64, "d 7"));
        setrlimit(RLIMIT_FSIZE, &was);
        check(joined(boot_cache_read(file, key)) == "b 4|a 5|c 6|", "a write the disk does not take: the file kept");
    }
#endif
    check(fs::directory_iterator(file.parent_path()) != fs::directory_iterator() &&
              std::distance(fs::directory_iterator(file.parent_path()), fs::directory_iterator()) == 1,
          "no file of a process's own left behind");

    fs::remove_all(file.parent_path(), ec);
    std::printf("boot_cache_test: %s\n", g_fail ? "FAILED" : "passed");
    return g_fail ? 1 : 0;
}
