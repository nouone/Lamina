// src/platform/spawn.cpp - this program run again as a child process, its output read (spawn.hpp).
#include "lamina/platform/spawn.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <filesystem>
extern char** environ;
#endif

namespace lamina::platform {

namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::string seconds_text(double s) {
    char b[32];
    std::snprintf(b, sizeof b, "%.0f", s);
    return b;
}

}   // namespace

#if defined(_WIN32)

namespace {

std::wstring widen(const std::string& s) {
    std::wstring w((size_t) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), (int) w.size());
    if (!w.empty()) w.pop_back();   // the terminator
    return w;
}

std::string narrow(const std::wstring& w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t) std::max(0, n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

// an argument as the C runtime's command line parser reads it back (backslashes before a quote doubled)
void append_quoted(std::wstring& line, const std::wstring& arg) {
    if (!line.empty()) line += L' ';
    if (!arg.empty() && arg.find_first_of(L" \t\"") == std::wstring::npos) {
        line += arg;
        return;
    }
    line += L'"';
    size_t slashes = 0;
    for (const wchar_t c : arg) {
        if (c == L'\\') {
            ++slashes;
            continue;
        }
        if (c == L'"') slashes = slashes * 2 + 1;
        line.append(slashes, L'\\');
        slashes = 0;
        line += c;
    }
    line.append(slashes * 2, L'\\');
    line += L'"';
}

}   // namespace

std::string self_program() {
    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD) buf.size());
    if (n == 0 || n >= buf.size()) return {};
    buf.resize(n);
    return narrow(buf);
}

unsigned long self_process_id() { return (unsigned long) GetCurrentProcessId(); }

int run_capture(const std::string& program, const std::vector<std::string>& args, double timeout_s, std::string& out,
                std::string& why) {
    out.clear();
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr, err = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        why = "CreatePipe failed (" + std::to_string(GetLastError()) + ")";
        return -1;
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    const HANDLE own_err = GetStdHandle(STD_ERROR_HANDLE);   // the child's stderr: an inheritable copy of this one's
    if (own_err != nullptr && own_err != INVALID_HANDLE_VALUE)
        DuplicateHandle(GetCurrentProcess(), own_err, GetCurrentProcess(), &err, 0, TRUE, DUPLICATE_SAME_ACCESS);
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nullptr;
    si.hStdOutput = wr;
    si.hStdError = err;
    const std::wstring wprogram = widen(program);
    std::wstring line;
    append_quoted(line, wprogram);
    for (const std::string& a : args) append_quoted(line, widen(a));
    PROCESS_INFORMATION pi{};
    const BOOL started = CreateProcessW(wprogram.c_str(), line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                                        nullptr, nullptr, &si, &pi);
    const DWORD start_error = started ? 0 : GetLastError();
    CloseHandle(wr);
    if (err != nullptr) CloseHandle(err);
    if (!started) {
        CloseHandle(rd);
        why = "cannot start " + program + " (" + std::to_string(start_error) + ")";
        return -1;
    }
    const auto t0 = Clock::now();
    bool ended = false, killed = false;
    char buf[4096];
    auto drain = [&] {   // what the pipe holds now, without blocking
        DWORD avail = 0, got = 0;
        while (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail > 0 &&
               ReadFile(rd, buf, (DWORD) std::min<size_t>(avail, sizeof buf), &got, nullptr) && got > 0)
            out.append(buf, got);
    };
    while (!ended) {
        drain();
        ended = WaitForSingleObject(pi.hProcess, 10) == WAIT_OBJECT_0;
        if (!ended && since(t0) > timeout_s) {
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, INFINITE);
            killed = ended = true;
        }
    }
    drain();
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(rd);
    if (killed) {
        why = "no answer within " + seconds_text(timeout_s) + " s: ended";
        return -1;
    }
    return (int) code;
}

#else

std::string self_program() {
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::string() : p.string();
}

unsigned long self_process_id() { return (unsigned long) ::getpid(); }

int run_capture(const std::string& program, const std::vector<std::string>& args, double timeout_s, std::string& out,
                std::string& why) {
    out.clear();
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) {
        why = std::string("pipe: ") + std::strerror(errno);
        return -1;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 1);   // (the copy at 1 is not close-on-exec)
    std::vector<std::string> own{program};
    own.insert(own.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& a : own) argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int rc = ::posix_spawn(&pid, program.c_str(), &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    ::close(fds[1]);
    if (rc != 0) {
        ::close(fds[0]);
        why = "cannot start " + program + ": " + std::strerror(rc);
        return -1;
    }
    const auto t0 = Clock::now();
    bool killed = false;
    char buf[4096];
    for (;;) {   // its output until it closes it (it ends), or the time is up
        const double left = timeout_s - since(t0);
        if (left <= 0) {
            ::kill(pid, SIGKILL);
            killed = true;
            break;
        }
        pollfd p{fds[0], POLLIN, 0};
        const int pr = ::poll(&p, 1, (int) std::min(left * 1000.0, 100.0) + 1);
        if (pr < 0 && errno != EINTR) break;
        if (pr <= 0) continue;
        const ssize_t n = ::read(fds[0], buf, sizeof buf);
        if (n > 0) {
            out.append(buf, (size_t) n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;   // its end of the pipe closed
    }
    ::close(fds[0]);
    int status = 0;
    for (;;) {   // it ends after closing its output (or after the kill); the time limit still holds
        const pid_t w = ::waitpid(pid, &status, killed ? 0 : WNOHANG);
        if (w == pid) break;
        if (w < 0 && errno != EINTR) {
            why = std::string("waitpid: ") + std::strerror(errno);
            return -1;
        }
        if (!killed && since(t0) > timeout_s) {
            ::kill(pid, SIGKILL);
            killed = true;
            continue;
        }
        if (!killed) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (killed) {
        why = "no answer within " + seconds_text(timeout_s) + " s: killed";
        return -1;
    }
    if (WIFSIGNALED(status)) {
        why = "ended by signal " + std::to_string(WTERMSIG(status));
        return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

#endif

}   // namespace lamina::platform
