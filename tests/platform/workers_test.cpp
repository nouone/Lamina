// tests/platform/workers_test.cpp - threads whose exceptions come back to the caller (lamina/platform/workers.hpp),
// CPU only:
//
//   1. run_workers: every item done once by the threads together; an exception of a worker on another thread, and one
//      of the caller's own, thrown to the caller once every thread has ended (the others' items done), not ending the
//      process; a single thread is the caller's;
//   2. JoiningThread: join() throws what its function threw; destroyed unjoined by an exception past it (its function
//      still running), it waits for that function instead of ending the process.
#include "lamina/platform/workers.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr size_t kItems = 1000, kThreads = 8;

/// run_workers over kItems items, item `bad` throwing (none: kItems) on a thread other than the caller's when
/// `other`; the exception's text ("" when none came back) and how many items were done
std::string items(size_t bad, bool other, size_t& done) {
    const std::thread::id caller = std::this_thread::get_id();
    std::atomic<size_t> next{0}, did{0};
    std::atomic<bool> thrown{false};
    std::string what;
    try {
        lamina::platform::run_workers(kThreads, [&] {
            for (size_t i; (i = next.fetch_add(1)) < kItems;) {
                const bool mine = (std::this_thread::get_id() == caller) != other;
                if (i >= bad && mine && !thrown.exchange(true)) throw std::runtime_error("item " + std::to_string(i));
                std::this_thread::sleep_for(std::chrono::microseconds(1));   // (every thread takes items)
                ++did;
            }
        });
    } catch (const std::runtime_error& e) {
        what = e.what();
    }
    done = did;
    return what;
}

}   // namespace

int main() {
    std::printf("workers_test\n");
    size_t done = 0;
    check(items(kItems, true, done).empty() && done == kItems, "run_workers: every item done once");
    std::string what = items(kItems / 2, true, done);
    check(what.rfind("item ", 0) == 0 && done == kItems - 1,
          "a worker's exception on another thread reaches the caller, the other items done");
    what = items(kItems / 2, false, done);
    check(what.rfind("item ", 0) == 0 && done == kItems - 1,
          "the caller's own worker's exception reaches it once the others have ended");
    std::thread::id ran;
    lamina::platform::run_workers(1, [&] { ran = std::this_thread::get_id(); });
    check(ran == std::this_thread::get_id(), "one thread: the caller's");

    {
        lamina::platform::JoiningThread t;
        t.start([] { throw std::runtime_error("from the thread"); });
        try {
            t.join();
            check(false, "JoiningThread::join throws what its function threw");
        } catch (const std::runtime_error& e) {
            check(std::string(e.what()) == "from the thread", "JoiningThread::join throws what its function threw");
        }
    }
    std::atomic<bool> finished{false};
    try {
        lamina::platform::JoiningThread t;
        t.start([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            finished = true;
        });
        throw std::runtime_error("past it");
    } catch (const std::runtime_error&) {
        check(finished.load(), "an exception past a running JoiningThread waits for it");
    }
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
