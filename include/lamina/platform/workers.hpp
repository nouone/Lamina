// include/lamina/platform/workers.hpp - threads whose exceptions come back to the caller.  An exception that leaves a
// std::thread's function ends the process (std::terminate), as does a std::thread destroyed while joinable (an
// exception past one not yet joined): lamina runs the engine on a thread of the server's process, which either would
// end.  Header-only (the CPU kernels' library uses it too).
#pragma once

#include <cstddef>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace lamina::platform {

/// `work()` on `threads` threads, the caller's one of them, each taking its items from what the others left (a shared
/// counter): a thread that cannot start leaves its share to the others.  Returns once every one has ended, then throws
/// the first exception one threw (the others ran on to their end; a worker that stops early checks a flag of its own).
template <class F> void run_workers(size_t threads, F&& work) {
    std::mutex mu;
    std::exception_ptr first;
    auto guarded = [&] {
        try {
            work();
        } catch (...) {
            const std::lock_guard<std::mutex> lk(mu);
            if (!first) first = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads > 1 ? threads - 1 : 0);   // (no allocation once a thread runs)
    for (size_t k = 1; k < threads; ++k) {
        try {
            pool.emplace_back(guarded);
        } catch (const std::system_error&) {
            break;
        }
    }
    guarded();
    for (std::thread& t : pool) t.join();
    if (first) std::rethrow_exception(first);
}

/// A thread beside the caller's work: its destructor joins it (an exception past it waits for it instead of ending the
/// process), and join() throws what its function threw.  One function a thread: start() once.
class JoiningThread {
public:
    JoiningThread() = default;
    JoiningThread(const JoiningThread&) = delete;
    JoiningThread& operator=(const JoiningThread&) = delete;
    ~JoiningThread() {
        if (thread_.joinable()) thread_.join();
    }
    template <class F> void start(F&& f) {
        thread_ = std::thread([this, f = std::forward<F>(f)]() mutable {
            try {
                f();
            } catch (...) {
                error_ = std::current_exception();
            }
        });
    }
    /// Waits for it to end; throws what its function threw.
    void join() {
        if (thread_.joinable()) thread_.join();
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    }

private:
    std::exception_ptr error_;   // (written by the thread, read after its join)
    std::thread thread_;
};

}   // namespace lamina::platform
