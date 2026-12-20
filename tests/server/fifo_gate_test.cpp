// tests/server/fifo_gate_test.cpp - the server's admission gates (src/server/fifo.hpp): who goes next is who asked
// first. Waiters queued behind a held gate and a stream arriving after them, served in arrival order; a waiter that
// leaves, one whose deadline passes and one that leaves as it is chosen, none of them granted and nobody's place lost;
// try_take never in front of a waiter; a countable resource claimed by the line's front; LAMINA_ADMIT_SHORT_FIRST's
// tier (short first, aging, re-admissions behind first asks until they age, at their own place); the line's depth and
// waits; a release that lands while a waiter's hooks run; 500 waiters handed off one by one; a request's places in the
// engine turn's line, its first round's and a later one's (CPU only).
//
// The gate's clock is the test's (g_clock): deadlines, aging and waits are exact, and nothing sleeps but the waits'
// re-check slices. The test declares every Ticket itself, which is what joins the line, so the join order is known.
#include "check.hpp"
#include "fifo.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

using namespace lamina;

namespace {

std::atomic<double> g_clock{1000.0};   // the gates' clock: nothing waits for time

void until(const std::function<bool()>& p) {
    while (!p()) std::this_thread::yield();
}

struct Opts {
    int64_t meta = 100;
    bool ranked = true;
    double deadline = 0;   // the gate clock's instant (0: none)
    double since = 0;      // the place's start (0: now on the gate's clock)
    uint64_t seq = 0;      // its number (0: the gate's own counter)
    std::function<bool()> tick = nullptr;
    double tick_s = 0.02;
};

struct Fixture {
    explicit Fixture(FifoGate::Tier tier = nullptr) : line(mu, cv, std::move(tier), [] { return g_clock.load(); }) {}

    struct Waiter {
        std::optional<Ticket> t;
        std::thread th;
        bool got = false;
        Abort why = Abort::kNone;
        int id = 0;
        ~Waiter() {
            if (th.joinable()) th.join();
        }
    };

    /// a waiter's place taken on this thread (the join order is the test's), its wait on a thread of its own
    Waiter& join(int id, const Opts& o = {}) {
        Waiter& w = waiters.emplace_back();
        w.id = id;
        w.t.emplace(line, o.deadline == 0.0 ? std::nullopt : std::optional<double>(o.deadline), o.meta, o.ranked, o.seq,
                    o.since);
        w.th = std::thread([this, &w, o] {
            FifoGate::Hooks h;
            h.tick_s = o.tick_s;
            h.tick = o.tick;
            auto [hold, why] = line.acquire(*w.t, h);
            w.why = why;
            w.got = static_cast<bool>(hold);
            if (w.got) {
                std::lock_guard<std::mutex> lk(mu);
                granted.push_back(w.id);
            }
            hold.release();
        });
        return w;
    }

    size_t depth() {
        std::lock_guard<std::mutex> lk(mu);
        return line.depth();
    }

    /// the grants in their order, every waiter done
    std::vector<int> order() {
        for (Waiter& w : waiters)
            if (w.th.joinable()) w.th.join();
        return granted;
    }

    std::vector<int> granted;
    std::mutex mu;
    std::condition_variable cv;
    FifoGate line;
    Ticket taken{line};   // the test's own place, which takes the gate first
    Hold held;
    std::deque<Waiter> waiters;
};

/// LAMINA_ADMIT_SHORT_FIRST's tier as the engine builds it (admit_tier): prompts of 10 or fewer first, a longer one
/// with them after 30 s; a re-admission behind every first ask until that age, then with the short ones
FifoGate::Tier short_first_tier() {
    return [](const Ticket& t) {
        const bool aged = g_clock.load() - t.since() >= 30.0;
        if (!t.ranked()) return aged ? 0 : FifoGate::kUnrankedTier;
        return t.meta() <= 10 || aged ? 0 : 1;
    };
}

}   // namespace

int main() {
    {   // six waiters, and a stream arriving while they wait: nobody passes a waiter
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        for (int k = 1; k <= 12; ++k) f.join(k);
        f.held.release();
        CHECK(f.order() == std::vector<int>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
    }

    {   // the front's client leaves while it waits: its place goes, as gone, and the next takes the gate
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        Fixture::Waiter& w1 = f.join(1, Opts{.tick = [] { return false; }});
        f.join(2);
        f.join(3);
        until([&] { return f.depth() <= 2; });
        CHECK(f.depth() == 2);
        f.held.release();
        f.order();
        CHECK(!w1.got && w1.why == Abort::kGone);
        CHECK(f.granted == std::vector<int>({2, 3}));
    }

    {   // a place past its deadline (the server's queue_timeout) is never granted, and the line goes on
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        Fixture::Waiter& w1 = f.join(1, Opts{.deadline = 1010.0});
        f.join(2);
        until([&] {
            g_clock = 1050.0;
            return f.depth() <= 1;
        });
        f.held.release();
        f.order();
        CHECK(!w1.got && w1.why == Abort::kExpired);
        CHECK(f.granted == std::vector<int>({2}));
    }

    {   // chosen, the front says it is gone: nothing was granted to it, and it wakes the true next
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        auto calls = std::make_shared<std::atomic<int>>(0);   // waiting while it waits, gone once chosen
        Fixture::Waiter& w1 = f.join(1, Opts{.tick = [calls] { return calls->fetch_add(1) == 0; }, .tick_s = 60.0});
        until([&] { return calls->load() >= 1; });
        f.join(2);
        f.held.release();
        f.order();
        CHECK(!w1.got && w1.why == Abort::kGone);
        CHECK(f.granted == std::vector<int>({2}));
    }

    {   // try_take: never a wait, never in front of a waiter
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        CHECK(!f.line.try_take());   // held
        f.join(1);
        CHECK(!f.line.try_take());   // somebody waits
        f.held.release();
        f.order();
        CHECK(static_cast<bool>(f.line.try_take()));   // free, nobody waiting
    }

    {   // a countable resource (the batch slots): the line's front claims a unit in the caller's own critical section
        std::mutex mu;
        std::condition_variable cv;
        FifoGate units{mu, cv};
        int free_units = 0;
        std::vector<int> granted;
        std::deque<std::unique_ptr<Fixture::Waiter>> ws;
        auto granted_n = [&] {
            std::lock_guard<std::mutex> lk(mu);
            return (int) granted.size();
        };
        auto join = [&](int id) {
            Fixture::Waiter& w = *ws.emplace_back(std::make_unique<Fixture::Waiter>());
            w.id = id;
            w.t.emplace(units);
            w.th = std::thread([&units, &mu, &cv, &free_units, &granted, &w] {
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    if (units.front(*w.t) && free_units > 0) {
                        --free_units;
                        break;
                    }
                    cv.wait_for(lk, std::chrono::milliseconds(20));
                }
                granted.push_back(w.id);   // (under the claim's lock: the next is woken by the leave below)
                lk.unlock();
                w.t->leave();
            });
        };
        auto add_units = [&](int n) {
            {
                std::lock_guard<std::mutex> lk(mu);
                free_units += n;
            }
            cv.notify_all();
        };
        for (int k = 1; k <= 4; ++k) join(k);
        add_units(2);
        until([&] { return granted_n() == 2; });
        {
            std::lock_guard<std::mutex> lk(mu);
            CHECK(granted == std::vector<int>({1, 2}));   // the two longest waits, and only them
        }
        add_units(1);
        until([&] { return granted_n() == 3; });
        {
            std::lock_guard<std::mutex> lk(mu);
            CHECK(granted == std::vector<int>({1, 2, 3}));   // never a later arrival
        }
        add_units(1);
        for (auto& p : ws)
            if (p->th.joinable()) p->th.join();
        CHECK(granted == std::vector<int>({1, 2, 3, 4}));
        std::lock_guard<std::mutex> lk(mu);
        CHECK(units.depth() == 0);   // every finished wait left its place
    }

    {   // the short-first tier: a short prompt ahead of a long one
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 4000});
        f.join(2, Opts{.meta = 5});
        f.held.release();
        CHECK(f.order() == std::vector<int>({2, 1}));
    }

    {   // ... and its aging: a long prompt that waited joins the short class, the oldest first
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 4000, .since = g_clock.load() - 100.0});
        f.join(2, Opts{.meta = 5});
        f.join(3, Opts{.meta = 5});
        f.held.release();
        CHECK(f.order() == std::vector<int>({1, 2, 3}));
    }

    {   // the same age lets a re-admission out from behind the first asks
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 4000, .ranked = false, .since = g_clock.load() - 100.0});
        f.join(2, Opts{.meta = 5});
        f.join(3, Opts{.meta = 5});
        f.held.release();
        CHECK(f.order() == std::vector<int>({1, 2, 3}));
    }

    {   // ... at its own place: aged, it still waits behind the places that joined before it
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 5, .since = g_clock.load() - 100.0});
        f.join(2, Opts{.meta = 4000, .ranked = false, .since = g_clock.load() - 40.0});
        f.join(3, Opts{.meta = 5});
        f.held.release();
        CHECK(f.order() == std::vector<int>({1, 2, 3}));
    }

    {   // a re-admission never ranks above a first ask before it ages, a short one either
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 5, .ranked = false});
        f.join(2, Opts{.meta = 5});
        f.held.release();
        CHECK(f.order() == std::vector<int>({2, 1}));
    }

    {   // without a tier the line is the arrival order alone, re-admissions too
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.ranked = false});
        f.join(2);
        f.join(3);
        f.held.release();
        CHECK(f.order() == std::vector<int>({1, 2, 3}));
    }

    {   // a request coming back (a new place) waits behind everyone waiting then, and ahead of the later arrivals
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        f.join(2);
        f.join(3);
        f.join(1, Opts{.ranked = false});
        f.join(4);
        f.held.release();
        CHECK(f.order() == std::vector<int>({2, 3, 1, 4}));
    }

    {   // depth(), front() and front_wait_s() as the line is, numbers and starts drawn by the caller
        Fixture f;
        g_clock = 2000.0;
        f.held = f.line.acquire(f.taken).first;
        for (int k = 0; k < 6; ++k) f.join(k + 1, Opts{.since = 2000.0 - 50.0 * (k + 1), .seq = 7000 - (uint64_t) k});
        {
            std::lock_guard<std::mutex> lk(f.mu);
            CHECK(f.line.depth() == 6);
            CHECK(f.line.front_wait_s(2000.0) == 300.0);   // the lowest number's (the last joined)
            CHECK(f.line.front(*f.waiters[5].t));
            CHECK(!f.line.front(*f.waiters[0].t));
        }
        f.held.release();
        {   // with the tier, the front can be younger than a wait behind it: oldest_wait_s() names that one
            std::mutex mu;
            std::condition_variable cv;
            FifoGate line(mu, cv, short_first_tier(), [] { return g_clock.load(); });
            g_clock = 3000.0;
            Ticket long_behind{line, std::nullopt, 4000, true, 8000, 2972.0};   // 28 s, not aged: tier 1
            Ticket short_front{line, std::nullopt, 5, true, 9000, 2975.0};      // 25 s: tier 0, the front
            std::lock_guard<std::mutex> lk(mu);
            CHECK(line.front(short_front) && !line.front(long_behind));
            CHECK(line.front_wait_s(3000.0) == 25.0);
            CHECK(line.oldest_wait_s(3000.0) == 28.0);
        }
        f.order();
        std::lock_guard<std::mutex> lk(f.mu);
        CHECK(f.line.depth() == 0);
    }

    {   // a release that lands while the waiter's tick runs wakes it when it parks, not at its slice's end (5 s)
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        std::atomic<bool> inside{false}, granted{false};
        double elapsed = 0.0;
        std::thread waiter([&] {
            FifoGate::Hooks h;
            h.tick_s = 5.0;
            bool first = true;
            h.tick = [&] {
                if (first) {
                    first = false;
                    inside = true;
                    std::this_thread::sleep_for(std::chrono::seconds(1));   // the release lands in here
                }
                return true;
            };
            Ticket place(f.line, std::nullopt, 1);
            const auto t0 = std::chrono::steady_clock::now();
            const auto [held, why] = f.line.acquire(place, h);
            elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            granted = static_cast<bool>(held) && why == Abort::kNone;
        });
        until([&] { return inside.load(); });
        f.held.release();
        waiter.join();
        CHECK(granted);
        CHECK(elapsed < 2.5);
        std::printf("fifo_gate_test: a release during the hooks: granted after %.2f s\n", elapsed);
    }

    {   // 500 waiters on a real mutex, one hand-off chain: the arrival order exactly, within a ceiling (each hand-off
        // scans the line and wakes everyone: O(n^2), the price of the order's simplicity).  The ceiling is half of what
        // the chain takes when each hand-off's wake is lost and its waiter waits out its re-check slice, several times
        // what a slow CI runner takes
        constexpr int kWaiters = 500;
        const double ceiling_ms = 0.5 * kWaiters * Opts{}.tick_s * 1000.0;
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        for (int k = 1; k <= kWaiters; ++k) f.join(k);
        const double t0 = mono();
        f.held.release();
        std::vector<int> want;
        for (int k = 1; k <= kWaiters; ++k) want.push_back(k);
        CHECK(f.order() == want);
        const double ms = (mono() - t0) * 1000.0;
        CHECK(ms < ceiling_ms);
        std::printf("fifo_gate_test: %d waiters handed off in %.0f ms (ceiling %.0f)\n", kWaiters, ms, ceiling_ms);
    }

    {   // a request's places in the engine turn's line (Cancel::turn_place): its route's stamp for the waits before and
        // of its first generation round, a new place at the back for every later one (a tool loop's next round)
        std::atomic<uint64_t> next{100};
        Cancel c;
        c.ticket = 7;
        c.queued_at = 555.0;
        CHECK(c.turn_place(next, 900.0, false) == std::make_pair(uint64_t(7), 555.0));     // a picture encoded first
        CHECK(c.turn_place(next, 901.0, true) == std::make_pair(uint64_t(7), 555.0));      // its first round
        CHECK(c.turn_place(next, 902.0, true) == std::make_pair(uint64_t(100), 902.0));    // its next round
        CHECK(c.turn_place(next, 903.0, false) == std::make_pair(uint64_t(101), 903.0));   // that round's picture
        Cancel bare;   // a request without the route's stamp draws one (a 0 would sort first)
        CHECK(bare.turn_place(next, 904.0, true) == std::make_pair(uint64_t(102), 904.0));
    }

    if (fails) return 1;
    std::printf("fifo_gate_test: ok\n");
    return 0;
}
