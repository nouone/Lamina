// src/program/drive.hpp - the CPU expert pool in Flash-Next's verify windows (Drive): the pool's adapter and the time
// it spends, the routing trace, the GPU tiers' copies paced around the windows and a tier's sleep; the hooks the
// Verifier calls (drive.cpp).
#pragma once

#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/kernels/cpu/pool.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace lamina::program {

/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.
struct Drive {
    using Clock = std::chrono::steady_clock;
    lamina::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
    int64_t records = 0;   // --dump-routing's
    /// THE ROUTING TRACE (--dump-routing).  `drive_pool_multi` is called once a layer and token group from the window's
    /// ring - the workers live inside `expert_pool_dispatch_multi` - so a single FILE* here needs no locking.
    std::FILE* routing = nullptr;
    /// The first GPU's adaptive tier: its copies cross that GPU's link, and while they ran they slowed the window's
    /// own transfers there (the router's rows and doorbell to the host, the CPU's rows to the combine) by 20-60 us a
    /// layer.  So they go out in pieces while the link has nothing else to carry: once a layer's CPU rows are in, as
    /// much as lands before the next layer's router writes to the host (that layer's running average of the time from
    /// the previous layer's CPU rows to its ring, by window size, less the time since and `kLinkReserveUs`).  A
    /// window's moves are staged before it (`drive_window`).  Without a second GPU the pieces cannot carry what the
    /// tier moves (the CPU takes every miss; pieces during the pool too slowed its RAM reads): `burst`, a window's
    /// start sends all the queued moves, and an update waits for the previous one's.
    lamina::core::AdaptiveTier* tier1 = nullptr;
    /// Where the host and the pool's workers run: checked before each window, once a second (CorePlacement::tick).
    lamina::kernels::cpu::CorePlacement* placement = nullptr;
    bool burst = false;
    std::vector<double> ring_us;   // by window size and layer
    Clock::time_point rows_at{};   // this window's last CPU rows (none yet: the epoch)
    int win_t = 0;                 // this window's tokens
    bool win_prompt = false;       // ... are a prompt's (the serve loop's feed)
    int64_t n_layers = 0;
    /// The GPU tiers' adaptive tiers, paced: their copies go between windows, where the RAM is idle (the head, the
    /// commit, the drafts); through the layers they slowed the CPU pool's RAM reads, and on the 5070 Ti's one copy
    /// engine they held up the prefetch copies.  An update is ranked at a window's tail, and each tier's copies go out
    /// as far as they end before the next window's first pool (`gap_ms`, a running average of that gap, at that tier's
    /// measured copy rate), the rest at the last tail before the next update.
    std::vector<lamina::core::AdaptiveTier*> paced;
    double gap_ms = 0;
    Clock::time_point tail_at{};                 // the last window's CPU rows done
    std::vector<Clock::time_point> copies_end;   // per paced tier: the gap's queued copies end
    bool gap_open = false;                       // no pool since the tail
    bool adapt_next = false;                     // an update is ranked at this window's tail
    bool flush_next = false;                     // the next window's tail ranks one: this gap takes the rest
    std::string tier_err;
    /// --second-gpu-sleep-us: a tier after the first that sleeps while the CPU pool would not need it (tier_power,
    /// before each window).  `avg` and `fast`: the pool's us a layer without the tier over ~kLong and ~kFast rounds,
    /// measured while it sleeps and predicted while it works.
    struct TierPower {
        double sleep_us = 0;   // the threshold (0: the tier never sleeps)
        int device = -1;
        lamina::core::AdaptiveTier* adapt = nullptr;
        bool asleep = false;
        double avg = 0, fast = 0;
        int64_t in_state = 0;   // rounds since the last change of state
        int64_t rounds = 0, rounds_asleep = 0, sleeps = 0, groups0 = 0;
        double us_awake = 0, us_asleep = 0;   // that time summed over the rounds awake
                                              // (predicted) and asleep (measured)
    } power[lamina::core::kMaxGpuTiers];
    lamina::core::GpuClocks* clocks = nullptr;
    bool power_on = false;   // a tier has a threshold
    // the pool's marginal cost of an expert (ms a (layer, expert) pair): a regression over the rounds that forgets,
    // and no less than an expert's bytes at the pool's rate (`expert_ms`: few experts a layer hide in its threads)
    double reg_n = 0, reg_x = 0, reg_y = 0, reg_xx = 0, reg_xy = 0;
    double expert_ms = 0.05;
    double cpu_ms0 = 0;
    int64_t misses0 = 0, calls0 = 0;
    int64_t pos = 0;   // the window's position (LAMINA_TIER_POWER_LOG)
    /// LAMINA_TIER_POWER_LOG's file (tier_power): opened at the first round a tier's sleep is weighed, closed with the
    /// drive, so an engine started again in lamina's process writes a log of its own
    std::FILE* power_log = nullptr;
    bool power_log_tried = false;
    Clock::time_point power_last{};   // the round it last logged
    /// The adaptive tiers' update (ranking, the second tier's first copies) on a thread of its own, started at the
    /// window's tail and joined before the next window; `adapt_err` its failure.  Its exception is a failed update:
    /// past the thread's function it would end the process, lamina's server with it.
    std::function<bool(std::string& err)> adapt;
    std::thread adapt_thr;
    bool adapt_ok = true;
    std::string adapt_err;
    void start_adapt() {
        adapt_ok = true;
        adapt_thr = std::thread([this] {
            try {
                adapt_ok = adapt(adapt_err);
            } catch (const std::exception& e) {
                adapt_err = std::string("the adaptive tiers' update: ") + e.what();
                adapt_ok = false;
            } catch (...) {   // (a Fatal: said where it was thrown)
                adapt_err = "the adaptive tiers' update failed";
                adapt_ok = false;
            }
        });
    }
    bool join_adapt() {
        if (adapt_thr.joinable()) adapt_thr.join();
        return adapt_ok;
    }
    ~Drive() {
        join_adapt();
        if (power_log != nullptr) std::fclose(power_log);
    }
};

/// The second GPU's prefetch from a layer's predicted routing (Verifier::set_predict).
void drive_predict(void* user, int64_t layer, const int32_t* ids, const float* w, int64_t n_tok, int64_t k);

/// Before a window of `T` tokens: the tiers' landed moves admitted, and the first tier's next moves staged for what
/// this window's layers take (their residents leave before the window's residency snapshot).
void drive_window(Drive* t, int T, bool prompt = false);

/// A layer's CPU rows are in (Verifier::set_rows_in): the first tier's piece that lands before the next router.
void drive_rows_in(void* user, int64_t layer);

/// The GPU tiers' queued moves that end before the next window's first pool, or all of them; each tier on its own GPU,
/// link and copy engine, at its own rate.
bool pump_gap(Drive* t, std::string& err, bool all = false);

/// Whether the GPU tiers' work so far succeeded (Verifier::set_watch).
bool drive_watch(void* user, std::string& err);

/// A window's last CPU rows are in (Verifier::set_tail).
void drive_tail(void* user);

/// The pool for a verify window.
void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_tok, int64_t k,
                      float* out, int64_t layer);

}   // namespace lamina::program
