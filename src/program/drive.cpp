// src/program/drive.cpp - Drive's hooks (drive.hpp): the pool for a verify window and the routing trace, the GPU
// tiers' copies paced around the windows, and a tier's sleep under its threshold.
#include "drive.hpp"

#include "lamina/core/tier_gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace lamina::program {
namespace {

using Clock = Drive::Clock;

// The first tier's piece ends this long before the next ring: the router (20-30 us), the doorbell, the copy's start
// (~20 us after the call under WDDM, 4-9 under Linux) and room for the window's own transfers, which the refills
// would hold up.  An agent's session replayed under Windows: 200 us against 80 generated 4.0% (UD-Q4_K_XL) and 2.2%
// (IQ3_S) sooner a token, at 3.8% and 5.0% fewer joules; 160 us 3.2% (UD); under Linux fixed text 2.8% / 2.1% at
// 200 us; 20-60 us were slower, pieces between windows too.
constexpr double kLinkReserveUs = 200;

/// The first tier's copy rate in bytes per ms (a first guess until measured).
double tier1_rate(const Drive* t) {
    const double r = t->tier1->copy_rate();
    return r > 0 ? r : 5e6;
}

/// --second-gpu-sleep-us, before a window: the round before it into each such tier's averages, then its state.
/// Without a tier at work the pool would need the round's own time plus kAbsorb of the tier's experts at the pool's
/// marginal cost: the first tier's prefetch takes the others at once (0.34 of IQ3_S's reached the CPU on thinking
/// text; 0.5-0.76 on code, past the prefetch's budget, where the time is far over any threshold either way).
/// The card's way down and back up takes ~2 s (1.3 s to its idle watts, 0.6 s to its locked clocks), and an agent's
/// text crosses a threshold many times a second: an average over 64 rounds of a recorded session stayed under 55
/// us for 0.5 s at a time, one over 256-512 rounds for 7-8 s.  So one long average decides both ways: a tier
/// sleeps when it is under the threshold after kDwell rounds awake, and wakes when it passes kWake of it, or at
/// once when the quick average passes kGuard of it (code and edits: three to ten times a thinking text's load).
/// Asleep or with its clocks' lock still on its way, the tier is left out of the windows (ExpertDispatch::GpuTier).
/// LAMINA_TIER_POWER_LOG=<file>: a line a round with the policy's inputs: the window's tokens, the round's ms, the
/// pool's ms, its experts, the second tier's (the third GPU's), the policy's state and the dispatch's, both averages,
/// the marginal cost, the first tier's experts, the position.
void tier_power(Drive* t) {
    if (!t->power_on) return;
    constexpr double kAbsorb = 0.35, kWake = 1.15, kGuard = 2.0, kForget = 0.98;
    constexpr double kLong = 384, kFast = 16;   // rounds: ~6 s and ~0.25 s of IQ3_S's
    constexpr int64_t kDwell = 128;             // rounds awake before a sleep, ~2 s
    // a window of generated text ran since the last call (a prompt's tokens come in windows as wide as the verifier
    // takes, whatever the text's drafts would be: they move neither the averages nor a tier's state)
    const bool round = t->calls > t->calls0 && !t->win_prompt;
    const double pool_ms = t->cpu_ms - t->cpu_ms0, cpu_exp = (double) (t->d.multi_misses - t->misses0);
    t->cpu_ms0 = t->cpu_ms;
    t->misses0 = t->d.multi_misses;
    t->calls0 = t->calls;
    if (round) {
        t->reg_n = kForget * t->reg_n + 1.0;
        t->reg_x = kForget * t->reg_x + cpu_exp;
        t->reg_y = kForget * t->reg_y + pool_ms;
        t->reg_xx = kForget * t->reg_xx + cpu_exp * cpu_exp;
        t->reg_xy = kForget * t->reg_xy + cpu_exp * pool_ms;
    }
    const double den = t->reg_n * t->reg_xx - t->reg_x * t->reg_x;
    const double cost =
        std::clamp(t->reg_n > 30.0 && den > 1e-6 ? (t->reg_n * t->reg_xy - t->reg_x * t->reg_y) / den : 0.0,
                   t->expert_ms, 6.0 * t->expert_ms);
    if (!t->power_log_tried) {
        t->power_log_tried = true;
        const char* f = std::getenv("LAMINA_TIER_POWER_LOG");
        t->power_log = f != nullptr ? std::fopen(f, "w") : nullptr;
    }
    if (t->power_log != nullptr) {
        const Clock::time_point now = Clock::now();
        if (round)
            std::fprintf(t->power_log, "%d %.3f %.3f %.0f %lld %d %d %.1f %.1f %.4f %lld %lld\n", t->win_t,
                         t->power_last == Clock::time_point{}
                             ? 0.0
                             : std::chrono::duration<double, std::milli>(now - t->power_last).count(),
                         pool_ms, cpu_exp, (long long) (t->d.tiers[1].groups - t->power[1].groups0),
                         t->power[1].asleep ? 1 : 0, t->d.tiers[1].asleep ? 1 : 0, t->power[1].avg, t->power[1].fast,
                         cost, (long long) (t->d.tiers[0].groups - t->power[0].groups0), (long long) t->pos);
        t->power[0].groups0 = t->d.tiers[0].groups;
        t->power_last = now;
    }
    for (int i = 1; i < t->d.n_tiers; ++i) {
        Drive::TierPower& p = t->power[i];
        if (p.sleep_us <= 0) continue;
        const double groups = (double) (t->d.tiers[i].groups - p.groups0);
        p.groups0 = t->d.tiers[i].groups;
        if (round) {
            ++p.rounds;
            ++p.in_state;
            p.rounds_asleep += p.asleep ? 1 : 0;
            const double us = 1e3 * (pool_ms + kAbsorb * groups * cost) / (double) t->n_layers;
            (p.asleep ? p.us_asleep : p.us_awake) += us;
            // (a mean until an average has its length of rounds: one seeded by a first round would keep it that long)
            p.avg += (us - p.avg) / std::min((double) p.rounds, kLong);
            p.fast += (us - p.fast) / std::min((double) p.rounds, kFast);
            if (!p.asleep && p.in_state >= kDwell && p.avg < p.sleep_us && p.fast < kWake * p.sleep_us) {
                p.asleep = true;
                p.in_state = 0;
                ++p.sleeps;
            } else if (p.asleep && p.in_state >= 4 && (p.avg > kWake * p.sleep_us || p.fast > kGuard * p.sleep_us)) {
                p.asleep = false;
                p.in_state = 0;
            }
        }
        if (p.adapt != nullptr) p.adapt->set_asleep(p.asleep);
        if (t->clocks != nullptr) t->clocks->sleep(p.device, p.asleep);
        t->d.tiers[i].asleep = p.asleep || (t->clocks != nullptr && !t->clocks->at_speed(p.device));
    }
}

}   // namespace

void drive_predict(void* user, int64_t layer, const int32_t* ids, const float* w, int64_t n_tok, int64_t k) {
    Drive* t = (Drive*) user;
    lamina::core::expert_prefetch_multi(t->d, layer, ids, w, n_tok, k);
}

void drive_window(Drive* t, int T, bool prompt) {
    tier_power(t);   // (the round before this window)
    t->win_prompt = prompt;
    t->win_t = T;
    t->rows_at = Clock::time_point{};
    if (t->placement != nullptr && t->d.pool != nullptr) {
        const std::string moved = t->placement->tick(*t->d.pool);
        if (!moved.empty()) std::fprintf(stderr, "lamina: %s\n", moved.c_str());
    }
    for (lamina::core::AdaptiveTier* p : t->paced) p->apply_pending(false);
    if (t->tier1 == nullptr) return;
    t->tier1->apply_pending(false);
    if (t->burst) {   // all of them, at once
        if (!t->tier1->pump_all(t->tier_err)) {
            t->d.failed = true;
            t->d.fail = t->tier_err.c_str();
        }
        return;
    }
    double us = 0;
    for (int64_t l = 1; l < t->n_layers; ++l)
        us += std::max(0.0, t->ring_us[(size_t) (T * t->n_layers + l)] - kLinkReserveUs);
    t->tier1->stage((uint64_t) (1.25 * tier1_rate(t) * us / 1e3));
}

void drive_rows_in(void* user, int64_t layer) {
    Drive* t = (Drive*) user;
    if (t->tier1 == nullptr || t->burst || t->d.failed || layer + 1 >= t->n_layers) return;
    const double us = t->ring_us[(size_t) (t->win_t * t->n_layers + layer + 1)] - kLinkReserveUs -
                      std::chrono::duration<double, std::micro>(Clock::now() - t->rows_at).count();
    if (us > 0 && !t->tier1->pump_bytes((uint64_t) (tier1_rate(t) * us / 1e3), t->tier_err)) {
        t->d.failed = true;
        t->d.fail = t->tier_err.c_str();
    }
}

bool pump_gap(Drive* t, std::string& err, bool all) {
    for (size_t i = 0; i < t->paced.size(); ++i) {
        lamina::core::AdaptiveTier* p = t->paced[i];
        Clock::time_point& end = t->copies_end[i];
        const Clock::time_point start = std::max(Clock::now(), end);
        // 1.3 of the gap: the moves may reach into the next window's first pool, as many as the gap's own length is
        // worth (at 1.0 the GDN commit's state-only replay, 0.37 ms shorter, cost UD-Q4_K_XL edit text 4.5% in moves
        // left out)
        constexpr double kGapScale = 1.3;
        const double left =
            kGapScale * t->gap_ms - std::chrono::duration<double, std::milli>(start - t->tail_at).count();
        const double rate = p->copy_rate();
        const bool paced = !all && rate > 0 && t->gap_ms > 0;
        if (paced && left <= 0) continue;
        uint64_t sent = 0;
        if (!p->pump(paced ? (uint64_t) (left * rate) : UINT64_MAX, sent, err)) return false;
        if (rate > 0)
            end = start + std::chrono::duration_cast<Clock::duration>(
                              std::chrono::duration<double, std::milli>((double) sent / rate));
    }
    return true;
}

bool drive_watch(void* user, std::string& err) {
    Drive* t = (Drive*) user;
    for (int i = 0; i < t->d.n_tiers; ++i)
        if (!t->d.tiers[i].gpu->healthy(err)) return false;
    return true;
}

void drive_tail(void* user) {
    Drive* t = (Drive*) user;
    t->tail_at = Clock::now();
    for (Clock::time_point& e : t->copies_end) e = t->tail_at;
    t->gap_open = true;
    if (t->d.failed) return;
    if (t->adapt_next) {
        t->start_adapt();
    } else if (!pump_gap(t, t->tier_err, t->flush_next)) {
        t->d.failed = true;
        t->d.fail = t->tier_err.c_str();
    }
}

void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_tok, int64_t k,
                      float* out, int64_t layer) {
    Drive* t = (Drive*) user;
    t->d.layer = layer;
    const Clock::time_point a = Clock::now();
    const size_t at = (size_t) (t->win_t * t->n_layers + std::min(layer, t->n_layers - 1));
    if (t->rows_at != Clock::time_point{}) {   // the last CPU rows to this ring
        const double us = std::chrono::duration<double, std::micro>(a - t->rows_at).count();
        t->ring_us[at] = t->ring_us[at] > 0 ? 0.8 * t->ring_us[at] + 0.2 * us : us;
    }
    if (t->gap_open) {   // the first pool after a window: the RAM's idle time between them
        t->gap_open = false;
        const double gap = std::chrono::duration<double, std::milli>(a - t->tail_at).count();
        if (gap < 20.0) t->gap_ms = t->gap_ms > 0 ? 0.8 * t->gap_ms + 0.2 * gap : gap;
    }
    lamina::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out);
    t->rows_at = Clock::now();
    t->cpu_ms += std::chrono::duration<double, std::milli>(t->rows_at - a).count();
    ++t->calls;
    // the routing trace (--dump-routing): per row of the window, drafts too, int32 layer, int32 k, k int32 ids and k
    // float weights
    if (t->routing != nullptr)
        for (int64_t i = 0; i < n_tok; ++i) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + i * k, sizeof(int32_t), (size_t) k, t->routing);
            std::fwrite(weights + i * k, sizeof(float), (size_t) k, t->routing);
            ++t->records;
        }
}

}   // namespace lamina::program
