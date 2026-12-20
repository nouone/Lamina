// include/lamina/platform/vram_budget.hpp - the VRAM Windows lets this process keep on a card, and how much the engine
// gives back for it.  Under Windows (WDDM) each process sees the card's whole VRAM; once their allocations together
// exceed it, the OS moves some of them out to system RAM, a CUDA program's included, and kernels reading those slow to
// the link's speed: Flash-Next's generation fell from ~100 tokens/s to stalls of seconds while another program held
// 2-4 GiB of its card, and stayed slow while it did.  The OS's per-process budget falls by what the others take
// within a second, a browser's textures as much as a CUDA program's memory, and comes back once they free it; a use
// past it is memory the OS is moving.  The OS updates the budget of a process that is not using the card only once it
// does again: then the memory moved out comes back first (a 4-byte write waited 1.3 s for 4 GiB), and the budget
// falls up to ~250 ms later.  The budget follows the others' allocations, so it cannot warn of them: the first one on
// a card the engine has filled moves ~100 MiB of the engine out at once, which the OS brings back 10-40 s after the
// room is there again (generation ~25% slower meanwhile).  Elsewhere (Linux, a TCC card) another process's
// allocation fails instead, and there is no report.
#pragma once

#include <algorithm>
#include <cstdint>

namespace lamina::platform {

/// The calling process's VRAM budget on one card and its use there (the card's own memory), in bytes
struct VramReading {
    uint64_t budget = 0;
    uint64_t usage = 0;
};

/// A write to the card that waited this long waited for the process's memory to come back from system RAM
inline constexpr double kVramSlowWriteMs = 50.0;
/// How long a settled reading then waits for the budget to show what moved the memory out, and how often it reads
inline constexpr int kVramSettleMs = 1000, kVramSettleStepMs = 10;

/// DXGI's report of one CUDA device (QueryVideoMemoryInfo, ~0.4 us a reading)
class VramBudget {
public:
    VramBudget() = default;
    ~VramBudget();
    VramBudget(const VramBudget&) = delete;
    VramBudget& operator=(const VramBudget&) = delete;

    /// The report of CUDA device `device` (its adapter, by its LUID), and a word of VRAM there for read_settled (the
    /// device current); false where there is none
    bool open(int device);
    bool is_open() const { return adapter_ != nullptr; }
    /// The budget and the use now; false: no report
    bool read(VramReading& r) const;
    /// After a while without work on the card (between requests): its word written (the device current), and when
    /// that write was slow (kVramSlowWriteMs), readings until the use passes the budget, kVramSettleMs at most
    bool read_settled(VramReading& r) const;

private:
    void* adapter_ = nullptr;   // IDXGIAdapter3
    void* word_ = nullptr;      // 4 bytes of VRAM on the card
    void* stream_ = nullptr;    // cudaStream_t: the word's writes wait for nothing else
};

/// What to do about a reading: give `give` bytes of VRAM back, or take `take` bytes back of those given
struct VramStep {
    uint64_t give = 0, take = 0;
};

/// The VRAM a give leaves free under the budget, and a take while another program may still hold VRAM: while that
/// program works the budget of a card that drives the display moves by up to ~1 GiB, and a reading can jump by 3 GiB
/// for a moment, which neither a give nor a take must follow (each holds up generation for its copies).
inline constexpr uint64_t kVramSlack = 1ull << 30;
/// A take: once the room under the budget has stayed this large for kVramTakeHoldS, kVramTakeAfterS or more after the
/// last give, all of it but kVramSlack (the program's exit frees what it held for good, a dip in its use may not).
inline constexpr uint64_t kVramTakeRoom = 2ull << 30;
inline constexpr double kVramTakeHoldS = 2.0;
inline constexpr double kVramTakeAfterS = 10.0;
/// The rest of what was given: once the budget has stayed within kVramTopNear of its highest reading (no other
/// program's VRAM) for kVramRestAfterS, and as long has passed since the last give or take, all of the room but
/// kVramRestLeave.
inline constexpr uint64_t kVramTopNear = 256ull << 20;
inline constexpr double kVramRestAfterS = 30.0;
inline constexpr uint64_t kVramRestLeave = 256ull << 20;

/// What the engine gives and takes back, reading by reading (times in seconds from any origin)
class VramPolicy {
public:
    /// Past the budget: give the excess and the slack.  Else, with `lent` bytes given, a take (kVramTakeRoom), or the
    /// rest (kVramRestAfterS).
    VramStep step(const VramReading& r, uint64_t lent, double now_s) {
        VramStep s;
        const uint64_t room = r.usage < r.budget ? r.budget - r.usage : 0;
        top_ = std::max(top_, r.budget);
        since(room >= kVramTakeRoom, room_from_s_, now_s);
        since(r.budget + kVramTopNear >= top_, top_from_s_, now_s);
        if (r.usage > r.budget) {
            s.give = r.usage - r.budget + kVramSlack;
            gave_s_ = changed_s_ = now_s;
        } else if (lent > 0 && held(room_from_s_, kVramTakeHoldS, now_s) && now_s - gave_s_ >= kVramTakeAfterS) {
            s.take = std::min(lent, room - kVramSlack);
            changed_s_ = now_s;
        } else if (lent > 0 && room > kVramRestLeave && held(top_from_s_, kVramRestAfterS, now_s) &&
                   now_s - changed_s_ >= kVramRestAfterS) {
            s.take = std::min(lent, room - kVramRestLeave);
            changed_s_ = now_s;
        }
        return s;
    }

private:
    static constexpr double kNever = -1e300;
    /// `from`: since when `holds` has been true (kNever: not now)
    static void since(bool holds, double& from, double now_s) {
        if (!holds) from = kNever;
        else if (from == kNever) from = now_s;
    }
    static bool held(double from, double for_s, double now_s) { return from != kNever && now_s - from >= for_s; }

    uint64_t top_ = 0;              // the highest budget read
    double gave_s_ = kNever;        // the last give
    double changed_s_ = kNever;     // the last give or take
    double room_from_s_ = kNever;   // since when the room has stayed kVramTakeRoom or more
    double top_from_s_ = kNever;    // since when the budget has stayed within kVramTopNear of top_
};

}   // namespace lamina::platform
