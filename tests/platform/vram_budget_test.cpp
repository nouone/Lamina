// tests/platform/vram_budget_test.cpp - what the engine gives back for Windows' VRAM budget and takes back once the
// budget recovers (lamina/platform/vram_budget.hpp's VramPolicy; readings as the main 3090's and the 5070 Ti's were
// while another program held 4 GiB of them; CPU only).
#include "lamina/platform/vram_budget.hpp"

#include <cstdint>
#include <cstdio>

using lamina::platform::kVramRestAfterS;
using lamina::platform::kVramRestLeave;
using lamina::platform::kVramSlack;
using lamina::platform::kVramTakeAfterS;
using lamina::platform::kVramTakeHoldS;
using lamina::platform::kVramTakeRoom;
using lamina::platform::VramPolicy;
using lamina::platform::VramReading;
using lamina::platform::VramStep;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
int failures = 0;

void check(const char* what, const VramStep& got, uint64_t give, uint64_t take) {
    const bool ok = got.give == give && got.take == take;
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) {
        std::printf("    got give %llu take %llu MiB, expected %llu and %llu\n", (unsigned long long) (got.give / kMiB),
                    (unsigned long long) (got.take / kMiB), (unsigned long long) (give / kMiB),
                    (unsigned long long) (take / kMiB));
        ++failures;
    }
}

VramReading mib(uint64_t budget, uint64_t usage) { return {budget * kMiB, usage * kMiB}; }

}   // namespace

int main() {
    std::printf("vram_budget_test\n");
    {
        VramPolicy p;   // the main 3090: the engine within its budget by its reserve, then another program takes 4 GiB
        check("within the budget, nothing lent: nothing", p.step(mib(23554, 22750), 0, 0.0), 0, 0);
        const uint64_t give = (22750 - 19492) * kMiB + kVramSlack;
        check("past the budget: the excess and the slack", p.step(mib(19492, 22750), 0, 1.0), give, 0);
        uint64_t lent = give, use = 22750 * kMiB - give;
        check("the slack free after the give: nothing", p.step({19492 * kMiB, use}, lent, 2.0), 0, 0);
        // the other program exits: the budget back at 23,554 MiB, the room held
        const double back = 1.0 + kVramTakeAfterS;
        check("the budget back: nothing at its first reading", p.step({23554 * kMiB, use}, lent, back), 0, 0);
        check("nor before the room has held kVramTakeHoldS",
              p.step({23554 * kMiB, use}, lent, back + kVramTakeHoldS - 0.1), 0, 0);
        const uint64_t take = 23554 * kMiB - use - kVramSlack;
        check("the room held: all of it but the slack", p.step({23554 * kMiB, use}, lent, back + kVramTakeHoldS), 0,
              take);
        lent -= take, use += take;
        const double rest = back + kVramTakeHoldS + kVramRestAfterS;
        check("the slack free: nothing more before kVramRestAfterS", p.step({23554 * kMiB, use}, lent, rest - 0.1), 0,
              0);
        check("the budget at its highest that long: the rest", p.step({23554 * kMiB, use}, lent, rest), 0, lent);
    }
    {
        VramPolicy p;   // the 5070 Ti: the budget moving while the other program holds its VRAM
        const uint64_t give = (13412 - 10226) * kMiB + kVramSlack;
        check("past the budget: the excess and the slack", p.step(mib(10226, 13412), 0, 0.0), give, 0);
        const uint64_t use = 13412 * kMiB - give;
        check("a reading 1.1 GiB higher, held: nothing (under kVramTakeRoom)", p.step({11089 * kMiB, use}, give, 20.0),
              0, 0);
        check("the same past the hold: nothing", p.step({11089 * kMiB, use}, give, 20.0 + 2 * kVramTakeHoldS), 0, 0);
        check("a spike of 3 GiB for a moment: nothing", p.step({13200 * kMiB, use}, give, 25.0), 0, 0);
        check("down again before the hold: nothing", p.step({10226 * kMiB, use}, give, 25.0 + kVramTakeHoldS - 0.5), 0,
              0);
        check("still past the hold from the spike: nothing", p.step({10226 * kMiB, use}, give, 25.0 + kVramTakeHoldS),
              0, 0);
    }
    {
        VramPolicy p;   // a take sooner than kVramTakeAfterS after a give
        check("a give", p.step(mib(10000, 10500), 0, 0.0), 500 * kMiB + kVramSlack, 0);
        const uint64_t lent = 500 * kMiB + kVramSlack, use = 10500 * kMiB - lent;
        check("room at once: nothing at its first reading", p.step({15000 * kMiB, use}, lent, 5.0), 0, 0);
        check("room held, but too soon after the give: nothing",
              p.step({15000 * kMiB, use}, lent, 5.0 + kVramTakeHoldS), 0, 0);
        check("the same past kVramTakeAfterS: what was lent", p.step({15000 * kMiB, use}, lent, kVramTakeAfterS), 0,
              lent);
    }
    {
        VramPolicy p;   // a take's size: all of the room but the slack, at most what was lent
        const uint64_t budget = 19236 + kVramTakeRoom / kMiB + 500;
        p.step(mib(budget, 19236), 3514 * kMiB, 0.0);
        check("back in part: the room less the slack", p.step(mib(budget, 19236), 3514 * kMiB, kVramTakeHoldS), 0,
              (budget - 19236) * kMiB - kVramSlack);
        VramPolicy q;
        q.step(mib(19236 + kVramTakeRoom / kMiB - 1, 19236), 3514 * kMiB, 0.0);
        check("room just short of kVramTakeRoom: nothing",
              q.step(mib(19236 + kVramTakeRoom / kMiB - 1, 19236), 3514 * kMiB, kVramTakeHoldS), 0, 0);
        VramPolicy r;
        r.step(mib(30000, 19236), 300 * kMiB, 0.0);
        check("less lent than the room allows: what was lent", r.step(mib(30000, 19236), 300 * kMiB, kVramTakeHoldS), 0,
              300 * kMiB);
    }
    {
        VramPolicy p;   // another program still holds part of the card: the slack stays free
        p.step(mib(23554, 22750), 0, 0.0);
        const uint64_t give = (22750 - 19492) * kMiB + kVramSlack;
        p.step(mib(19492, 22750), 0, 1.0);
        uint64_t lent = give, use = 22750 * kMiB - give;
        const double t = 1.0 + kVramTakeAfterS;
        p.step({21000 * kMiB, use}, lent, t);
        const uint64_t take = 21000 * kMiB - use - kVramSlack;
        check("2.5 GiB still held: the room but the slack", p.step({21000 * kMiB, use}, lent, t + kVramTakeHoldS), 0,
              take);
        lent -= take, use += take;
        check("the budget below its highest: no rest however long",
              p.step({21000 * kMiB, use}, lent, t + 10 * kVramRestAfterS), 0, 0);
    }
    {
        VramPolicy p;   // the rest leaves kVramRestLeave
        p.step(mib(20000, 19900), 0, 0.0);
        check("room under kVramRestLeave: nothing", p.step(mib(20000, 19900), 400 * kMiB, kVramRestAfterS), 0, 0);
        VramPolicy q;
        q.step(mib(20000, 19000), 0, 0.0);
        check("the rest: the room less kVramRestLeave", q.step(mib(20000, 19000), 2000 * kMiB, kVramRestAfterS), 0,
              1000 * kMiB - kVramRestLeave);
    }
    {
        VramPolicy p;
        check("usage at the budget, nothing lent: nothing", p.step(mib(19492, 19492), 0, 0.0), 0, 0);
    }
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}
