// tests/core/peer_pick_test.cpp - the choice of peer access (lamina::core::peer_pick) on times measured between an
// RTX 3090 and an RTX 5070 Ti on a CPU's lanes and an RTX 3090 behind a chipset (32 KiB and 40 MiB copies, each
// setting of peer access against the driver's staging through host memory); a pair's decision by its rule's mode
// (decide_peer); --p2p's rules (parse_peer_rules) and a check's lines (check_line, parse_check_line).  CPU only.
#include "lamina/core/peer_link.hpp"

#include <cstdio>
#include <string>
#include <vector>

using lamina::core::decide_peer;
using lamina::core::parse_check_line;
using lamina::core::parse_peer_rules;
using lamina::core::peer_pick;
using lamina::core::PeerCheck;
using lamina::core::PeerDecision;
using lamina::core::PeerMode;
using lamina::core::PeerRule;

namespace {

// one direction's times: a small copy's microseconds and a 40 MiB copy's GB/s
struct Dir {
    double us, gbps;
};

// t[setting][direction][size] in seconds from each setting's two directions (none, first, second, both)
struct Times {
    double t[4][2][2] = {};
    Times(const Dir (&d)[4][2]) {
        for (int s = 0; s < 4; ++s)
            for (int k = 0; k < 2; ++k) {
                t[s][k][0] = d[s][k].us * 1e-6;
                t[s][k][1] = (double) (40u << 20) / (d[s][k].gbps * 1e9);
            }
    }
};

const bool kAll[4] = {true, true, true, true};
const bool kBothWays[2] = {true, true}, kForward[2] = {true, false}, kBack[2] = {false, true};

}   // namespace

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%s: %s\n", name, ok ? "ok" : "FAIL");
        failed += !ok;
    };
    // the first card on the CPU's lanes, the second behind the chipset: another card's stores into the second run at
    // 2.08 GB/s and its loads from it at 1.37, the second's own at its link's rate
    const Times chipset({{{27.0, 3.04}, {21.0, 3.06}},
                         {{15.3, 2.08}, {29.8, 1.37}},
                         {{14.3, 6.39}, {11.1, 6.58}},
                         {{15.3, 2.08}, {11.1, 6.58}}});
    check(peer_pick(chipset.t, kAll, kBothWays) == 2, "the card behind a chipset makes the copies both ways");
    check(peer_pick(chipset.t, kAll, kForward) == 2, "into the card behind a chipset: its own loads");
    check(peer_pick(chipset.t, kAll, kBack) == 2, "out of it: its own stores (a tie with both keeps the first)");
    // two cards on the CPU's lanes (an RTX 3090, an RTX 5070 Ti): every setting faster than the staging
    const Times cpu_lanes({{{11.3, 5.51}, {12.5, 5.43}},
                           {{8.6, 6.60}, {10.1, 6.72}},
                           {{9.4, 7.12}, {7.5, 7.15}},
                           {{8.6, 6.59}, {6.4, 7.14}}});
    check(peer_pick(cpu_lanes.t, kAll, kBothWays) == 3, "two cards on the CPU's lanes: each copy by its sender");
    check(peer_pick(cpu_lanes.t, kAll, kBack) == 3, "the 5070 Ti's way to the 3090 alone");
    const bool no_both[4] = {true, true, true, false};
    check(peer_pick(cpu_lanes.t, no_both, kBack) == 2, "a setting the cards do not offer is not taken");
    // the card behind the chipset (first) and the RTX 5070 Ti (second)
    const Times chipset_5070({{{18.5, 5.40}, {17.3, 5.11}},
                              {{10.8, 6.59}, {14.2, 6.40}},
                              {{29.3, 1.37}, {15.4, 2.08}},
                              {{11.1, 6.59}, {15.4, 2.08}}});
    check(peer_pick(chipset_5070.t, kAll, kBothWays) == 1, "the card behind a chipset first: its context alone");
    // nothing offered; everything slower; noise's slack
    const bool none_offered[4] = {true, false, false, false};
    int tried = -1;
    check(peer_pick(cpu_lanes.t, none_offered, kBothWays, &tried) == 0 && tried == 0, "no peer access offered");
    const Times slower({{{10.0, 6.0}, {10.0, 6.0}},
                        {{20.0, 3.0}, {20.0, 3.0}},
                        {{12.0, 5.0}, {12.0, 5.0}},
                        {{30.0, 2.0}, {30.0, 2.0}}});
    check(peer_pick(slower.t, kAll, kBothWays, &tried) == 0 && tried == 2, "slower everywhere: the staging kept");
    const Times slack(
        {{{10.0, 6.0}, {10.0, 6.0}}, {{10.1, 8.0}, {10.1, 8.0}}, {{10.5, 9.0}, {10.0, 6.0}}, {{7.0, 5.0}, {7.0, 5.0}}});
    check(peer_pick(slack.t, kAll, kBothWays) == 1, "1% slower at one size, faster at the other: taken");
    // a pair's decision by its rule's mode, on the chipset pair's check with both copies of setting 1 wrong
    using Why = PeerDecision::Why;
    PeerCheck pc;
    pc.done = true;
    for (int s = 0; s < 4; ++s) {
        pc.offered[s] = true;
        pc.right[s] = s != 1;
        for (int k = 0; k < 2; ++k)
            for (int z = 0; z < 2; ++z) pc.t[s][k][z] = chipset.t[s][k][z];
    }
    auto decided = [&](PeerMode m, int card, bool offered, const PeerCheck* c, Why why, int pick, int shown) {
        const PeerDecision d = decide_peer(m, card, offered, c, kBothWays);
        return d.why == why && d.pick == pick && d.shown == shown;
    };
    check(decided(PeerMode::off, 0, true, &pc, Why::off, 0, 0), "off: through host memory, the check unread");
    check(decided(PeerMode::automatic, 0, false, &pc, Why::no_access, 0, 0), "no offer: through host memory");
    check(decided(PeerMode::automatic, 0, true, nullptr, Why::unchecked, 0, 0), "no check: through host memory");
    PeerCheck failed_check;
    failed_check.why = "no room";
    check(decided(PeerMode::both, 0, true, &failed_check, Why::unchecked, 0, 0), "a failed check: host memory");
    check(decided(PeerMode::automatic, 0, true, &pc, Why::automatic, 2, 2), "auto: the check's fastest");
    check(decide_peer(PeerMode::automatic, 0, true, &pc, kBothWays).wrong, "a setting's wrong copies said");
    check(decided(PeerMode::both, 0, true, &pc, Why::rule, 3, 3), "both, slower or not: the rule's");
    check(decided(PeerMode::card, 2, true, &pc, Why::rule, 2, 2), "a card's mode: the second card's");
    check(decided(PeerMode::card, 1, true, &pc, Why::refused, 0, 1), "a card's mode copying wrong: refused");
    pc.offered[1] = false;
    check(decided(PeerMode::card, 1, true, &pc, Why::refused, 0, 1) &&
              !decide_peer(PeerMode::card, 1, true, &pc, kBothWays).wrong,
          "a card's mode the cards do not offer: refused");
    // --p2p's rules
    std::vector<PeerRule> r;
    std::string err;
    check(parse_peer_rules("auto", r, err) && r.empty(), "auto: no rule");
    check(parse_peer_rules(" Off ", r, err) && r.size() == 1 && r[0].a == "*" && r[0].b == "*" &&
              r[0].mode == PeerMode::off,
          "off: every pair off");
    check(parse_peer_rules("GPU-f26e9ba6+*=GPU-f26e9ba6, *=auto", r, err) && r.size() == 2 &&
              r[0].a == "GPU-f26e9ba6" && r[0].b == "*" && r[0].mode == PeerMode::card && r[0].card == "GPU-f26e9ba6" &&
              r[1].a == "*" && r[1].b == "*" && r[1].mode == PeerMode::automatic && r[1].card.empty(),
          "rules in their order, a card as the mode, * for every pair");
    check(parse_peer_rules("RTX 5070 Ti+GPU-bcfe84b3=BOTH", r, err) && r.size() == 1 && r[0].a == "RTX 5070 Ti" &&
              r[0].b == "GPU-bcfe84b3" && r[0].mode == PeerMode::both,
          "a name with spaces; the mode's case");
    check(parse_peer_rules("*+*=Rtx 3090", r, err) && r.size() == 1 && r[0].mode == PeerMode::card &&
              r[0].card == "Rtx 3090",
          "a card's mode kept as written");
    check(!parse_peer_rules("nonsense", r, err) && !err.empty(), "a rule without its parts refused");
    check(!parse_peer_rules("GPU-a+GPU-b=", r, err), "a rule without its mode refused");
    // a check's line read back
    PeerCheck c, d;
    c.offered[2] = c.right[2] = true;
    c.t[2][0][0] = 1.25e-5;
    c.t[2][1][1] = 0.0047;
    int i = -1, j = -1;
    check(parse_check_line(lamina::core::check_line(3, 4, c, 2), i, j, d) && i == 3 && j == 4 && d.done &&
              d.offered[2] && d.right[2] && !d.offered[1] && d.t[2][0][0] == 1.25e-5 && d.t[2][1][1] == 0.0047,
          "a check's line read back");
    check(!parse_check_line("0 1 7 1 1 0 0 0 0", i, j, d), "a setting past both refused");
    // the check process's lines read back into the pairs at their places
    PeerCheck lost, again, got[3];
    lost.why = "CUDA: out of memory";
    again.why = "not found by its bus id";
    again.retry = true;
    c.done = true;
    auto pair = [&](int a, int b) { return a >= 0 && a + 1 == b && b < 6 && a % 2 == 0 ? &got[a / 2] : nullptr; };
    std::vector<std::string> lines = lamina::core::probe_lines(0, 1, c);
    for (const PeerCheck* x : {&lost, &again})
        for (const std::string& l : lamina::core::probe_lines(x == &lost ? 2 : 4, x == &lost ? 3 : 5, *x))
            lines.push_back(l);
    bool all_read = lines.size() == 6;
    for (const std::string& l : lines) all_read = all_read && lamina::core::read_probe_line(l, pair);
    check(all_read && got[0].done && got[0].offered[2] && got[0].right[2] && got[0].t[2][1][1] == 0.0047 &&
              !got[1].done && got[1].why == lost.why && !got[1].retry && !got[2].done && got[2].why == again.why &&
              got[2].retry,
          "the check process's lines read back");
    check(!lamina::core::read_probe_line(lamina::core::kProbeDone, pair) &&
              !lamina::core::read_probe_line(lamina::core::probe_lines(6, 7, c)[0], pair),
          "its last line and a pair past its line are no pair's");
    std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed ? 1 : 0;
}
