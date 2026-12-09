// tests/inkling2/effort_end_marks_test.cpp - the trailing effort turn's marks (the engine's --effort-position end):
// where the checkpoint goes so a request that only changes the thinking level reuses the cached head, and which marks
// may not fall inside that turn.  Pure logic on synthetic ids (inkling2_marks.cpp's checkpoint_marks calls these two
// helpers; the template's identity is covered by effort_position_end_test).
#include "lamina/inkling2/effort_end.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(const char* what, bool ok) {
    std::printf("  %s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

bool marks_equal(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return false;
    return true;
}

}   // namespace

int main() {
    std::printf("effort_end_marks_test\n");
    const int32_t sys = 100, end = 200;
    // a prompt with a trailing effort turn: [1..9 history] [sys] [content...] [end]
    std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, sys, 300, 301, 302, end};

    // the turn's opener is found
    expect("finds the trailing turn's opener", lamina::inkling2::effort_turn_start(ids, 0, sys) == 9);
    // a reuse that leaves the turn's opener still finds it
    expect("a reuse that leaves the opener finds it", lamina::inkling2::effort_turn_start(ids, 5, sys) == 9);
    // a reuse that passes the opener finds nothing (the head is already served)
    expect("a reuse that passes the opener finds nothing", lamina::inkling2::effort_turn_start(ids, 9, sys) == 0);
    // no system marker (the vocabulary has none): off
    expect("no system marker: off", lamina::inkling2::effort_turn_start(ids, 0, -1) == 0);

    // end mode: marks below the turn stay, marks inside it are dropped, the turn's start is added
    std::vector<int64_t> want = {2, 8, 10, 9};
    expect("marks inside the turn are dropped; the head is kept and the turn's start is added",
           marks_equal(lamina::inkling2::effort_end_marks(want, 9), {2, 8, 9}));
    // marks at or above the turn's start never survive
    expect("a mark inside the turn never survives", marks_equal(lamina::inkling2::effort_end_marks({10, 12}, 9), {9}));
    // a mark exactly at the turn's start is kept
    expect("a mark at the turn's start is kept", marks_equal(lamina::inkling2::effort_end_marks({9}, 9), {9}));
    // duplicates below the turn are kept as-is for the path's gap rule (>= 2 cells apart between commits)
    expect("duplicates are kept as-is for the path's gap rule",
           marks_equal(lamina::inkling2::effort_end_marks({8, 8}, 9), {8, 8, 9}));
    // start mode (eff == 0) passes the marks through unchanged
    expect("start mode leaves the marks alone",
           marks_equal(lamina::inkling2::effort_end_marks({2, 8, 9}, 0), {2, 8, 9}));

    if (failures) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
