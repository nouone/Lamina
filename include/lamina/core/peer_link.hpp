// include/lamina/core/peer_link.hpp - peer access between the engine's GPUs: one setting per pair of cards for the
// whole process, from --p2p's rules or (auto) a check of the pair's copies made in a child process and kept per boot.
#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace lamina::core {

/// Which cards' contexts have peer access to the other card's memory (first: the card of the lower PCI bus id).  The
/// driver makes a copy between the two (cudaMemcpyPeerAsync, either way) with the card that has it - the sender where
/// both do - and stages it through host memory where neither does; a kernel reaches the other card's memory only from
/// a card that has it.  Which card makes the copies matters: behind a chipset, a card can take another card's stores
/// at a third of a copy through host memory, and its loads at a fifth, while its own run at its link's rate (an RTX
/// 3090 on a chipset's lanes beside an RTX 3090 and an RTX 5070 Ti on the CPU's).
enum class PeerAccess { none, first, second, both };

/// A --p2p rule's mode: auto (the check of the pair's copies decides), off, both cards' contexts given the other's
/// memory, or a card of the pair alone (`PeerRule::card`), which then makes every copy between them.
enum class PeerMode { automatic, off, both, card };

/// One of --p2p's rules: the cards `a` and `b` (as find_gpu reads a card, or "*": any) and the mode, a card's as
/// written.
struct PeerRule {
    std::string a, b;
    PeerMode mode = PeerMode::automatic;
    std::string card;
};

/// --p2p's text: "auto" (no rule), "off" (every pair off), or rules "A+B=MODE" comma-separated, the first that names a
/// pair deciding it (a pair none names: auto).  false with `err` for text it cannot read.
bool parse_peer_rules(const std::string& text, std::vector<PeerRule>& rules, std::string& err);

/// A check of two cards' copies: for each setting (PeerAccess's order; 0 the driver's staging) whether the cards offer
/// it, whether its copies came back right both ways, and their times in seconds, t[setting][direction: first >
/// second, second > first][size: small, large].
struct PeerCheck {
    bool done = false;   ///< the check ran (else `why`)
    std::string why;
    /// a failure that says nothing of the pair - no room on a card for the check, a card not found: not kept for the
    /// boot, the next start's check runs again
    bool retry = false;
    bool offered[4] = {true, false, false, false};
    bool right[4] = {};
    double t[4][2][2] = {};
};

/// The sizes a check times: a few rows (a verify window's, a token's crossing) and a prompt chunk's
constexpr size_t kPeerSmall = 64u << 10, kPeerLarge = 32u << 20;

/// The setting auto keeps from a check's times `t` for the settings `usable` (offered, their copies right) and the
/// directions `made` (first > second, second > first): the fastest by the sum of its times as fractions of the
/// staging's, among those no slower than the staging at either size in any direction made (2% of slack for noise); 0
/// where none is.  `best_tried` (if given) gets the fastest usable setting regardless (0: none).
inline int peer_pick(const double t[4][2][2], const bool usable[4], const bool made[2], int* best_tried = nullptr) {
    int pick = 0, tried = 0;
    double best = 1e300, tried_best = 1e300;
    for (int s = 1; s < 4; ++s) {
        if (!usable[s]) continue;
        double score = 0;
        bool no_slower = true;
        for (int k = 0; k < 2; ++k)
            for (int z = 0; z < 2 && made[k]; ++z) {
                const double f = t[s][k][z] / (t[0][k][z] > 1e-12 ? t[0][k][z] : 1e-12);
                score += f;
                no_slower = no_slower && f <= 1.02;
            }
        if (score < tried_best) {
            tried_best = score;
            tried = s;
        }
        if (no_slower && score < best) {
            best = score;
            pick = s;
        }
    }
    if (best_tried != nullptr) *best_tried = tried;
    return pick;
}

/// A pair's setting as setup decides it, from its rule's `mode` (in a card's mode `card`: 1 the pair's first card, 2
/// its second), whether CUDA offers the cards peer access either way, and their check (null where none ran) for the
/// directions `made`.  Without the offer or a check, or where the rule asks for a setting the cards cannot use, the
/// copies go through host memory (pick 0).
struct PeerDecision {
    enum class Why { off, no_access, unchecked, automatic, rule, refused };
    Why why = Why::off;
    int pick = 0;         ///< the setting applied (PeerAccess's order; 0: the driver's staging)
    int shown = 0;        ///< the setting a line times: the pick, else auto's fastest usable, or the one refused
    bool wrong = false;   ///< a setting the cards offer copied wrong (an IOMMU translating their copies)
};
PeerDecision decide_peer(PeerMode mode, int card, bool offered, const PeerCheck* check, const bool made[2]);

/// A check's line as the probe prints it and the cache keeps it: "I J SETTING OFFERED RIGHT T00 T01 T10 T11" (the
/// cards' places, the setting's fields; times in seconds, t[direction][size]); parse_check_line adds a line's setting
/// to `c` (false for a line it cannot read)
std::string check_line(int i, int j, const PeerCheck& c, int setting);
bool parse_check_line(const std::string& line, int& i, int& j, PeerCheck& c);

/// A failed check's word, in the check process's lines and the boot's cache of checks
inline constexpr const char* kPeerFail = "fail";
/// The check process's last line
inline constexpr const char* kProbeDone = "done";
/// The check process's lines for the check `c` of the pair at places (i, j) on its command line: a setting's each
/// ("peer " and check_line's), or its failure ("fail I J WHY", kept for the boot; "retry I J WHY", the next start's
/// check runs again)
std::vector<std::string> probe_lines(int i, int j, const PeerCheck& c);
/// A check process's line read into the check `pair(i, j)` gives for the cards at places (i, j) on its command line
/// (null: none such): false for a line of no pair
bool read_probe_line(const std::string& line, const std::function<PeerCheck*(int, int)>& pair);

/// The process's peer access.  CUDA's is a context's, so every path's copies between two cards go the same way: each
/// engine start gives its line's --p2p to configure (auto where the line has none); a path checks its cards early
/// (check) and names the crossings it makes (setup), each pair's setting decided once - a rule's, else auto's from the
/// pair's check - and applied; the paths then ask which card makes a pair's copies (maker) and whose kernels reach the
/// other's memory (reaches).
class PeerLinks {
public:
    static PeerLinks& get();
    /// --p2p's rules (parse_peer_rules) for the engine starting now, the pairs an earlier one set up forgotten (the
    /// checks kept: the boot's); false with `err`
    bool configure(const std::string& text, std::string& err);
    /// The checks of every two of `devices` (CUDA ordinals) that offer peer access, best before the engine fills their
    /// memory: this boot's cache (LAMINA_PEER_CACHE: its file, or 0: none), else a child process for those it lacks
    /// (PROGRAM --peer-probe), else, in a program that answers no --peer-probe, this process.  Pairs whose rule is
    /// off are left out; a pair whose last check found no room (PeerCheck::retry) is checked again.  setup checks
    /// what it lacks.
    void check(const std::vector<int>& devices) { check(devices, true); }
    /// The crossings a path makes (from, to): each pair's setting decided and applied, a line on stderr each; `what`
    /// names them in a notice where the cards have no peer access or their check failed.
    void setup(const std::vector<std::pair<int, int>>& crossings, const std::string& what);
    /// the card whose context makes a copy from `from` to `to`; -1 where the driver stages it
    int maker(int from, int to) const;
    /// whether kernels on `x` may read and write `y`'s memory (x's context was given it)
    bool reaches(int x, int y) const;
    /// lamina check: every two of the cards at `bus_ids` checked in a child process (the cache rewritten), a line
    /// each, its cards named by `names`: what auto would keep and the times against the staging's
    std::vector<std::string> describe(const std::vector<std::string>& bus_ids, const std::vector<std::string>& names);

private:
    PeerLinks() = default;
    struct State;
    State& state() const;
    /// check's: with `again` the pairs whose check is to run again too (an engine's start; setup's own check takes
    /// this start's results as they are)
    void check(const std::vector<int>& devices, bool again);
};

/// The check's process: `PROGRAM --peer-probe A B [A B ...]`, each two bus ids a pair, which lamina and lamina-engine
/// answer before anything else: those pairs checked, check_line's lines (a pair's I and J its places on the line),
/// then "done"; 0 (1: unreadable arguments).
int peer_probe_main(int argc, char** argv);
/// That this program answers --peer-probe (its main calls peer_probe_main first): the checks run in a child process.
void peer_probe_answered(bool yes);

}   // namespace lamina::core
