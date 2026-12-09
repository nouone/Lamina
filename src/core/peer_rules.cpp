// src/core/peer_rules.cpp - --p2p's rules, a pair's decision and a check's lines (peer_link.hpp): plain C++, no CUDA
// (peer_pick_test builds it alone).
#include <cctype>
#include <cstdio>
#include <sstream>

#include "lamina/core/peer_link.hpp"
#include "lamina/platform/text.hpp"

namespace lamina::core {
namespace {

using platform::lower;
using platform::trim;

// the modes' words: --p2p's whole text, a rule's mode (a card's is any other word)
constexpr const char *kAuto = "auto", *kOff = "off", *kBoth = "both";
// the check process's words: a setting's line, a pair to check again at the next start
constexpr const char *kPeerWord = "peer", *kRetryWord = "retry";

/// The rule of cards `a` and `b` in `mode`: a word above whatever its case, else a card as written
PeerRule rule_of(const std::string& a, const std::string& b, const std::string& mode) {
    const std::string m = lower(mode);
    const PeerMode pm = m == kAuto   ? PeerMode::automatic
                        : m == kOff  ? PeerMode::off
                        : m == kBoth ? PeerMode::both
                                     : PeerMode::card;
    return {a, b, pm, pm == PeerMode::card ? mode : std::string()};
}

}   // namespace

bool parse_peer_rules(const std::string& text, std::vector<PeerRule>& rules, std::string& err) {
    rules.clear();
    const std::string t(trim(text));
    if (t.empty() || lower(t) == kAuto) return true;
    if (lower(t) == kOff) {
        rules.push_back(rule_of("*", "*", kOff));
        return true;
    }
    for (size_t at = 0; at <= t.size();) {
        const size_t comma = std::min(t.find(',', at), t.size());
        const std::string r(trim(std::string_view(t).substr(at, comma - at)));
        auto part = [&](size_t from, size_t n = std::string::npos) {   // a trimmed piece of the rule
            return std::string(trim(std::string_view(r).substr(from, n)));
        };
        at = comma + 1;
        if (r.empty()) continue;
        const size_t eq = r.rfind('=');
        const size_t plus = r.find('+');
        std::string a = "*", b = "*";
        if (eq == std::string::npos || plus == std::string::npos || plus > eq) {
            if (eq == std::string::npos || part(0, eq) != "*") {   // (else "*=MODE": every pair)
                err = "\"" + r + "\": a rule is CARD+CARD=MODE (* any card; MODE auto, off, both or one of the pair)";
                return false;
            }
        } else {
            a = part(0, plus);
            b = part(plus + 1, eq - plus - 1);
        }
        const std::string mode = part(eq + 1);
        if (a.empty() || b.empty() || mode.empty()) {
            err = "\"" + r + "\": a card or the mode is missing";
            return false;
        }
        rules.push_back(rule_of(a, b, mode));
    }
    return true;
}

PeerDecision decide_peer(PeerMode mode, int card, bool offered, const PeerCheck* check, const bool made[2]) {
    using Why = PeerDecision::Why;
    PeerDecision d;
    if (mode == PeerMode::off) return d;
    d.why = !offered ? Why::no_access : check == nullptr || !check->done ? Why::unchecked : Why::automatic;
    if (d.why != Why::automatic) return d;
    bool usable[4];
    for (int k = 0; k < 4; ++k) {
        usable[k] = check->offered[k] && check->right[k];
        d.wrong = d.wrong || (k > 0 && check->offered[k] && !check->right[k]);
    }
    if (mode == PeerMode::automatic) {
        d.pick = peer_pick(check->t, usable, made, &d.shown);
        d.shown = d.pick != 0 ? d.pick : d.shown;
        return d;
    }
    d.shown = mode == PeerMode::both ? 3 : card;
    d.why = usable[d.shown] ? Why::rule : Why::refused;
    d.pick = usable[d.shown] ? d.shown : 0;
    return d;
}

std::string check_line(int i, int j, const PeerCheck& c, int s) {
    char b[200];
    std::snprintf(b, sizeof b, "%d %d %d %d %d %.9g %.9g %.9g %.9g", i, j, s, c.offered[s] ? 1 : 0, c.right[s] ? 1 : 0,
                  c.t[s][0][0], c.t[s][0][1], c.t[s][1][0], c.t[s][1][1]);
    return b;
}

std::vector<std::string> probe_lines(int i, int j, const PeerCheck& c) {
    const std::string places = " " + std::to_string(i) + " " + std::to_string(j);
    if (!c.done) return {(c.retry ? kRetryWord : kPeerFail) + places + " " + c.why};
    std::vector<std::string> out;
    for (int s = 0; s < 4; ++s) out.push_back(std::string(kPeerWord) + " " + check_line(i, j, c, s));
    return out;
}

bool read_probe_line(const std::string& text, const std::function<PeerCheck*(int, int)>& pair) {
    const std::string line(trim(text));
    std::istringstream in(line);
    std::string word;
    int i = -1, j = -1;
    if (!(in >> word >> i >> j) || (word != kPeerWord && word != kPeerFail && word != kRetryWord)) return false;
    PeerCheck* c = pair(i, j);
    if (c == nullptr) return false;
    if (word == kPeerWord) return parse_check_line(line.substr(word.size()), i, j, *c);   // the line's setting
    std::string rest;
    std::getline(in, rest);
    c->done = false;
    c->why = trim(rest);
    c->retry = word == kRetryWord;
    return true;
}

bool parse_check_line(const std::string& line, int& i, int& j, PeerCheck& c) {
    std::istringstream in(line);
    int s = -1, offered = 0, right = 0;
    double t[4] = {};
    if (!(in >> i >> j >> s >> offered >> right >> t[0] >> t[1] >> t[2] >> t[3]) || s < 0 || s > 3) return false;
    c.done = true;
    c.offered[s] = offered != 0;
    c.right[s] = right != 0;
    c.t[s][0][0] = t[0];
    c.t[s][0][1] = t[1];
    c.t[s][1][0] = t[2];
    c.t[s][1][1] = t[3];
    return true;
}

}   // namespace lamina::core
