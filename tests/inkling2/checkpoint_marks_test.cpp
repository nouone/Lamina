// tests/inkling2/checkpoint_marks_test.cpp - the Inkling 2 path's checkpoint marks (src/inkling2/inkling2_marks.cpp)
// against the rules the path had before the shared glue (lamina/core/prompt_marks.hpp; reference() below, written out
// on their own), over generated request sequences in the path's grammar: growing transcripts, siblings (some within
// 16 cells of the message's start), forks, the same prompt again, new conversations, pictures, trailing system turns,
// read starts anywhere up to what the request before shares, and message lengths around the 256-cell rules.  Half the
// sequences run in --effort-position end mode: the prompt then closes with the effort turn, its text differing from
// request to request, and both models of the rules must place the checkpoint at that turn's start and keep it out of
// the turn itself (CPU only).
//   inkling2_marks_test [sequences] [seed]
#include "../../src/inkling2/inkling2_marks.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

std::mt19937_64 rng;
int64_t rnd(int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); }

// ---- a conversation: messages of a role, their text (tokens >= 1000), maybe a picture (negative cells) inside.
// The roles are the model's own, in its token order: 0 user, 1 the model, 2 system, 3 tool.
struct Msg {
    int role;
    std::vector<int32_t> text;
    int pic_at = -1, pic_n = 0, pic_id = 0;
};
using Conv = std::vector<Msg>;

std::vector<int32_t> words(int64_t n) {
    std::vector<int32_t> t((size_t) n);
    for (auto& x : t) x = (int32_t) rnd(1000, 1063);   // a small vocabulary: shared stretches happen
    return t;
}
int64_t length() {
    switch (rnd(0, 5)) {
        case 0: return rnd(1, 20);
        case 1: return rnd(230, 290);   // around the 256 rules
        case 2: return rnd(500, 540);
        default: return rnd(20, 900);
    }
}
Msg message(int role) {
    Msg m{role, words(length())};
    if (role == 0 && rnd(0, 5) == 0) {
        m.pic_at = (int) rnd(0, (int64_t) m.text.size());
        m.pic_n = (int) rnd(4, 300);
        m.pic_id = (int) rnd(1, 1 << 20);
    }
    return m;
}
Conv fresh() {
    Conv c{message(2)};   // one system prompt
    const int64_t k = rnd(0, 4);
    for (int64_t i = 0; i < k; ++i) {
        c.push_back(message(0));
        c.push_back(message(1));
    }
    c.push_back(message(0));
    return c;
}
/// The next request's conversation
Conv next(const Conv& c0) {
    Conv c = c0;
    switch (rnd(0, 7)) {
        case 0:   // an answer and the next question
            c.push_back(message(1));
            c.push_back(message(0));
            break;
        case 1: {   // the last message grows (a transcript)
            auto more = words(rnd(1, 600));
            c.back().text.insert(c.back().text.end(), more.begin(), more.end());
            break;
        }
        case 2: {   // a sibling: the last message again with another tail, a few or many tokens in
            Msg& m = c.back();
            const int64_t keep = rnd(0, 2) == 0 ? rnd(0, 18) : rnd(0, (int64_t) m.text.size());
            m.text.resize((size_t) std::min<int64_t>(keep, (int64_t) m.text.size()));
            auto more = words(rnd(1, 400));
            m.text.insert(m.text.end(), more.begin(), more.end());
            if (m.pic_at > (int) m.text.size()) m.pic_at = -1;
            break;
        }
        case 3: {   // a fork: the conversation cut at a message and another tail
            const int64_t cut = rnd(1, (int64_t) c.size());
            c.resize((size_t) cut);
            c.push_back(message(0));
            break;
        }
        case 4: break;   // the same prompt again
        case 5: return fresh();
        case 6:   // a trailing system turn after the last message
            c.push_back(message(2));
            break;
        default:   // the first message replaced (a sibling with another first message after one system prompt)
            if (c.size() > 1) c[1] = message(0);
            break;
    }
    return c;
}

// ---- the path's grammar: a role's token opens a message, <|end_message|> ends it (after the model's, at times, the
// token that ended its sampling); the model's role token ends the prompt.  In end mode the prompt closes with the
// effort turn - its own system turn, two tokens of text that say which level the request asked for, so they differ
// across efforts while everything before the turn stays identical.
constexpr int32_t kStart[4] = {201, 202, 203, 204}, kEnd = 205, kSamplingEnd = 206;

std::vector<int32_t> render(const Conv& c, bool effort_end, int level) {
    std::vector<int32_t> ids;
    for (const Msg& m : c) {
        ids.push_back(kStart[m.role]);
        for (size_t i = 0; i <= m.text.size(); ++i) {
            if ((int) i == m.pic_at)
                for (int j = 0; j < m.pic_n; ++j) ids.push_back(-(m.pic_id + j % 7));
            if (i < m.text.size()) ids.push_back(m.text[i]);
        }
        ids.push_back(kEnd);
        if (m.role == 1 && rnd(0, 1)) ids.push_back(kSamplingEnd);
    }
    if (effort_end) {
        ids.push_back(kStart[2]);
        ids.push_back(900 + level);   // the level's text: another effort is another pair of tokens here
        ids.push_back(920 + level);
        ids.push_back(kEnd);
    }
    ids.push_back(kStart[1]);
    return ids;
}

int64_t lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int64_t most) {
    const int64_t m = std::min<int64_t>({(int64_t) a.size(), (int64_t) b.size(), most});
    int64_t d = 0;
    while (d < m && a[(size_t) d] == b[(size_t) d]) ++d;
    return d;
}

struct Marks {
    std::vector<int64_t> marks;
    int64_t optional = 0;
    bool operator==(const Marks& o) const { return marks == o.marks && optional == o.optional; }
};

bool opens_role(int32_t t) { return std::find(std::begin(kStart), std::end(kStart), t) != std::end(kStart); }

/// whether one of `marks` sits on a system turn's opener (in end mode: on the effort turn's start)
bool at_turn(const std::vector<int32_t>& ids, const std::vector<int64_t>& marks) {
    for (const int64_t p : marks)
        if (p >= 0 && p < (int64_t) ids.size() && ids[(size_t) p] == kStart[2]) return true;
    return false;
}

/// The rules as the path had them before the shared glue, for a prompt `ids` read from `reuse` that shares its first
/// `d` tokens with the request before's: where it leaves that one, 256 cells past the read's start; the last
/// message's end 4 cells back where the prompt goes 256 cells past that message's text start; the last message's start
/// 256 cells past the read's start (optional), and a fork within 16 cells after it taken there; behind the last
/// picture's block; each with two cells to its neighbours and the prompt's ends.  In end mode (`effort_end`) the
/// prompt closes with the effort turn, so the checkpoint is that turn's start and no mark sits at or past it.
Marks reference(const std::vector<int32_t>& ids, int64_t reuse, int64_t d, bool effort_end) {
    const int64_t n = (int64_t) ids.size();
    int64_t fork = 0, msg_end = 0, last_msg = 0;
    if (d > reuse + 256 && d < n - 1) fork = d;
    const auto opens = [&](int64_t i) {
        return opens_role(ids[(size_t) i]) &&
               (i == 0 || ids[(size_t) i - 1] == kEnd || (i >= 2 && ids[(size_t) i - 2] == kEnd));
    };
    for (int64_t i = n - 1; i > reuse; --i)
        if (ids[(size_t) i] == kEnd) {
            int64_t start = i;
            while (start > 0 && !opens(start)) --start;
            if (d - (start + 3) >= 256 && i - 4 > reuse + 256 && i - 4 != fork) msg_end = i - 4;
            if (start > reuse + 256) last_msg = start;
            break;
        }
    if (last_msg > 0 && fork > last_msg && fork - last_msg <= 16) {
        fork = last_msg;
        last_msg = 0;
    }
    int64_t pic = 0;
    for (int64_t i = n - 1; i > reuse; --i)
        if (ids[(size_t) i] < 0) {
            pic = i + 2;
            break;
        }
    std::vector<int64_t> want{fork, msg_end, pic};
    // end mode: the last system token past the read's start opens the effort turn; the head ends there, so the marks
    // at or past it (the turn's own text differs across efforts) give way to that start, and the last message's start
    // - the same place - is taken as a mark rather than left as the optional one
    int64_t eff = 0;
    if (effort_end)
        for (int64_t i = n - 1; i > reuse; --i)
            if (ids[(size_t) i] == kStart[2]) {
                eff = i;
                break;
            }
    if (eff > 0) {
        last_msg = 0;
        want.clear();
        for (const int64_t p : {fork, msg_end, pic})
            if (p > 0 && p < eff) want.push_back(p);
        want.push_back(eff);
    }
    std::sort(want.begin(), want.end());
    auto fits = [&](int64_t p) { return p >= reuse + 2 && p <= n - 2; };
    Marks out;
    for (const int64_t p : want)
        if (fits(p) && (out.marks.empty() || p >= out.marks.back() + 2)) out.marks.push_back(p);
    if (last_msg > 0 && fits(last_msg) &&
        std::none_of(out.marks.begin(), out.marks.end(), [&](int64_t p) { return std::abs(p - last_msg) < 2; })) {
        out.marks.insert(std::upper_bound(out.marks.begin(), out.marks.end(), last_msg), last_msg);
        out.optional = last_msg;
    }
    return out;
}

std::string list(const std::vector<int64_t>& v) {
    std::string s;
    for (const int64_t x : v) s += std::to_string(x) + " ";
    return s;
}

}   // namespace

int main(int argc, char** argv) {
    const int64_t sequences = argc > 1 ? std::atoll(argv[1]) : 3000;
    rng.seed(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 7);
    lamina::inkling2::MessageTokens mt;
    for (int k = 0; k < 4; ++k) mt.msg_start[k] = kStart[k];
    mt.end_message = kEnd;
    long long cases = 0, with_marks = 0, optional = 0, bad = 0, end_mode = 0, turn_marks = 0;
    for (int64_t s = 0; s < sequences; ++s) {
        Conv conv = fresh();
        std::vector<int32_t> prev, prev_path;   // the request before's prompt: the test's, the path's own
        const int64_t steps = rnd(1, 8);
        const bool ee = rnd(0, 1) != 0;   // the whole sequence runs in --effort-position end mode (a launch setting)
        for (int64_t step = 0; step < steps; ++step) {
            if (step > 0) conv = next(conv);
            const std::vector<int32_t> ids = render(conv, ee, (int) rnd(0, 2));   // the level changes between requests
            const int64_t n = (int64_t) ids.size();
            const int64_t d = lcp(prev, ids, n - 1);
            int64_t reuse = 0;   // where the read starts: at most what the two share
            switch (rnd(0, 3)) {
                case 0: break;
                case 1: reuse = std::min(d, n - 1); break;
                case 2: reuse = rnd(0, std::max<int64_t>(0, std::min(d, n - 1))); break;
                default: reuse = std::max<int64_t>(0, std::min(d, n - 1) - rnd(0, 300)); break;
            }
            const Marks a = reference(ids, reuse, d, ee);
            Marks b;
            b.marks = lamina::inkling2::checkpoint_marks(mt, prev_path, ids, reuse, ee, b.optional);
            ++cases;
            with_marks += !a.marks.empty();
            optional += a.optional != 0;
            end_mode += ee;
            turn_marks += ee && at_turn(ids, b.marks);
            if (!(a == b) && bad++ < 5)
                std::printf("differs: n %lld reuse %lld d %lld end %d: the rules %s(%lld), the path %s(%lld)\n",
                            (long long) n, (long long) reuse, (long long) d, (int) ee, list(a.marks).c_str(),
                            (long long) a.optional, list(b.marks).c_str(), (long long) b.optional);
            if (prev_path != ids && bad++ < 5) std::printf("the path kept another prompt as the request before's\n");
            prev = ids;
        }
    }
    std::printf("%lld requests (%lld in end mode, %lld with the mark on the effort turn), %lld with marks (%lld with "
                "the optional one), %lld differ\n",
                cases, end_mode, turn_marks, with_marks, optional, bad);
    return bad ? 1 : 0;
}
