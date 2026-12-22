// tests/core/chat_marks_test.cpp - the checkpoint marks of a read (prompt_marks.hpp's read_marks) in the chat grammars
// of the split paths, CPU only, over prompts built in each layout:
//
//   1. Gemma 4's ("<|turn>role\n" .. "<turn|>\n", a BOS first): a client that sends its last message again after a
//      new turn: the mark at that message's start; a sibling parting within 16 cells of it: the same mark;
//   2. Mistral's ("[INST]" .. "[/INST]", an answer up to "</s>", "[TOOL_RESULTS]" .. "[/TOOL_RESULTS]", a BOS first,
//      no newlines): the last message's start after an answer's "</s>" and after a tool's results; a transcript that
//      grows inside the last message: a mark four cells before its end;
//   3. a picture (negative cells): a mark behind its block, none inside it;
//   4. a message token inside a message's text opens none;
//   5. Gemma 4's generation prompt (the model's turn opened, an empty thought channel after it, which the history
//      renders otherwise): the turn's start is a mark, also a few cells past the read's start; Mistral's prompts end
//      where a turn ends, and take none there.
#include "lamina/core/prompt_marks.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using lamina::core::ChatGrammar;
using lamina::core::read_marks;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr int32_t kBos = 2, kNl = 10, kWord = 1000;
// Gemma 4's tags
constexpr int32_t kTurn = 105, kTurnEnd = 106, kUser = 900, kModel = 901;
// Mistral's tags
constexpr int32_t kInst = 3, kInstEnd = 4, kEos = 5, kResults = 6, kResultsEnd = 7;

void words(std::vector<int32_t>& ids, int n, int32_t first = kWord) {
    for (int i = 0; i < n; ++i) ids.push_back(first + i % 500);
}

ChatGrammar gemma() {
    ChatGrammar g;
    g.starts = {kTurn};
    g.ends = {kTurnEnd};
    g.bos = kBos;
    g.head = 3;
    g.gen_prompt = true;
    return g;
}
constexpr int32_t kChannel = 100, kThought = 45518, kChannelEnd = 101;
/// Gemma 4's generation prompt with thinking off
void gemma_gen(std::vector<int32_t>& ids) {
    ids.insert(ids.end(), {kTurn, kModel, kNl, kChannel, kThought, kNl, kChannelEnd});
}
void gemma_msg(std::vector<int32_t>& ids, int32_t role, int n, int32_t first = kWord) {
    ids.insert(ids.end(), {kTurn, role, kNl});
    words(ids, n, first);
    ids.insert(ids.end(), {kTurnEnd, kNl});
}

ChatGrammar mistral() {
    ChatGrammar g;
    g.starts = {kInst, kResults};
    g.ends = {kInstEnd, kEos, kResultsEnd};
    g.bos = kBos;
    return g;
}

/// the marks of a read of `ids` from `reuse` after the request `prev` (its prompt), and the optional one
std::vector<int64_t> marks_of(const ChatGrammar& g, std::vector<int32_t> prev, const std::vector<int32_t>& ids,
                              int64_t reuse, int64_t& optional) {
    return read_marks(g, prev, ids, reuse, optional);
}
bool has(const std::vector<int64_t>& m, int64_t c) {
    for (int64_t x : m)
        if (x == c) return true;
    return false;
}

void test_gemma() {
    std::printf("1. Gemma 4\n");
    std::vector<int32_t> base{kBos};
    gemma_msg(base, kUser, 3000);
    gemma_msg(base, kModel, 400);
    std::vector<int32_t> a = base;
    const int64_t last = (int64_t) a.size();   // the last message's <|turn>
    gemma_msg(a, kUser, 600, 2000);
    a.insert(a.end(), {kTurn, kModel, kNl});
    int64_t optional = 0;
    std::vector<int64_t> m = marks_of(gemma(), {}, a, 0, optional);
    check(has(m, last) && optional == last, "the last message's start, optional");
    // a sibling: another last message after the same start, parting 5 cells into it
    std::vector<int32_t> b = base;
    gemma_msg(b, kUser, 600, 2000);
    b[(size_t) last + 3 + 2] = 77;
    b.insert(b.end(), {kTurn, kModel, kNl});
    m = marks_of(gemma(), a, b, 0, optional);
    check(has(m, last), "a sibling's fork 5 cells in: at the message's start");
}

void test_mistral() {
    std::printf("2. Mistral\n");
    std::vector<int32_t> a{kBos, kInst};
    words(a, 3000);
    a.push_back(kInstEnd);
    words(a, 300, 3000);   // the answer
    a.push_back(kEos);
    const int64_t results = (int64_t) a.size();
    a.push_back(kResults);
    words(a, 500, 4000);
    a.push_back(kResultsEnd);
    int64_t optional = 0;
    std::vector<int64_t> m = marks_of(mistral(), {}, a, 0, optional);
    check(has(m, results), "the tool's results after an answer's </s>: their start");
    std::vector<int32_t> b{kBos, kInst};
    words(b, 3000);
    b.push_back(kInstEnd);
    words(b, 300, 3000);
    b.push_back(kEos);
    const int64_t inst = (int64_t) b.size();
    b.push_back(kInst);
    words(b, 400, 5000);
    b.push_back(kInstEnd);
    m = marks_of(mistral(), {}, b, 0, optional);
    check(has(m, inst), "a user's message after an answer's </s>: its start");
    // a transcript growing inside its last message: the request before held 400 tokens of it
    std::vector<int32_t> c = b;
    c.insert(c.end() - 1, 50, 6000);
    m = marks_of(mistral(), b, c, 0, optional);
    check(has(m, (int64_t) c.size() - 1 - 4), "a growing last message: four cells before its end");
}

void test_pictures() {
    std::printf("3. a picture\n");
    std::vector<int32_t> a{kBos};
    gemma_msg(a, kUser, 2000);
    a.insert(a.end(), {kTurn, kUser, kNl});
    const int64_t pic = (int64_t) a.size();
    for (int i = 0; i < 280; ++i) a.push_back(-1 - i);
    a.push_back(77);   // its end token
    const int64_t behind = (int64_t) a.size();
    words(a, 20);
    a.insert(a.end(), {kTurnEnd, kNl, kTurn, kModel, kNl});
    int64_t optional = 0;
    std::vector<int64_t> m = marks_of(gemma(), {}, a, 0, optional);
    check(has(m, behind), "behind the picture's block");
    bool inside = false;
    for (int64_t c : m) inside = inside || (c > pic && c < pic + 280);
    check(!inside, "none inside it");
}

void test_quoted() {
    std::printf("4. a message token in a message's text\n");
    std::vector<int32_t> a{kBos};
    gemma_msg(a, kUser, 2000);
    a.insert(a.end(), {kTurn, kUser, kNl});
    const int64_t start = (int64_t) a.size() - 3;
    words(a, 300);
    a.push_back(kTurn);   // a quoted tag: no end before it
    words(a, 300);
    a.insert(a.end(), {kTurnEnd, kNl, kTurn, kModel, kNl});
    int64_t optional = 0;
    const std::vector<int64_t> m = marks_of(gemma(), {}, a, 0, optional);
    check(has(m, start), "the message's own start, not the quoted tag");
}

void test_turn() {
    std::printf("5. the turn's start\n");
    std::vector<int32_t> a{kBos};
    gemma_msg(a, kUser, 3000);
    const int64_t turn = (int64_t) a.size();
    gemma_gen(a);
    int64_t optional = 0;
    check(has(marks_of(gemma(), {}, a, 0, optional), turn), "Gemma 4: its generation prompt's start");
    // the next request: the answer, a short message, the generation prompt again; read from the answer's end
    std::vector<int32_t> b(a.begin(), a.begin() + turn);
    gemma_msg(b, kModel, 200, 3000);
    const int64_t reuse = (int64_t) b.size() - 2;
    gemma_msg(b, kUser, 4, 4000);
    const int64_t turn2 = (int64_t) b.size();
    gemma_gen(b);
    check(has(marks_of(gemma(), a, b, reuse, optional), turn2), "Gemma 4: the turn 8 cells past the read's start");
    std::vector<int32_t> c{kBos, kInst};
    words(c, 3000);
    c.push_back(kInstEnd);
    words(c, 200, 3000);
    const int64_t creuse = (int64_t) c.size();
    c.push_back(kEos);
    c.push_back(kInst);
    words(c, 4, 4000);
    c.push_back(kInstEnd);
    check(marks_of(mistral(), {}, c, creuse, optional).empty(), "Mistral: none in a short read");
}

}   // namespace

int main() {
    test_gemma();
    test_mistral();
    test_pictures();
    test_quoted();
    test_turn();
    std::printf(g_fail == 0 ? "chat_marks_test: all ok\n" : "chat_marks_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
