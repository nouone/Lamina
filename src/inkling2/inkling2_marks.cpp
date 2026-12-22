// src/inkling2/inkling2_marks.cpp - the Inkling 2 path's checkpoint marks (inkling2_marks.hpp).
#include "inkling2_marks.hpp"

#include "lamina/core/prompt_marks.hpp"
#include "lamina/inkling2/effort_end.hpp"

namespace lamina::inkling2 {

std::vector<int64_t> checkpoint_marks(const MessageTokens& mt, std::vector<int32_t>& prev_prompt,
                                      const std::vector<int32_t>& ids, int64_t reuse, bool effort_end,
                                      int64_t& optional) {
    // a role's token opens a message, <|end_message|> ends it (after the model's, a token that ends its sampling:
    // the role's token a cell later); its text after the role's token and two more
    lamina::core::ChatGrammar g;
    g.starts.assign(std::begin(mt.msg_start), std::end(mt.msg_start));
    g.ends = {mt.end_message};
    g.head = 3;
    const int64_t eff = effort_end ? effort_turn_start(ids, reuse, mt.msg_start[2]) : 0;
    if (eff <= 0) return lamina::core::read_marks(g, prev_prompt, ids, reuse, optional);
    // --effort-position end: the prompt ends with the effort turn (its own system turn), and the tokens inside it
    // differ across efforts.  The checkpoint goes at that turn's start - the head's end - and every mark at or past
    // it is dropped, so a request that only changes the thinking level resumes from the head and re-reads the turn
    // alone.
    const int64_t n = (int64_t) ids.size();
    const int64_t lim = std::min<int64_t>((int64_t) prev_prompt.size(), n - 1);
    int64_t d = 0;
    while (d < lim && prev_prompt[(size_t) d] == ids[(size_t) d]) ++d;
    int64_t fork = lamina::core::fork_mark(d, reuse, n, 0);
    const lamina::core::LastMessage lm = lamina::core::last_message(
        n, reuse, [&](int64_t i) { return g.ends_at(ids, i); },
        [&](int64_t i) {
            int64_t start = i;   // the message's first token
            while (start > 0 && !g.opens(ids, start)) --start;
            return std::pair<int64_t, int64_t>(start, start + g.head);
        });
    const lamina::core::MessageMarks mm = lamina::core::message_marks(lm, d, reuse, fork, true);
    int64_t last_msg = mm.last_msg;
    prev_prompt = ids;
    lamina::core::near_start(fork, last_msg);
    int64_t pic = 0;   // behind the prompt's last picture (its block's end): another question about it starts there
    for (int64_t i = n - 1; i > reuse; --i)
        if (ids[(size_t) i] < 0) {
            pic = i + 2;
            break;
        }
    const auto fits = [&](int64_t p) { return p >= reuse + 2 && p <= n - 2; };
    // the last message's start is the turn's: taken, not left to the read's choice as the optional mark
    return lamina::core::fit_marks(effort_end_marks({fork, mm.msg_end, pic}, eff), 0, fits, optional);
}

}   // namespace lamina::inkling2
