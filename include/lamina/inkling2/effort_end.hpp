// include/lamina/inkling2/effort_end.hpp - the trailing-effort-turn checkpoint rule of Inkling 2's native format
// (the engine's --effort-position end, lamina-server's "effort_position": "end"; CacheOptions::effort_end).
//
// With the effort position at "end", the template puts the request's reasoning effort in a trailing system turn
// (<|message_system|><|content_text|>Thinking effort level: X<|end_message|>) right before the answer instead of
// inside the first system turn.  The head - everything before that turn - is then identical across efforts, so the
// cached stream must end where the head ends: a checkpoint at the turn's start gives cross-effort reuse (a resume
// re-reads only the turn, never the conversation), and no checkpoint may fall inside the turn, whose tokens differ
// across efforts.  This header holds the two pieces of that rule as small pure functions, used by the path's
// checkpoint_marks (inkling2_marks.cpp) and by its tests.
//
// A prompt in "end" mode always ends with the trailing effort turn, so the turn's opener is the last message-start
// token of the system role in the prompt.  The head is everything before it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace lamina::inkling2 {

/// The position of the trailing effort turn's opener (the last `system_token` in the prompt past `reuse`): 0 when
/// the read is not in end mode, the vocabulary has no such token, or the prompt holds none past the reuse.
inline int64_t effort_turn_start(const std::vector<int32_t>& ids, int64_t reuse, int32_t system_token) {
    if (system_token < 0) return 0;
    const int64_t n = (int64_t) ids.size();
    for (int64_t i = n - 1; i > reuse; --i)
        if (ids[(size_t) i] == system_token) return i;
    return 0;
}

/// End-mode marks: a mark at or inside the trailing effort turn is dropped in favor of that turn's start (the
/// head's end).  `marks` may contain any positions (including 0, the "no mark" sentinel); the returned marks are
/// sorted and hold the turn's start plus every mark that is strictly below it.  `eff` 0 (start mode) passes them
/// through unchanged.
inline std::vector<int64_t> effort_end_marks(const std::vector<int64_t>& marks, int64_t eff) {
    if (eff <= 0) return marks;
    std::vector<int64_t> out;
    for (const int64_t p : marks)
        if (p > 0 && p < eff) out.push_back(p);
    out.push_back(eff);
    std::sort(out.begin(), out.end());
    return out;
}

}   // namespace lamina::inkling2
