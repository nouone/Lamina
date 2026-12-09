// src/inkling2/inkling2_marks.hpp - where the Inkling 2 path's prompt read takes the prompt cache's checkpoints: the
// chat's message tokens and checkpoint_marks (inkling2_marks.cpp; tests/inkling2/checkpoint_marks_test.cpp replays
// it).  No CUDA in it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

namespace lamina::inkling2 {

/// The message tokens, where a prompt's read places the cache's checkpoints: <|message_user|>, <|message_model|>,
/// <|message_system|>, <|message_tool|> (-1: the vocabulary has none) and <|end_message|>
struct MessageTokens {
    int32_t msg_start[4] = {-1, -1, -1, -1}, end_message = -1;
    bool message_start(int32_t t) const {
        return t >= 0 && std::find(std::begin(msg_start), std::end(msg_start), t) != std::end(msg_start);
    }
};

/// Where a prompt's read takes a checkpoint besides a long prompt's periodic ones and its end (which stays in the
/// chain: a prompt ends where a turn does, so a request that edits the next message continues from there),
/// ascending, each in (reuse, n) with two cells or more to its neighbours and the ends: where this prompt leaves
/// the one before (agents send one long start again with another tail: the next such request continues from
/// there), a few cells before the end of a last message that grows between requests (the request before held 256
/// tokens or more of it), before the last message 256 cells or more past the reuse (`optional`: a client that
/// sends that message again after each new turn leaves the prompt there, a sibling with another first message
/// after one system prompt too), and the end of the block of the prompt's last picture.  A place where this prompt
/// leaves the one before up to kNearStart cells into its last message (a sibling's: the role, the words the two
/// share) is taken at that message's start, which serves both.
/// `mt`: the model's message tokens; `prev_prompt`: the request before's prompt, this one's after the call.
/// `effort_end` (--effort-position end, the server's "effort_position": "end"): the prompt ends with a trailing
/// effort turn, so the checkpoint moves to that turn's start and no mark falls inside it (effort_end.hpp): a request
/// that only changes the thinking level re-reads the turn and keeps the conversation's cached head.
std::vector<int64_t> checkpoint_marks(const MessageTokens& mt, std::vector<int32_t>& prev_prompt,
                                      const std::vector<int32_t>& ids, int64_t reuse, bool effort_end,
                                      int64_t& optional);

}   // namespace lamina::inkling2
