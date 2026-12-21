// include/lamina/nemochonk/chat_tags.hpp - Mistral's chat language (Mistral 5 Nano's) as its vocabulary spells it, each
// tag a special token: what the server writes into a prompt and reads from a reply (its ChatForm), and what the engine
// looks up by text.
#pragma once

#include <string_view>

namespace lamina::nemochonk {

inline constexpr std::string_view kBos = "<s>", kEos = "</s>";
/// a user's turn: "[INST]", its text, "[/INST]" (every Mistral template writes them; some write no calls)
inline constexpr std::string_view kInst = "[INST]", kInstEnd = "[/INST]";
/// a thought: "[THINK]", its reasoning, "[/THINK]"; a call: "[TOOL_CALLS]NAME[ARGS]{json}"
inline constexpr std::string_view kThink = "[THINK]", kThinkEnd = "[/THINK]", kCalls = "[TOOL_CALLS]", kArgs = "[ARGS]";
/// a picture: a pad a row of the encoder's (its row breaks' among them), then its end
inline constexpr std::string_view kImagePad = "[IMG]", kImageEnd = "[IMG_END]";

}   // namespace lamina::nemochonk
