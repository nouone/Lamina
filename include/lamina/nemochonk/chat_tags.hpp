// include/lamina/nemochonk/chat_tags.hpp - Mistral's chat language (Mistral 5 Nano's) as its vocabulary spells it, each
// tag a special token: what the server writes into a prompt and reads from a reply (its ChatForm), and what the engine
// looks up by text.
#pragma once

#include <string_view>

namespace lamina::nemochonk {

inline constexpr std::string_view kBos = "<s>", kEos = "</s>";
/// a user's turn: "[INST]", its text, "[/INST]" (every Mistral template writes them; some write no calls)
inline constexpr std::string_view kInst = "[INST]", kInstEnd = "[/INST]";
/// the other messages' tags: a system prompt, a tool's results, and before the first user message its tools and the
/// request's settings (its reasoning effort); an answer ends with kEos
inline constexpr std::string_view kSystem = "[SYSTEM_PROMPT]", kSystemEnd = "[/SYSTEM_PROMPT]";
inline constexpr std::string_view kResults = "[TOOL_RESULTS]", kResultsEnd = "[/TOOL_RESULTS]";
inline constexpr std::string_view kTools = "[AVAILABLE_TOOLS]", kToolsEnd = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kSettings = "[MODEL_SETTINGS]", kSettingsEnd = "[/MODEL_SETTINGS]";
/// a thought: "[THINK]", its reasoning, "[/THINK]"; a call: "[TOOL_CALLS]NAME[ARGS]{json}"
inline constexpr std::string_view kThink = "[THINK]", kThinkEnd = "[/THINK]", kCalls = "[TOOL_CALLS]", kArgs = "[ARGS]";
/// a picture: a pad a row of the encoder's (its row breaks' among them), then its end
inline constexpr std::string_view kImagePad = "[IMG]", kImageEnd = "[IMG_END]";

}   // namespace lamina::nemochonk
