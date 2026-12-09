// tests/server/effort_position_end_test.cpp - the trailing-effort-turn rendering of Inkling 2's native template
// (the config's "effort_position": "end", which Service::effort_position_kwargs passes as the `effort_position`
// kwarg): with the effort position at the end, the head (everything before the trailing effort turn) is
// byte-identical across efforts - the property that lets a request that only changes the thinking level reuse the
// cached conversation.  Renders the repo's own indexed template through the vendored jinja (the parser the server
// uses) with the same kwargs the server passes, and asserts: the effort turn is the prompt's last turn (end mode,
// every level including no thinking), the head is byte-identical across efforts and carries no effort sentence, the
// tail carries the right level, historical reasoning and tool calls survive, the default (start) mode renders the
// effort turn inside the history as before, and an explicit "start" renders identically to it.
#include "frontend.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using lamina::ChatForm;
using lamina::ChatTemplate;
using lamina::jget;
using lamina::json;
using lamina::truthy;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

namespace {

const char* const kSystem = "<|message_system|>";

// the head: everything before the prompt's LAST system turn - in end mode that is the trailing effort turn
std::string head_of(const std::string& text) {
    const size_t i = text.rfind(kSystem);
    if (i == std::string::npos) return text;
    return text.substr(0, i);
}

// the tail: from the last system turn to the end (the effort turn in end mode)
std::string tail_of(const std::string& text) {
    const size_t i = text.rfind(kSystem);
    if (i == std::string::npos) return "";
    return text.substr(i);
}

}   // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("effort_position_end_test\n");
    std::ifstream f(LAMINA_INKLING2_TEMPLATE);
    if (!f) {
        std::printf("FAIL   template not found: %s\n", LAMINA_INKLING2_TEMPLATE);
        return 1;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string source = ss.str();
    const ChatTemplate tpl(source, ChatForm::of_template(source));   // constructing it parses with the vendored jinja

    check(ChatForm::of_template(source).blocks() != nullptr, "the template is a block form's (Inkling 2's native one)");
    check(truthy(jget(tpl.caps(), "supports_reasoning_effort")), "caps: the template reads reasoning_effort itself");

    const json msgs = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "hi"}},
        {{"role", "assistant"}, {"content", "Answer one."}, {"reasoning_content", "Thinking one."}},
        {{"role", "user"}, {"content", "use the tool"}},
        {{"role", "assistant"},
         {"content", ""},
         {"tool_calls",
          json::array(
              {{{"id", "c1"}, {"type", "function"}, {"function", {{"name", "run"}, {"arguments", {{"x", 1}}}}}}})}},
        {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "tool result text"}},
        {{"role", "assistant"}, {"content", "Done."}, {"reasoning_content", "Reasoning two."}},
        {{"role", "user"}, {"content", "latest question"}},
    });
    const json tools = json::array({
        {{"type", "function"},
         {"function",
          {{"name", "run"},
           {"description", "runs"},
           {"parameters", {{"type", "object"}, {"properties", {{"x", {{"type", "number"}}}}}}}}}},
    });

    auto render = [&](const char* eff) {
        json kw{{"effort_position", "end"}};
        if (eff != nullptr) kw["reasoning_effort"] = eff;
        return tpl.render(msgs, tools, true, kw);
    };

    const std::string high = render("high"), medium = render("medium"), low = render("low"), none = render("none"),
                      def = render(nullptr);

    // ---- end mode: the head is byte-identical across efforts; that is the cached-conversation property
    check(head_of(high) == head_of(medium) && head_of(high) == head_of(low) && head_of(high) == head_of(none) &&
              head_of(high) == head_of(def),
          "head is byte-identical across high/medium/low/none/default (end mode)");
    check(head_of(high).find("Thinking effort level") == std::string::npos,
          "the head carries no effort sentence (end mode)");

    // ---- end mode: the effort turn is the prompt's last turn, and carries the level
    const std::pair<std::string, std::string> levels[] = {{high, "Thinking effort level: 0.9"},
                                                          {medium, "Thinking effort level: 0.7"},
                                                          {low, "Thinking effort level: 0.2"},
                                                          {none, "Thinking effort level: 0<|end_message|>"},
                                                          {def, "Thinking effort level: 0.9"}};
    for (const auto& [text, want] : levels) {
        check(tail_of(text).find(want) != std::string::npos, "the trailing turn carries the level (end mode)");
        check(text.size() >= 15 && text.substr(text.size() - 15) == "<|end_message|>",
              "the prompt ends with the trailing turn (end mode)");
        check(tail_of(text).find(kSystem) != std::string::npos, "the trailing turn is a system turn (end mode)");
    }

    // ---- historical reasoning and tool calls survive the trailing-effort-turn rendering
    check(head_of(high).find("Thinking one.") != std::string::npos &&
              head_of(high).find("Reasoning two.") != std::string::npos,
          "history reasoning blocks survive (end mode)");
    check(head_of(high).find("tool result text") != std::string::npos,
          "history tool call and result survive (end mode)");
    check(head_of(high).find("\"name\":\"run\"") != std::string::npos,
          "the history's tool invocation survives (end mode)");

    // ---- start mode (the default): the effort turn stays inside the history, as before
    auto render_start = [&](const char* eff) {
        json kw;
        if (eff != nullptr) kw["reasoning_effort"] = eff;
        return tpl.render(msgs, tools, true, kw);
    };
    const std::string start_def = render_start(nullptr), start_low = render_start("low");
    const std::string user_msg = "<|content_text|>hi<|end_message|>";
    check(start_def.find("Thinking effort level") != std::string::npos,
          "start mode renders the effort sentence (default)");
    check(start_def.find("Thinking effort level") < start_def.find(user_msg),
          "start mode: the effort turn sits before the first user message");
    check(start_def.find("Thinking effort level", start_def.find("latest question")) == std::string::npos,
          "start mode: the effort turn is not at the end");
    check(start_def.find(user_msg) != std::string::npos && start_def.find("latest question") != std::string::npos,
          "start mode: history is present");
    // an explicit "start" renders byte-identically to the kwarg-free default (the new kwarg is invisible there)
    json start_kw{{"effort_position", "start"}, {"reasoning_effort", "low"}};
    const std::string start_keyword = tpl.render(msgs, tools, true, start_kw);
    check(start_keyword == start_low, "an explicit \"start\" kwarg renders identically to the default (start mode)");

    if (g_fail) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
