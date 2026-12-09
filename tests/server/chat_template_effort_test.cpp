// tests/server/chat_template_effort_test.cpp - the effort-position fix in the model's chat template: changing a
// request's reasoning_effort must not rewrite the cached history.  Renders the repo's own fixed Flash-Next template
// through the vendored jinja (the parser the server uses), at several efforts, and asserts: the head - everything up
// to the trailing effort turn - is byte-identical; the effort sentence lives only in the trailing turn; history
// thinking blocks survive; and the capability probe reports the template as effort-aware, which is what keeps
// Service::render_prompt from injecting its own second effort turn (the C++/template mismatch that re-rooted the
// conversation cache on every switch).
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

// the head: the render up to a trailing effort system turn when one sits directly before the generation open, else
// up to the generation open itself
std::string head_of(const std::string& text) {
    const std::string gen = "<|im_start|>assistant\n<think>";
    const size_t i = text.rfind(gen);
    if (i == std::string::npos) return text;
    const std::string prefix = "<|im_start|>system\nReasoning effort";
    const size_t e = text.rfind(prefix, i);
    if (e != std::string::npos) {
        const std::string between = text.substr(e, i - e);
        if (between.find("<|im_start|>", prefix.size()) == std::string::npos && between.size() > 11 &&
            between.compare(between.size() - 11, 11, "<|im_end|>\n") == 0)
            return text.substr(0, e);
    }
    return text.substr(0, i);
}

}   // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("chat_template_effort_test\n");
    std::ifstream f(LAMINA_CHAT_TEMPLATE);
    if (!f) {
        std::printf("FAIL   template not found: %s\n", LAMINA_CHAT_TEMPLATE);
        return 1;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string source = ss.str();
    const ChatTemplate tpl(source, ChatForm::of_template(source));   // constructing it parses with the vendored jinja

    check(ChatForm::of_template(source).qwen(), "the template is Qwen's form (Flash-Next's path)");
    check(truthy(jget(tpl.caps(), "supports_reasoning_effort")), "caps: the template reads reasoning_effort itself");
    check(truthy(jget(tpl.caps(), "supports_preserve_reasoning")), "caps: the template preserves history reasoning");

    const json msgs = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "hi"}},
        {{"role", "assistant"}, {"content", "Answer one."}, {"reasoning_content", "Thinking one."}},
        {{"role", "user"}, {"content", "use the tool"}},
        {{"role", "assistant"},
         {"content", ""},
         {"tool_calls",
          json::array(
              {{{"id", "c1"}, {"type", "function"}, {"function", {{"name", "run"}, {"arguments", "{\"x\": 1}"}}}}})}},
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

    std::string h_high, h_med, h_low, h_xhigh, h_none, h_def, t_high, t_med, t_low, t_xhigh, t_none, t_def;
    auto render = [&](const char* eff, std::string& head, std::string& tail) {
        json kw = {{"enable_thinking", true}};
        if (eff) kw["reasoning_effort"] = eff;
        const std::string out = tpl.render(msgs, tools, true, kw);
        head = head_of(out);
        tail = out.substr(head.size());
        return out;
    };
    render("high", h_high, t_high);
    render("medium", h_med, t_med);
    render("low", h_low, t_low);
    render("xhigh", h_xhigh, t_xhigh);
    render("none", h_none, t_none);
    render(nullptr, h_def, t_def);

    check(h_high == h_med && h_high == h_low && h_high == h_xhigh && h_high == h_def,
          "history head is byte-identical across effort changes (the cache stays valid)");
    check(h_high.find("Reasoning effort is set to") == std::string::npos, "no effort sentence anywhere in the head");
    check(t_high.find("Reasoning effort is set to xhigh") != std::string::npos,
          "high effort: the sentence rides the trailing turn");
    check(t_low.find("Reasoning effort is set to low") != std::string::npos,
          "low effort: the sentence rides the trailing turn");
    check(t_med.find("Reasoning effort") == std::string::npos,
          "medium effort: no sentence at all (the template's default)");
    check(t_high.find("<|im_start|>assistant\n<think>") != std::string::npos &&
              t_high.rfind("<|im_start|>system\nReasoning", t_high.find("<|im_start|>assistant\n<think>")) <
                  t_high.find("<|im_start|>assistant\n<think>"),
          "the effort turn sits after all history, before the generation open");
    check(h_high.find("<think>\nThinking one.\n</think>") != std::string::npos &&
              h_high.find("<think>\nReasoning two.\n</think>") != std::string::npos,
          "history thinking blocks are preserved");
    check(h_none != h_high, "the no-thinking mode still switches the tools section (mode behavior preserved)");
    check(t_none.find("<think>\n\n</think>") != std::string::npos,
          "the no-thinking generation opens with the empty think block");

    if (g_fail) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
