// tests/server/muse_form_test.cpp - Muse's chat form (Muse Glimmer's template): replies as the model writes them (its
// message tags single tokens, a call's <atem:...> tags plain text) through ChatForm::Pieces into the output parser,
// whole and a character at a time - reasoning, updates and the answer in any order, calls with every type of argument,
// text that looks like a tag inside a value, two calls, a reply that starts in the answer or in a forced call, one cut
// off - and the form's other translations: the server's Qwen-form text for a prompt, a rendered call as Qwen's, the
// answer's opening without thinking. (CPU only.)
#include "check.hpp"
#include "dialect.hpp"
#include "frontend.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using lamina::Event;
using lamina::EventKind;
using lamina::json;

namespace {

const lamina::ChatForm& form() {
    static const lamina::ChatForm f =
        lamina::ChatForm::of_template("{{- '<|start|>assistant' -}}{{- '<atem:function_calls>' -}}");
    return f;
}
const json kTools = json::parse(R"([
  {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"},
    "days": {"type": "integer"}, "hourly": {"type": "boolean"}, "opts": {"type": "object"},
    "tags": {"type": "array"}}}},
  {"name": "ping", "parameters": {"type": "object", "properties": {}}}])");

struct Got {
    std::string reasoning, content, args;
    std::vector<std::pair<std::string, json>> calls;
};
void take(Got& g, const std::vector<Event>& evs) {
    for (const Event& e : evs) {
        if (e.kind == EventKind::kReasoning) g.reasoning += e.text;
        else if (e.kind == EventKind::kContent) g.content += e.text;
        else if (e.kind == EventKind::kToolArgs) g.args += e.text;
        else if (e.kind == EventKind::kToolCall) g.calls.emplace_back(e.call->name, e.call->arguments);
    }
}

/// a reply's text after the prompt's end, its tags whole, the text between them in pieces of `step` characters
Got run(const std::string& reply, bool thinking, size_t step, const std::string& opening = "",
        const std::string& reason = "stop", const json& tools = kTools) {
    lamina::ChatForm::Pieces pieces(form(), "", thinking);
    const std::unique_ptr<lamina::OutputParser> p = lamina::make_output_parser(form(), thinking, tools, true, true);
    Got g;
    if (!opening.empty()) take(g, p->feed(form().to_parser(opening)));
    for (size_t i = 0; i < reply.size();) {
        size_t n = step;
        const size_t tag = reply.find("<|", i);
        if (tag == i) n = reply.find("|>", i) + 2 - i;
        else if (tag != std::string::npos) n = std::min(n, tag - i);
        take(g, p->feed(pieces.piece(reply.substr(i, n))));
        i += n;
    }
    take(g, p->finish(reason));
    return g;
}

const std::string kSelf = " to=self<|message|>", kNext = "<|eom|><|start|>assistant";
const std::string kWeather = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n";
const std::string kEnd = "</atem:invoke>\n</atem:function_calls>";
std::string param(const std::string& k, const std::string& v) {
    return "<atem:parameter name=\"" + k + "\">" + v + "</atem:parameter>\n";
}
const std::string kQwenCall = "<tool_call>\n<function=get_weather>\n";

}   // namespace

int main() {
    CHECK(form().muse());
    for (const size_t step : {(size_t) 1, (size_t) 3, (size_t) 7, (size_t) 4096}) {
        {   // reasoning, then the answer
            const Got g = run(kSelf + "Let me think." + kNext + " to=user<|message|>Hello\n\nworld", true, step);
            CHECK(g.reasoning == "Let me think." && g.content == "Hello\n\nworld" && g.calls.empty());
        }
        {   // no reasoning; no thinking asked for
            CHECK(run(" to=user<|message|>Hi", true, step).content == "Hi");
            const Got g = run("Hi there", false, step);
            CHECK(g.reasoning.empty() && g.content == "Hi there");
        }
        {   // an update, more reasoning, a call, every type of argument
            const Got g =
                run(kSelf + "a" + kNext + " to=commentary<|message|>Looking." + kNext + kSelf + "b" + kNext + kWeather +
                        param("city", " New \"York\" <b>\n") + param("days", "3") + param("hourly", "true") +
                        param("opts", "{\"a\": [1, \"</x>\"]}") + param("tags", "[\"x\"]") + kEnd,
                    true, step);
            CHECK(g.reasoning == "a\n\nb" && g.content == "Looking.");
            CHECK(g.calls.size() == 1 && g.calls[0].first == "get_weather");
            const json want = {{"city", " New \"York\" <b>\n"},
                               {"days", 3},
                               {"hourly", true},
                               {"opts", {{"a", {1, "</x>"}}}},
                               {"tags", {"x"}}};
            CHECK(g.calls[0].second == want);
            CHECK(json::parse(g.args) == want);   // (as streamed)
        }
        {   // two calls, one without arguments; tags of the form inside a value
            const std::string v = "x</atem:parameter> y <atem:parameter name=\"q\">";
            const Got g = run(kWeather + param("city", v) + kEnd + kNext +
                                  " to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n" + kEnd,
                              true, step);
            CHECK(g.calls.size() == 2 && g.calls[0].second == json({{"city", v}}));
            CHECK(g.calls.size() == 2 && g.calls[1].first == "ping" && g.calls[1].second == json::object());
        }
        {   // a forced call's opening, the reply its arguments
            const Got g = run(param("city", "Oslo") + kEnd, false, step, kQwenCall);
            CHECK(g.calls.size() == 1 && g.calls[0].second == json({{"city", "Oslo"}}));
        }
        {   // cut off inside a call: none is made of it
            const Got g = run(kWeather + "<atem:parameter name=\"city\">Os", true, step, "", "length");
            CHECK(g.calls.empty());
        }
        {   // no tools declared: the text as written; a call without an invoke: its text
            CHECK(run(" to=x<|message|>abc", true, step, "", "stop", nullptr).content == "abc");
            const Got g = run(" to=ping<|message|>abc", true, step);
            CHECK(g.calls.empty() && g.content == "abc");
        }
    }
    // the server's own text for a prompt
    CHECK(form().to_model("so.\n</think>\n\n", true) == "so.<|eom|>");
    CHECK(form().to_model("\n\n" + kQwenCall, false) == "<|start|>assistant" + kWeather);
    CHECK(form().to_model("so.\n</think>\n\n" + kQwenCall, true) == "so.<|eom|><|start|>assistant" + kWeather);
    // a rendered call and a rendered thought as Qwen's
    CHECK(form().qwen_text("<|start|>assistant" + kWeather + param("city", "Oslo") + kEnd + "<|eot|>") ==
          kQwenCall + "<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call><|eot|>");
    // a reply alone, from inside its first header: does it end, or name the end mark in its text (literal_markers)?
    const auto names = [](const std::string& reply, lamina::ParseState state) {
        return lamina::names_stop_marker(form().qwen_text(reply), state, form().blocks());
    };
    const std::string thought =
        " to=self<|message|>A sketch:\n```python\nx = 1<|eom|><|start|>assistant to=user<|message|>";
    CHECK(!names(thought + "```python\nx\n```\n\nIt uses `s[::-1]`.", lamina::ParseState::kContent));
    CHECK(!names(thought + "Done.", lamina::ParseState::kContent));
    CHECK(!names("```python\nx\n```\n\nDone.", lamina::ParseState::kContent));   // (without thinking)
    CHECK(names(thought + "The mark is `", lamina::ParseState::kContent));
    CHECK(names(thought + "```\nthe mark ", lamina::ParseState::kContent));
    CHECK(names(" to=self<|message|>The mark is", lamina::ParseState::kReasoning));
    CHECK(!names(" to=self<|message|>All said.", lamina::ParseState::kReasoning));
    // without thinking: the answer's opening, no reasoning strength
    const std::string sys = "<|start|>system<|message|>S\n\nReasoning strength: 8.\n\nUse the appropriate recipient";
    CHECK(form().prompt(sys + "<|eot|><|start|>assistant", {{"enable_thinking", false}}) ==
          "<|start|>system<|message|>S\n\nUse the appropriate recipient<|eot|><|start|>assistant to=user<|message|>");
    CHECK(form().prompt("x<|start|>assistant", json::object()) == "x<|start|>assistant");
    CHECK(form().kwargs({{"enable_thinking", false}})["reasoning_effort"] == "low");
    CHECK(form().thinks_after("<|message|>") == false && form().thinks_after("assistant") == true);
    std::printf(fails == 0 ? "muse_form_test: ok\n" : "muse_form_test: %d failed\n", fails);
    return fails == 0 ? 0 : 1;
}
