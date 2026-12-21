// tests/server/mistral_form_test.cpp - Mistral's chat form (Mistral 5 Nano's template): replies as the model writes
// them (its tags single tokens, a call's arguments JSON) through ChatForm::Pieces into the output parser, whole and a
// character at a time - a thought opened or not at the reply's start, a reply that starts inside a thought, a thought
// after the answer, calls with strings (escapes, \u escapes, a surrogate pair, tags inside), numbers, booleans, nested
// values and none, two calls, a call that ends the thought, a forced call's arguments - and the form's other
// translations: the server's Qwen-form text for a prompt, a rendered call as Qwen's, the template's kwargs, where a
// prompt's end says thinking stops, the stop texts, the template's special tokens, a picture's pads and end; a template
// that writes no calls (AtomicChat's) Mistral's form too, by its turns' tags. (CPU only.)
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

/// the form, made on first use (dialect.cpp's tags are globals of their own, which a global here may precede)
const lamina::ChatForm& form() {
    static const lamina::ChatForm f =
        lamina::ChatForm::of_template("{{- '[INST]' + text + '[/INST]' + '[TOOL_CALLS]' + name + '[ARGS]' -}}");
    return f;
}
const json kTools = json::parse(R"([
  {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"},
    "days": {"type": "integer"}, "hourly": {"type": "boolean"}, "opts": {"type": "object"},
    "tags": {"type": "array"}}}},
  {"name": "ping", "parameters": {"type": "object", "properties": {}}}])");

struct Got {
    std::string reasoning, content;
    std::vector<std::pair<std::string, json>> calls;
};

void take(Got& g, const std::vector<Event>& evs) {
    for (const Event& e : evs) {
        if (e.kind == EventKind::kReasoning) g.reasoning += e.text;
        else if (e.kind == EventKind::kContent) g.content += e.text;
        else if (e.kind == EventKind::kToolCall) g.calls.emplace_back(e.call->name, e.call->arguments);
    }
}

/// a reply's tokens after a prompt ending `prompt_end`, each token's text split into pieces of `step` characters
/// unless it is a tag; `opening`: the parser's text before them (a forced call's Qwen-form opening)
Got run(const std::vector<std::string>& tokens, const std::string& prompt_end, bool thinking, size_t step,
        const std::string& opening = "") {
    lamina::ChatForm::Pieces pieces(form(), prompt_end, thinking);
    const std::unique_ptr<lamina::OutputParser> p = lamina::make_output_parser(false, thinking, kTools, true, false);
    Got g;
    take(g, p->feed(opening));
    for (const std::string& t : tokens) {
        const bool tag = t.size() > 2 && t.front() == '[' && t.back() == ']';
        for (size_t i = 0; i < t.size(); i += tag ? t.size() : step)
            take(g, p->feed(pieces.piece(t.substr(i, tag ? t.size() : step))));
    }
    take(g, p->finish("stop"));
    return g;
}

const std::string kAsked = "[INST]Hi[/INST]";   // the model may open a thought
const std::string kWeather = "get_weather";

}   // namespace

int main() {
    for (const size_t step : {(size_t) 1, (size_t) 3, (size_t) 4096}) {
        {   // a thought, then the answer
            const Got g = run({"[THINK]", "Let me ", "think.", "[/THINK]", "Hello", " world"}, kAsked, true, step);
            CHECK(g.reasoning == "Let me think.");
            CHECK(g.content == "Hello world");
        }
        {   // no thought: the reasoning is empty
            const Got g = run({"Hi", " there"}, kAsked, true, step);
            CHECK(g.reasoning.empty() && g.content == "Hi there");
        }
        {   // the reply starts inside the thought
            const Got g = run({"Need ", "x.", "[/THINK]", "Done"}, kAsked + "[THINK]", true, step);
            CHECK(g.reasoning == "Need x." && g.content == "Done");
        }
        {   // a thought after the answer began: dropped
            const Got g =
                run({"[THINK]", "a", "[/THINK]", "Answer", "[THINK]", "late", "[/THINK]", "."}, kAsked, true, step);
            CHECK(g.reasoning == "a" && g.content == "Answer.");
        }
        {   // calls: a string with escapes, a number, a boolean, a nested dict and an array; then a second, empty one
            const Got g = run({"[THINK]", "x", "[/THINK]", "[TOOL_CALLS]", kWeather, "[ARGS]",
                               R"({"city": "Pa\"ris\né😀", "days": 3, "hourly": true, )",
                               R"("opts": {"note": "a [x] \"}", "k": [1, {"z": null}]}, "tags": ["x", 1.5]})",
                               "[TOOL_CALLS]", "ping", "[ARGS]", "{}"},
                              kAsked, true, step);
            const json want = json::parse(R"({"city": "Pa\"ris\né😀", "days": 3, "hourly": true,
              "opts": {"note": "a [x] \"}", "k": [1, {"z": null}]}, "tags": ["x", 1.5]})");
            CHECK(g.calls.size() == 2);
            if (g.calls.size() == 2) {
                CHECK(g.calls[0].first == kWeather);
                CHECK(g.calls[0].second == want);
                CHECK(g.calls[1].first == "ping" && g.calls[1].second == json::object());
            }
            CHECK(g.reasoning == "x");
            CHECK(g.content.find_first_not_of(" \n") == std::string::npos);
        }
        {   // the form's tags inside a string: their text
            const Got g =
                run({"[TOOL_CALLS]", kWeather, "[ARGS]", R"({"city": "a )", "[TOOL_CALLS]", " b ", "[THINK]", R"("})"},
                    kAsked + "[THINK]x[/THINK]", false, step);
            const json want = {{"city", "a [TOOL_CALLS] b [THINK]"}};
            CHECK(g.calls.size() == 1 && g.calls[0].first == kWeather && g.calls[0].second == want);
        }
        {   // a call in a thought left open ends it
            const Got g = run({"[THINK]", "Calling.", "[TOOL_CALLS]", "ping", "[ARGS]", "{}"}, kAsked, true, step);
            CHECK(g.reasoning == "Calling.");
            CHECK(g.calls.size() == 1 && g.calls[0].first == "ping");
        }
        {   // a forced call: the prompt ends at its arguments, the parser read its opening
            const Got g = run({R"({"city": )", R"("Rome"})"}, kAsked + "[TOOL_CALLS]get_weather[ARGS]", false, step,
                              "<tool_call>\n<function=get_weather>\n");
            const json want = {{"city", "Rome"}};
            CHECK(g.calls.size() == 1 && g.calls[0].first == kWeather && g.calls[0].second == want);
        }
    }

    // the server's Qwen-form text for a prompt
    CHECK(form().to_model("\n</think>\n\n", false) == "[/THINK]");
    CHECK(form().to_model("Done.\n</think>\n\n", false) == "Done.[/THINK]");
    CHECK(form().to_model("\n\n<tool_call>\n<function=ping>\n", false) == "[TOOL_CALLS]ping[ARGS]");
    // a rendered call as Qwen's form (the template's probes)
    CHECK(form().qwen_text(R"([TOOL_CALLS]f[ARGS]{"a": "b", "n": 2})") ==
          "<tool_call>\n<function=f>\n<parameter=a>\nb\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n"
          "</tool_call>");
    // the template's kwargs: Qwen's levels as Mistral's, thinking off its lowest, its own levels as they are
    CHECK(form().kwargs(json::object()) == json::object());
    CHECK(form().kwargs({{"enable_thinking", false}}) == json({{"reasoning_effort", "low"}}));
    CHECK(form().kwargs({{"reasoning_effort", "medium"}}) == json({{"reasoning_effort", "high"}}));
    CHECK(form().kwargs({{"reasoning_effort", "xhigh"}}) == json({{"reasoning_effort", "max"}}));
    CHECK(form().kwargs({{"reasoning_effort", "max"}}) == json({{"reasoning_effort", "max"}}));
    CHECK(form().kwargs({{"reasoning_effort", "none"}}) == json::object());
    // a closed thought ends the prompt: no thinking; elsewhere it thinks
    CHECK(form().thinks_after("[/THINK]") == false && form().thinks_after("[/INST]") == true);
    CHECK(!form().gemma4() && !form().qwen());
    CHECK(form().stop_texts().empty());
    // the special tokens llama.cpp gives the template: a prompt starts with <s>, a reply in the history ends with </s>
    CHECK(form().template_tokens() == json({{"bos_token", "<s>"}, {"eos_token", "</s>"}}));
    // a picture: a pad a row, then its end; no start, no place for a video
    const lamina::ChatForm::MediaTags tags = form().media_tags();
    CHECK(tags.image_start.empty() && tags.image_pad == "[IMG]" && tags.image_end == "[IMG_END]" &&
          tags.video_pad.empty());
    // a template without calls (AtomicChat's): Mistral's form, its prompt opened with <s>; a Qwen template is not
    const lamina::ChatForm plain = lamina::ChatForm::of_template(
        "{{- bos_token -}}{%- for m in messages -%}{{- '[INST]' + m['content'] + '[/INST]' -}}{%- endfor -%}");
    CHECK(plain.template_tokens() == json({{"bos_token", "<s>"}, {"eos_token", "</s>"}}) && !plain.qwen());
    CHECK(lamina::ChatForm::of_template("{{- '<|im_start|>user' -}}").qwen());

    std::printf(fails == 0 ? "mistral_form_test: ok\n" : "mistral_form_test: %d failed\n", fails);
    return fails == 0 ? 0 : 1;
}
