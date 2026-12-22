// src/server/dialect.cpp - Hy4-flash's, Inkling 2's, Gemma 4's and Mistral's chat forms against Qwen's, ChatForm
// (dialect.hpp).
#include "dialect.hpp"
#include "frontend.hpp"
#include "lamina/gemma4/chat_tags.hpp"
#include "lamina/nemochonk/chat_tags.hpp"

#include <algorithm>
#include <cstdio>

namespace lamina {

namespace {
// Qwen's form: a call's start (its tag, then the function's), a thinking block's end before the answer
const std::string kQwenCallOpen = std::string(kCallStart) + "\n" + std::string(kFuncStart);
const std::string kQwenThinkClose = std::string(kThinkEnd) + "\n\n";
// Qwen's effort levels, lowest first (effort_kwargs')
const char* const kQwenEfforts[] = {"low", "medium", "high", "xhigh"};
// Qwen's vision tags: a picture's start and its pad, a video group's pad, their end; a video group as its processor
// writes it
const std::string kQwenVisionStart = "<|vision_start|>", kQwenImagePad = "<|image_pad|>",
                  kQwenVideoPad = "<|video_pad|>", kQwenVisionEnd = "<|vision_end|>";
const std::string kQwenVideoGroup = kQwenVisionStart + kQwenVideoPad + kQwenVisionEnd;

/// a named call's opening "<tool_call>\n<function=NAME>\n" in the server's Qwen-form text
struct CallOpening {
    std::string name;
    size_t end;   ///< where the opening ends
};
/// the named call's opening at `at` in `s`, or nullopt where none starts there
std::optional<CallOpening> call_opening_at(std::string_view s, size_t at) {
    if (s.compare(at, kQwenCallOpen.size(), kQwenCallOpen) != 0) return std::nullopt;
    const size_t name = at + kQwenCallOpen.size(), gt = s.find(">\n", name);
    if (gt != std::string_view::npos && s.find('<', name) > gt)
        return CallOpening{std::string(s.substr(name, gt - name)), gt + 2};
    return std::nullopt;
}

/// the line breaks Qwen's form has before its tags, which another form's text does not
void drop_trailing_newlines(std::string& out) {
    while (!out.empty() && out.back() == '\n') out.pop_back();
}

/// whether a request's template kwargs turn thinking off (enable_thinking false)
bool thinking_off(const json& kwargs) {
    const json& et = jget(kwargs, "enable_thinking");
    return et.is_boolean() && !et.get<bool>();
}
}   // namespace

std::optional<Hy4Tags> Hy4Tags::from_template(std::string_view src) {
    // {%- set HYTK = ':6124c78e' %} ... '<｜hy_start{}｜>'.format(HYTK)
    const size_t at = src.find("set HYTK = ");
    if (at == std::string_view::npos || src.find("hy_start") == std::string_view::npos) return std::nullopt;
    const size_t q = src.find_first_of("'\"", at);
    if (q == std::string_view::npos) return std::nullopt;
    const size_t e = src.find(src[q], q + 1);
    if (e == std::string_view::npos || e - q > 64) return std::nullopt;
    const std::string k(src.substr(q + 1, e - q - 1));
    Hy4Tags t;
    t.think_open = "<think" + k + ">";
    t.think_close = "</think" + k + ">";
    t.calls_open = "<tool_calls" + k + ">";
    t.calls_close = "</tool_calls" + k + ">";
    t.call_open = "<tool_call" + k + ">";
    t.call_close = "</tool_call" + k + ">";
    t.key_open = "<arg_key" + k + ">";
    t.key_close = "</arg_key" + k + ">";
    t.val_open = "<arg_value" + k + ">";
    t.val_close = "</arg_value" + k + ">";
    t.image_start = "<｜hy_image▁start" + k + "｜>";
    t.image_pad = "<｜hy_image▁pad" + k + "｜>";
    t.image_end = "<｜hy_image▁end" + k + "｜>";
    t.video_start = "<｜hy_video▁start" + k + "｜>";
    t.video_pad = "<｜hy_video▁pad" + k + "｜>";
    t.video_end = "<｜hy_video▁end" + k + "｜>";
    return t;
}

std::optional<std::string> TagTranslator::tag(std::string_view s) {
    const auto close_name = [&] {
        const bool was = name_;
        name_ = false;
        return std::string(was ? ">\n" : "");
    };
    if (s == t_.think_open) return std::string(kThinkStart) + "\n";
    if (s == t_.think_close) return kQwenThinkClose;
    if (s == t_.calls_open || s == t_.calls_close) return std::string();
    if (s == t_.call_open) {
        name_ = true;
        return kQwenCallOpen;
    }
    if (s == t_.key_open) return close_name() + std::string(kParamStart);
    if (s == t_.key_close) return std::string(">\n");
    if (s == t_.val_open) return std::string();
    if (s == t_.val_close) return std::string("\n</parameter>\n");
    if (s == t_.call_close) return close_name() + "</function>\n</tool_call>";
    return std::nullopt;
}

std::string TagTranslator::piece(std::string_view s) {
    if (s.size() > 4 && s.front() == '<' && s.back() == '>')
        if (std::optional<std::string> r = tag(s)) return *r;
    return std::string(s);
}

std::string TagTranslator::text(std::string_view s) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t lt = s.find('<', i);
        if (lt == std::string_view::npos) break;
        const size_t gt = s.find('>', lt);
        if (gt == std::string_view::npos) break;
        if (std::optional<std::string> r = tag(s.substr(lt, gt + 1 - lt))) {
            out.append(s.substr(i, lt - i));
            out += *r;
            i = gt + 1;
        } else {
            out.append(s.substr(i, lt + 1 - i));
            i = lt + 1;
        }
    }
    out.append(s.substr(i));
    return out;
}

std::string qwen_to_hy4(std::string_view s, const Hy4Tags& t) {
    std::string out(s);
    auto replace = [&](std::string_view from, const std::string& to) {
        for (size_t at = 0; (at = out.find(from, at)) != std::string::npos; at += to.size())
            out.replace(at, from.size(), to);
    };
    // a call's opening: Hy4's call opening and the name (a malformed one's: Hy4's opening alone)
    for (size_t at = 0; (at = out.find(kQwenCallOpen, at)) != std::string::npos;) {
        const std::optional<CallOpening> call = call_opening_at(out, at);
        const size_t end = call ? call->end : at + kQwenCallOpen.size();
        const std::string to = t.calls_open + t.call_open + (call ? call->name : std::string());
        out.replace(at, end - at, to);
        at += to.size();
    }
    replace(kQwenThinkClose, t.think_close);
    replace(std::string(kThinkEnd), t.think_close);
    return out;
}

json hy4_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("enable_thinking");
    if (thinking_off(kwargs)) {
        out["reasoning_effort"] = "no_think";
        return out;
    }
    const json& e = jget(out, "reasoning_effort");
    if (e.is_string()) {
        const std::string v = e.get<std::string>();
        if (v == "medium" || v == "xhigh") out["reasoning_effort"] = "high";   // Qwen's levels: Hy4 has low, high, max
    }
    return out;
}

std::optional<BlockTags> BlockTags::from_template(std::string_view src) {
    BlockTags t;
    for (const std::string* tag : {&t.model, &t.think, &t.text, &t.end})
        if (src.find(*tag) == std::string_view::npos) return std::nullopt;
    // a picture's marker: the tag the template writes right after <|content_image|>
    if (const size_t at = src.find(t.image + "<|"); at != std::string_view::npos) {
        const size_t from = at + t.image.size(), to = src.find("|>", from);
        if (to != std::string_view::npos && to - from < 64) t.image_pad = std::string(src.substr(from, to + 2 - from));
    }
    return t;
}

std::string block_piece(std::string_view s, const BlockTags& t) {
    if (s == t.model) return std::string(1, kBlkModel);
    if (s == t.think) return std::string(1, kBlkThink);
    if (s == t.text) return std::string(1, kBlkText);
    if (s == t.call) return std::string(1, kBlkCall);
    if (s == t.end) return std::string(1, kBlkEnd);
    // a block of another kind (a tag the template writes for no reply, <|content_invoke_tool_text|>): its text is
    // the reply's
    if (s.size() > 12 && s.compare(0, 10, "<|content_") == 0 && s.compare(s.size() - 2, 2, "|>") == 0)
        return std::string(1, kBlkText);
    std::string out(s);
    out.erase(std::remove_if(out.begin(), out.end(), is_block_control), out.end());
    return out;
}

std::string blocks_control(std::string_view s, const BlockTags& t) {
    std::string out;
    const std::pair<const std::string*, char> tags[] = {
        {&t.model, kBlkModel}, {&t.think, kBlkThink}, {&t.text, kBlkText}, {&t.call, kBlkCall}, {&t.end, kBlkEnd}};
    for (size_t i = 0; i < s.size();) {
        bool hit = false;
        for (const auto& [tag, c] : tags)
            if (s.compare(i, tag->size(), *tag) == 0) {
                out.push_back(c);
                i += tag->size();
                hit = true;
                break;
            }
        if (hit) continue;
        if (!is_block_control(s[i])) out.push_back(s[i]);
        ++i;
    }
    return out;
}

std::string qwen_to_blocks(std::string_view s, const BlockTags& t, bool in_block) {
    std::string out;
    const std::string_view think = kThinkEnd;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, think.size(), think) == 0) {
            drop_trailing_newlines(out);
            if (in_block) out += t.end;
            in_block = false;
            i += think.size();
            while (i < s.size() && s[i] == '\n') ++i;
            continue;
        }
        if (const std::optional<CallOpening> call = call_opening_at(s, i)) {
            drop_trailing_newlines(out);
            if (in_block) out += t.end;
            out += t.model + call->name + t.call;
            in_block = true;
            i = call->end;
            continue;
        }
        out.push_back(s[i++]);
    }
    if (!in_block) drop_trailing_newlines(out);   // text outside a block is no part of the form
    return out;
}

json block_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("enable_thinking");
    if (thinking_off(kwargs)) {
        out["reasoning_effort"] = "none";
        return out;
    }
    const json& e = jget(out, "reasoning_effort");
    if (e.is_string() && e.get_ref<const std::string&>() == "xhigh")
        out["reasoning_effort"] = "high";   // Qwen's top level
    return out;
}

// ---- Gemma 4's form
namespace {
namespace g4 = gemma4;
// the tags Gemma4Translator reads as whole tokens in a text
constexpr std::string_view kG4Tags[] = {g4::kChannelOpen, g4::kChannelClose, g4::kCallOpen,
                                        g4::kCallClose,   g4::kQuote,        g4::kTurnOpen,
                                        g4::kTurnClose,   g4::kResponseOpen, g4::kResponseClose};
// a call's opening up to its name: "<|tool_call>call:"
const std::string kG4CallHead = std::string(g4::kCallOpen) + std::string(g4::kCallName);
const std::string kQwenParamClose = "\n</parameter>\n";
const std::string kQwenCallClose = std::string(kFuncEnd) + "\n" + std::string(kCallEnd);

bool is_space(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

/// a character inside a JSON string
void json_char(char c, std::string& out) {
    switch (c) {
        case '"': out += "\\\""; return;
        case '\\': out += "\\\\"; return;
        case '\n': out += "\\n"; return;
        case '\r': out += "\\r"; return;
        case '\t': out += "\\t"; return;
        default: break;
    }
    if ((unsigned char) c < 0x20) {
        char b[8];
        std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c);
        out += b;
    } else {
        out += c;
    }
}
}   // namespace

Gemma4Translator::Start Gemma4Translator::start_of(std::string_view end, bool thinking) {
    // a forced call's opening "<|tool_call>call:NAME{" ends the prompt: the reply starts at its first key
    if (const size_t call = end.rfind(g4::kCallOpen); call != std::string_view::npos && !end.empty() &&
                                                      end.back() == '{' &&
                                                      end.find(g4::kCallClose, call) == std::string_view::npos)
        return Start::kCallKey;
    if (ends_with(end, std::string(g4::kChannelOpen) + std::string(g4::kThought) + "\n")) return Start::kThought;
    return thinking ? Start::kMayOpen : Start::kText;
}

Gemma4Translator::Gemma4Translator(Start start) : st_(St::kText) {
    switch (start) {
        case Start::kText: break;
        case Start::kMayOpen: st_ = St::kMayOpen; break;
        case Start::kThought: st_ = St::kThought; break;
        case Start::kCallKey: st_ = St::kKey; break;
    }
}

std::string Gemma4Translator::text(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const std::string_view* hit = nullptr;
        if (s[i] == '<')
            for (const std::string_view& t : kG4Tags)
                if (s.compare(i, t.size(), t) == 0) {
                    hit = &t;
                    break;
                }
        if (hit == nullptr) {
            ch(s[i++], out);
            continue;
        }
        tag(*hit, out);
        i += hit->size();
    }
    return out;
}

void Gemma4Translator::end_call(std::string& out, bool in_param) {
    if (in_param) out += kQwenParamClose;
    out += kQwenCallClose;
    buf_.clear();
    stack_.clear();
    nkey_ = key_quote_ = key_quoted_ = nstr_ = false;
    st_ = St::kText;
}

void Gemma4Translator::open_call(std::string& out) {
    // its head "call:NAME", read up to the arguments' brace
    std::string_view name = strip(buf_);
    if (starts_with(name, g4::kCallName)) name.remove_prefix(g4::kCallName.size());
    out += kQwenCallOpen + std::string(strip(name)) + ">\n";
    buf_.clear();
}

/// no thought where one may open: the reasoning is empty
void Gemma4Translator::no_thought(std::string& out) {
    out += kQwenThinkClose;
    st_ = St::kText;
}

/// a channel's name follows; `first`: the reply's first channel, whose thought is the reasoning the parser reads
void Gemma4Translator::open_channel(bool first) {
    st_ = St::kChanHead;
    buf_.clear();
    swallow_ = first;
}

/// a channel no thought's: its tag dropped, its name so far read as it would be without it
void Gemma4Translator::channel_as_text(std::string& out) {
    const std::string held = std::exchange(buf_, {});
    st_ = std::exchange(swallow_, false) ? St::kMayOpen : St::kText;
    for (const char c : held) ch(c, out);
}

void Gemma4Translator::tag(std::string_view t, std::string& out) {
    switch (st_) {
        case St::kText: text_tag(t, out); return;
        case St::kMayOpen:
            if (t == g4::kChannelOpen) {
                open_channel(true);
                return;
            }
            no_thought(out);
            text_tag(t, out);
            return;
        case St::kChanHead: chan_head_tag(t, out); return;
        case St::kThought: thought_tag(t, out); return;
        case St::kDropChan:
            if (t == g4::kChannelClose) st_ = St::kText;
            return;
        case St::kNested: nested_tag(t, out); return;
        case St::kCallHead:
        case St::kKey:
        case St::kValue:
        case St::kStr:
        case St::kScalar:
        case St::kAfterValue:
        case St::kCallEnd: call_tag(t, out); return;
    }
}

/// a tag in the answer: a channel's or a call's opening; another tag (a turn's, a tool response's, a quote) its text,
/// a stray channel close dropped
void Gemma4Translator::text_tag(std::string_view t, std::string& out) {
    if (t == g4::kChannelOpen) {
        open_channel(false);
    } else if (t == g4::kCallOpen) {
        st_ = St::kCallHead;
        buf_.clear();
    } else if (t != g4::kChannelClose) {
        out += t;
    }
}

/// a tag right after a channel's name: an empty thought, else the channel no thought's
void Gemma4Translator::chan_head_tag(std::string_view t, std::string& out) {
    if (buf_ == g4::kThought && t == g4::kChannelClose) {
        buf_.clear();
        if (std::exchange(swallow_, false)) out += kQwenThinkClose;
        st_ = St::kText;
        return;
    }
    channel_as_text(out);
    tag(t, out);
}

/// a tag inside a thought: its close or a call ends it; another tag its text, a channel's opening dropped
void Gemma4Translator::thought_tag(std::string_view t, std::string& out) {
    if (t == g4::kChannelClose || t == g4::kCallOpen) {
        out += kQwenThinkClose;
        st_ = St::kText;
        if (t == g4::kCallOpen) tag(t, out);
    } else if (t != g4::kChannelOpen) {
        out += t;
    }
}

/// a tag in a call outside a nested value: a string's quotes, the call's close; inside a string its text, elsewhere
/// another tag dropped
void Gemma4Translator::call_tag(std::string_view t, std::string& out) {
    if (st_ == St::kKey && (t == g4::kQuote || key_quote_)) {   // a quoted key's quotes, a tag's text inside them
        if (t == g4::kQuote) key_quote_tag();
        else buf_ += t;
        return;
    }
    if (st_ == St::kStr) {
        if (t == g4::kQuote) st_ = St::kAfterValue;
        else out += t;
    } else if (st_ == St::kValue && t == g4::kQuote) {
        st_ = St::kStr;
    } else if (t == g4::kCallClose) {
        if (st_ == St::kCallHead) open_call(out);   // a head closed without its brace: a call without arguments
        end_call(out, st_ == St::kValue || st_ == St::kScalar || st_ == St::kAfterValue);
    }
}

/// a tag inside a nested value: a quote opens or closes a key or a string; inside them another tag is their text
void Gemma4Translator::nested_tag(std::string_view t, std::string& out) {
    if (t == g4::kQuote && nkey_) {
        key_quote_tag();
    } else if (nkey_ && key_quote_) {
        buf_ += t;
    } else if (t == g4::kQuote) {
        out += '"';
        nstr_ = !nstr_;
    } else if (nstr_) {
        for (const char c : t) json_char(c, out);
    } else if (t == g4::kCallClose) {
        end_call(out, true);
    }
}

void Gemma4Translator::chan_head(char c, std::string& out) {
    buf_ += c;
    const std::string_view th = g4::kThought;
    if (buf_.size() <= th.size() && th.compare(0, buf_.size(), buf_) == 0) return;   // "thought" so far
    if (buf_.size() == th.size() + 1 && starts_with(buf_, th) && is_space(c)) {
        // a thought: the reply's first is the reasoning the parser reads already; one after the answer began is
        // dropped
        buf_.clear();
        st_ = std::exchange(swallow_, false) ? St::kThought : St::kDropChan;
        return;
    }
    channel_as_text(out);
}

void Gemma4Translator::open_nested(char c, std::string& out) {
    stack_ += c;
    nkey_ = c == '{';   // a dict's key comes first
    out += c;
}

void Gemma4Translator::nested(char c, std::string& out) {
    const auto close = [&] {
        out += c;
        stack_.pop_back();
        nkey_ = key_quoted_ = false;
        if (stack_.empty()) st_ = St::kAfterValue;
    };
    if (nstr_) {
        json_char(c, out);
        return;
    }
    if (nkey_) {   // a dict's bare (or quoted) key, up to its colon
        if (key_quote_) {
            buf_ += c;
        } else if (is_space(c) && (buf_.empty() || key_quoted_)) {   // (around the key)
        } else if (buf_.empty() && !key_quoted_ && c == '}') {
            close();
        } else if (c != ':') {
            buf_ += c;
        } else {
            out += '"';
            for (const char k : key_quoted_ ? buf_ : strip(buf_)) json_char(k, out);
            out += "\":";
            buf_.clear();
            nkey_ = key_quoted_ = false;
        }
        return;
    }
    switch (c) {
        case '{':
        case '[': open_nested(c, out); return;
        case '}':
        case ']': close(); return;
        case ',':
            out += c;
            nkey_ = stack_.back() == '{';
            return;
        default:
            if (!is_space(c)) out += c;   // a number, a boolean or null
    }
}

/// a top-level key's character, up to its colon (a quoted key's text as it is, a bare one's stripped); '}' before
/// one: the arguments end
void Gemma4Translator::key(char c, std::string& out) {
    if (key_quote_) {
        buf_ += c;
    } else if (buf_.empty() && !key_quoted_ && c == '}') {
        st_ = St::kCallEnd;
    } else if (is_space(c) && (buf_.empty() || key_quoted_)) {   // (around the key)
    } else if (c == ',' && buf_.empty() && !key_quoted_) {       // (the value's comma before it)
    } else if (c != ':') {
        buf_ += c;
    } else {
        out += std::string(kParamStart) + (key_quoted_ ? buf_ : std::string(strip(buf_))) + ">\n";
        buf_.clear();
        key_quoted_ = false;
        st_ = St::kValue;
    }
}

/// a key's quote tag: it opens or closes the key's text
void Gemma4Translator::key_quote_tag() {
    key_quote_ = !key_quote_;
    key_quoted_ = true;
}

/// a top-level value's first character: a nested value's bracket, else a scalar's (a string opens with a quote tag)
void Gemma4Translator::value_start(char c, std::string& out) {
    if (is_space(c)) return;
    if (c == '{' || c == '[') {
        st_ = St::kNested;
        open_nested(c, out);
        return;
    }
    st_ = St::kScalar;
    scalar(c, out);
}

/// a number's, a boolean's or null's character, up to the value's end
void Gemma4Translator::scalar(char c, std::string& out) {
    if (!close_value(c, out) && !is_space(c)) out += c;
}

/// whether `c` ends a top-level value, its parameter closed: ',' (a key follows) or '}' (the arguments end)
bool Gemma4Translator::close_value(char c, std::string& out) {
    if (c != ',' && c != '}') return false;
    out += kQwenParamClose;
    st_ = c == ',' ? St::kKey : St::kCallEnd;
    return true;
}

void Gemma4Translator::ch(char c, std::string& out) {
    switch (st_) {
        case St::kText:
        case St::kThought:
        case St::kStr: out += c; return;
        case St::kMayOpen:
            no_thought(out);
            out += c;
            return;
        case St::kChanHead: chan_head(c, out); return;
        case St::kDropChan:
        case St::kCallEnd: return;
        case St::kCallHead:
            if (c == '{') {
                open_call(out);
                st_ = St::kKey;
            } else {
                buf_ += c;
            }
            return;
        case St::kKey: key(c, out); return;
        case St::kValue: value_start(c, out); return;
        case St::kScalar: scalar(c, out); return;
        case St::kAfterValue: close_value(c, out); return;
        case St::kNested: nested(c, out); return;
    }
}

std::string qwen_to_gemma4(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (const std::optional<CallOpening> call = call_opening_at(s, i)) {
            drop_trailing_newlines(out);   // (the blank line Qwen's form has)
            out += kG4CallHead + call->name + "{";
            i = call->end;
            continue;
        }
        if (s.compare(i, kThinkEnd.size(), kThinkEnd) == 0) {   // the close of thinking, "\n<channel|>" as the
                                                                // template writes it
            if (out.empty() || out.back() != '\n') out += '\n';
            out += g4::kChannelClose;
            i += kThinkEnd.size();
            while (i < s.size() && s[i] == '\n') ++i;
            continue;
        }
        out += s[i++];
    }
    return out;
}

json gemma4_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("reasoning_effort");
    out["enable_thinking"] = !thinking_off(kwargs);
    return out;
}

// ---- Mistral's form
namespace {
constexpr std::string_view kMsThink = nemochonk::kThink, kMsThinkEnd = nemochonk::kThinkEnd,
                           kMsCalls = nemochonk::kCalls, kMsArgs = nemochonk::kArgs, kMsBos = nemochonk::kBos,
                           kMsEos = nemochonk::kEos;
constexpr std::string_view kMsTags[] = {kMsThink, kMsThinkEnd, kMsCalls, kMsArgs};
// Mistral's effort levels by Qwen's (kQwenEfforts' order)
const char* const kMsEfforts[] = {"low", "high", "high", "max"};
constexpr const char* kMsOwnEfforts[] = {"low", "high", "max"};
constexpr int kHexDigits = 4;   // a \u escape's

/// code point `cp` as UTF-8
void put_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out += (char) cp;
    } else if (cp < 0x800) {
        out += (char) (0xC0 | (cp >> 6));
        out += (char) (0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char) (0xE0 | (cp >> 12));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    } else {
        out += (char) (0xF0 | (cp >> 18));
        out += (char) (0x80 | ((cp >> 12) & 0x3F));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    }
}

/// a JSON escape's character (after the backslash) as its text; 'u' none (its digits follow)
std::string_view json_escape_text(char c) {
    switch (c) {
        case 'n': return "\n";
        case 't': return "\t";
        case 'r': return "\r";
        case 'b': return "\b";
        case 'f': return "\f";
        case '"': return "\"";
        case '\\': return "\\";
        case '/': return "/";
        default: return {};
    }
}
}   // namespace

MistralTranslator::Start MistralTranslator::start_of(std::string_view end, bool thinking) {
    if (ends_with(end, kMsArgs)) return Start::kArgs;   // a forced call's opening "[TOOL_CALLS]NAME[ARGS]"
    if (ends_with(end, kMsThink)) return Start::kThought;
    return thinking ? Start::kMayOpen : Start::kText;
}

MistralTranslator::MistralTranslator(Start start) : st_(St::kText) {
    switch (start) {
        case Start::kText: break;
        case Start::kMayOpen: st_ = St::kMayOpen; break;
        case Start::kThought: st_ = St::kThought; break;
        case Start::kArgs: st_ = St::kArgs; break;
    }
}

std::string MistralTranslator::text(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const std::string_view* hit = nullptr;
        if (s[i] == '[')
            for (const std::string_view& t : kMsTags)
                if (s.compare(i, t.size(), t) == 0) {
                    hit = &t;
                    break;
                }
        if (hit == nullptr) {
            ch(s[i++], out);
            continue;
        }
        tag(*hit, out);
        i += hit->size();
    }
    return out;
}

void MistralTranslator::open_call() {
    st_ = St::kName;
    buf_.clear();
}

/// the call's end, whatever of it is open closed first (a call cut short by the next one)
void MistralTranslator::close_call(std::string& out) {
    if (st_ == St::kName) out += kQwenCallOpen + std::string(strip(buf_)) + ">\n";
    if (st_ == St::kValue || st_ == St::kStr || st_ == St::kRaw || st_ == St::kAfter) out += kQwenParamClose;
    out += kQwenCallClose;
    buf_.clear();
    in_key_ = esc_ = raw_str_ = false;
    hex_.clear();
    depth_ = 0;
    st_ = St::kText;
}

void MistralTranslator::tag(std::string_view t, std::string& out) {
    const bool in_string = st_ == St::kStr || (st_ == St::kRaw && raw_str_) || (st_ == St::kColon && in_key_);
    if (in_string) {   // a tag's text inside a string is the string's
        for (const char c : t) ch(c, out);
        return;
    }
    switch (st_) {
        case St::kMayOpen:
            if (t == kMsThink) {   // the reply's thought: the reasoning the parser reads already
                st_ = St::kThought;
                return;
            }
            out += kQwenThinkClose;
            st_ = St::kText;
            tag(t, out);
            return;
        case St::kThought:
            if (t == kMsThinkEnd || t == kMsCalls) {
                out += kQwenThinkClose;
                st_ = St::kText;
                if (t == kMsCalls) open_call();
            }
            return;
        case St::kDropThought:
            if (t == kMsThinkEnd) st_ = St::kText;
            return;
        case St::kText:
            if (t == kMsCalls) open_call();
            else if (t == kMsThink) st_ = St::kDropThought;
            else if (t == kMsArgs) out += t;
            return;
        case St::kName:
            if (t == kMsArgs) {
                out += kQwenCallOpen + std::string(strip(buf_)) + ">\n";
                buf_.clear();
                st_ = St::kArgs;
            } else if (t == kMsCalls) {   // a call without arguments, the next one after it
                close_call(out);
                open_call();
            }
            return;
        default:   // inside a call's arguments: the next call ends it
            if (t == kMsCalls) {
                close_call(out);
                open_call();
            }
    }
}

/// a JSON string's character, unescaped into `to`; true: its closing quote
bool MistralTranslator::string_char(char c, std::string& to) {
    if (!hex_.empty()) {   // "u" and the digits so far
        hex_ += c;
        if (hex_.size() < 1 + kHexDigits) return false;
        const uint32_t v = (uint32_t) std::strtoul(hex_.c_str() + 1, nullptr, 16);
        hex_.clear();
        if (v >= 0xD800 && v < 0xDC00) {
            high_ = v;
        } else if (v >= 0xDC00 && v < 0xE000 && high_ != 0) {
            put_utf8(0x10000 + ((high_ - 0xD800) << 10) + (v - 0xDC00), to);
            high_ = 0;
        } else {
            put_utf8(v, to);
            high_ = 0;
        }
        return false;
    }
    if (esc_) {
        esc_ = false;
        if (c == 'u') hex_ = "u";
        else to += json_escape_text(c);
        return false;
    }
    if (c == '"') return true;
    if (c == '\\') esc_ = true;
    else to += c;
    return false;
}

/// a nested value's character, its JSON as it is, up to its last bracket
void MistralTranslator::raw(char c, std::string& out) {
    out += c;
    if (raw_str_) {
        if (esc_) esc_ = false;
        else if (c == '\\') esc_ = true;
        else if (c == '"') raw_str_ = false;
        return;
    }
    if (c == '"') raw_str_ = true;
    else if (c == '{' || c == '[') ++depth_;
    else if ((c == '}' || c == ']') && --depth_ == 0) st_ = St::kAfter;
}

/// after a value: ',' (a key follows) or '}' (the arguments end); a scalar's characters up to them
void MistralTranslator::after(char c, std::string& out) {
    if (c == ',' || c == '}') {
        out += kQwenParamClose;
        st_ = St::kKey;
        if (c == '}') close_call(out);
    } else if (!is_space(c)) {
        out += c;   // a number, a boolean or null
    }
}

void MistralTranslator::ch(char c, std::string& out) {
    switch (st_) {
        case St::kText:
        case St::kThought: out += c; return;
        case St::kMayOpen:
            out += kQwenThinkClose;
            st_ = St::kText;
            out += c;
            return;
        case St::kDropThought: return;
        case St::kName: buf_ += c; return;
        case St::kArgs:   // up to the arguments' brace
            if (c == '{') st_ = St::kKey;
            return;
        case St::kKey:
            if (c == '"') {
                in_key_ = true;
                buf_.clear();
                st_ = St::kColon;   // (the key's text first: string_char while in_key_)
            } else if (c == '}') {
                close_call(out);
            }
            return;
        case St::kColon:
            if (in_key_) {
                if (string_char(c, buf_)) in_key_ = false;
                return;
            }
            if (c == ':') {
                out += std::string(kParamStart) + buf_ + ">\n";
                buf_.clear();
                st_ = St::kValue;
            }
            return;
        case St::kValue:
            if (is_space(c)) return;
            if (c == '"') {
                st_ = St::kStr;
            } else if (c == '{' || c == '[') {
                st_ = St::kRaw;
                depth_ = 0;
                raw(c, out);
            } else {
                st_ = St::kAfter;
                after(c, out);
            }
            return;
        case St::kStr:
            if (string_char(c, out)) st_ = St::kAfter;
            return;
        case St::kRaw: raw(c, out); return;
        case St::kAfter: after(c, out); return;
    }
}

std::string qwen_to_mistral(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (const std::optional<CallOpening> call = call_opening_at(s, i)) {
            drop_trailing_newlines(out);   // (the blank line Qwen's form has)
            out += std::string(kMsCalls) + call->name + std::string(kMsArgs);
            i = call->end;
            continue;
        }
        if (s.compare(i, kQwenCallOpen.size(), kQwenCallOpen) == 0) {   // a call the model names itself
            drop_trailing_newlines(out);
            out += kMsCalls;
            i += kQwenCallOpen.size();
            continue;
        }
        if (s.compare(i, kThinkEnd.size(), kThinkEnd) == 0) {   // the close of thinking, right after the reasoning
            drop_trailing_newlines(out);
            out += kMsThinkEnd;
            i += kThinkEnd.size();
            while (i < s.size() && s[i] == '\n') ++i;
            continue;
        }
        out += s[i++];
    }
    return out;
}

json mistral_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    const json& e = jget(kwargs, "reasoning_effort");
    const std::string level = e.is_string() ? e.get<std::string>() : "";
    const auto own = std::find(std::begin(kMsOwnEfforts), std::end(kMsOwnEfforts), level);
    const auto qwen = std::find(std::begin(kQwenEfforts), std::end(kQwenEfforts), level);
    if (thinking_off(kwargs)) out["reasoning_effort"] = kMsEfforts[0];
    else if (own == std::end(kMsOwnEfforts) && qwen != std::end(kQwenEfforts))
        out["reasoning_effort"] = kMsEfforts[qwen - std::begin(kQwenEfforts)];
    else if (own == std::end(kMsOwnEfforts)) out.erase("reasoning_effort");   // (the template's default)
    out.erase("enable_thinking");
    return out;
}

// ---- Muse's form
namespace {
constexpr std::string_view kMuStart = "<|start|>", kMuMessage = "<|message|>", kMuEom = "<|eom|>", kMuEot = "<|eot|>",
                           kMuBos = "<|begin_of_text|>", kMuPatch = "<|patch|>", kMuImage = "<|image_start|>",
                           kMuImageEnd = "<|image_end|>";
constexpr std::string_view kMuCalls = "<atem:function_calls>", kMuInvoke = "<atem:invoke name=\"",
                           kMuInvokeEnd = "</atem:invoke>", kMuParam = "<atem:parameter name=\"",
                           kMuParamEnd = "</atem:parameter>";
const std::string kMuAssistant = std::string(kMuStart) + "assistant";
const std::string kMuAnswer = " to=user" + std::string(kMuMessage);   // the answer's opening after kMuAssistant
constexpr std::pair<std::string_view, std::string_view> kMuEscapes[] = {
    {"&", "&amp;"}, {"\"", "&quot;"}, {"'", "&#39;"}, {"<", "&lt;"}, {">", "&gt;"}};

std::string muse_attr(std::string_view s) {
    std::string out;
    for (const char c : s) {
        const auto* e =
            std::find_if(std::begin(kMuEscapes), std::end(kMuEscapes), [&](const auto& x) { return x.first[0] == c; });
        if (e == std::end(kMuEscapes)) out += c;
        else out += e->second;
    }
    return out;
}
std::string muse_unattr(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const auto* e = std::find_if(std::begin(kMuEscapes), std::end(kMuEscapes),
                                     [&](const auto& x) { return s.compare(i, x.second.size(), x.second) == 0; });
        if (e == std::end(kMuEscapes)) {
            out += s[i++];
        } else {
            out += e->first;
            i += e->second.size();
        }
    }
    return out;
}
/// how much of `s`'s end may be the start of `tag`
size_t held_prefix(std::string_view s, std::string_view tag) {
    for (size_t n = std::min(s.size(), tag.size() - 1); n > 0; --n)
        if (s.compare(s.size() - n, n, tag, 0, n) == 0) return n;
    return 0;
}
}   // namespace

/// one thing read from buf_; false: more text is needed
bool MuseCall::step(std::string& out) {
    if (st_ == St::kValue) {
        const size_t at = buf_.find(kMuParamEnd);
        if (at == std::string::npos) {   // the value's text, but for what may be its close
            const size_t keep = held_prefix(buf_, kMuParamEnd);
            out.append(buf_, 0, buf_.size() - keep);
            buf_.erase(0, buf_.size() - keep);
            return false;
        }
        // the close, where another parameter or the call's end follows; else the value's own text
        const std::string_view after = lstrip(std::string_view(buf_).substr(at + kMuParamEnd.size()));
        bool closes = false, may = after.empty();
        for (const std::string_view next : {kMuParam, kMuInvokeEnd}) {
            closes = closes || starts_with(after, next);
            may = may || starts_with(next, after);
        }
        if (!closes && may) {
            out.append(buf_, 0, at);
            buf_.erase(0, at);
            return false;
        }
        out.append(buf_, 0, closes ? at : at + kMuParamEnd.size());
        buf_.erase(0, at + kMuParamEnd.size());
        if (closes) {
            out += kQwenParamClose;
            st_ = St::kCall;
        }
        return true;
    }
    // outside a value: the next tag, the text around the tags dropped
    const size_t open = buf_.find('<');
    if (open == std::string::npos) {
        buf_.clear();
        return false;
    }
    buf_.erase(0, open);
    const std::string_view name_tag = st_ == St::kOutside ? kMuInvoke : kMuParam;
    if (starts_with(buf_, name_tag)) {
        const size_t end = buf_.find("\">", name_tag.size());
        if (end == std::string::npos) return false;
        const std::string name = muse_unattr(std::string_view(buf_).substr(name_tag.size(), end - name_tag.size()));
        buf_.erase(0, end + 2);
        if (st_ == St::kOutside) {
            out += kQwenCallOpen + name + ">\n";
            any_ = true;
            st_ = St::kCall;
        } else {
            out += std::string(kParamStart) + name + ">\n";
            st_ = St::kValue;
        }
        return true;
    }
    if (st_ == St::kCall && starts_with(buf_, kMuInvokeEnd)) {
        out += kQwenCallClose;
        buf_.erase(0, kMuInvokeEnd.size());
        st_ = St::kOutside;
        return true;
    }
    if (starts_with(name_tag, buf_) || (st_ == St::kCall && starts_with(kMuInvokeEnd, buf_))) return false;
    buf_.erase(0, 1);   // another tag
    return true;
}

std::string MuseCall::text(std::string_view s) {
    std::string out;
    buf_ += s;
    while (step(out)) {}
    return out;
}

std::string MuseCall::end() {
    std::string out;
    if (st_ == St::kValue) {
        std::string_view rest = buf_;
        if (const size_t at = rest.find(kMuParamEnd); at != std::string_view::npos) rest = rest.substr(0, at);
        out += std::string(rest) + kQwenParamClose;
    }
    if (st_ != St::kOutside) out += kQwenCallClose;
    st_ = St::kOutside;
    buf_.clear();
    return out;
}

std::string muse_to_qwen(std::string_view s) {
    // a reply alone goes on where its prompt stopped, inside the first message's header: " to=self<|message|>..."
    if (const size_t msg = s.find(kMuMessage); msg != std::string_view::npos && msg < s.find(kMuStart))
        return muse_to_qwen(kMuAssistant + std::string(s));
    std::string out;
    for (size_t at = 0; at < s.size();) {
        const size_t start = s.find(kMuStart, at);
        out += s.substr(at, std::min(start, s.size()) - at);
        if (start == std::string_view::npos) break;
        const size_t msg = s.find(kMuMessage, start);
        if (msg == std::string_view::npos) {
            out += s.substr(start);
            break;
        }
        const std::string_view head = s.substr(start + kMuStart.size(), msg - start - kMuStart.size());
        const size_t body = msg + kMuMessage.size();
        const size_t end = std::min({s.find(kMuEom, body), s.find(kMuEot, body), s.size()});
        const std::string_view text = s.substr(body, end - body);
        const bool ours = starts_with(head, "assistant");
        if (ours && head.find(" to=self") != std::string_view::npos) {
            out += std::string(kThinkStart) + "\n" + std::string(text);
            if (end < s.size()) out += "\n" + kQwenThinkClose;   // (else it is being written)
        } else if (ours && text.find(kMuCalls) != std::string_view::npos) {
            MuseCall call;
            out += call.text(text);
            out += call.end();
        } else {
            out += text;
        }
        at = s.compare(end, kMuEom.size(), kMuEom) == 0 ? end + kMuEom.size() : end;   // (more of the turn follows)
    }
    return out;
}

std::string qwen_to_muse(std::string_view s, bool in_block) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, kThinkEnd.size(), kThinkEnd) == 0) {
            drop_trailing_newlines(out);
            if (in_block) out += kMuEom;
            in_block = false;
            i += kThinkEnd.size();
            while (i < s.size() && s[i] == '\n') ++i;
            continue;
        }
        if (const std::optional<CallOpening> call = call_opening_at(s, i)) {
            drop_trailing_newlines(out);
            if (in_block) out += kMuEom;
            out += kMuAssistant + " to=" + call->name + std::string(kMuMessage) + std::string(kMuCalls) + "\n" +
                   std::string(kMuInvoke) + muse_attr(call->name) + "\">\n";
            in_block = true;
            i = call->end;
            continue;
        }
        out += s[i++];
    }
    if (!in_block) drop_trailing_newlines(out);   // text outside a message is no part of the form
    return out;
}

std::string muse_control(std::string_view s) {
    constexpr std::pair<std::string_view, char> tags[] = {
        {kMuStart, kBlkModel}, {kMuMessage, kBlkText}, {kMuEom, kBlkEnd}, {kMuEot, kBlkEnd}};
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const auto* t = std::find_if(std::begin(tags), std::end(tags),
                                     [&](const auto& x) { return s.compare(i, x.first.size(), x.first) == 0; });
        if (t != std::end(tags)) {
            out += t->second;
            i += t->first.size();
        } else {
            if (!is_block_control(s[i])) out += s[i];
            ++i;
        }
    }
    return out;
}

namespace {
/// a request's template kwargs as Muse's reasoning_effort (Qwen's levels are its own); thinking off: the lowest, which
/// ChatForm::prompt takes out again
json muse_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    if (thinking_off(kwargs)) out["reasoning_effort"] = kQwenEfforts[0];
    return out;
}
}   // namespace

std::string ChatForm::prompt(std::string text, const json& kwargs) const {
    if (kind_ != Kind::kMuse || !thinking_off(kwargs) || !ends_with(text, kMuAssistant)) return text;
    // no thinking: no reasoning strength in the system message (the template's own line, its last but the
    // recipients'), and the reply starts in its answer
    const size_t sys_end = text.find(kMuEot);
    const std::string_view line = "Reasoning strength: 8.\n\n", next = "Use the appropriate recipient";
    if (const size_t at = text.rfind(std::string(line) + std::string(next), sys_end); at != std::string::npos)
        text.erase(at, line.size());
    return text + kMuAnswer;
}

// ---- the template's form
namespace {
/// a Gemma 4 template: it writes a call's opening
bool is_gemma4_template(std::string_view source) { return source.find(kG4CallHead) != std::string_view::npos; }
/// a Mistral template: it writes a user's turn in its tags (AtomicChat's Mistral 5 Nano files' writes no calls)
bool is_mistral_template(std::string_view source) {
    return source.find(nemochonk::kInst) != std::string_view::npos &&
           source.find(nemochonk::kInstEnd) != std::string_view::npos;
}

/// a Muse template: it writes calls in its tags and opens the assistant's message
bool is_muse_template(std::string_view source) {
    return source.find(kMuCalls) != std::string_view::npos && source.find(kMuAssistant) != std::string_view::npos;
}

/// Qwen's form's text in its compact flavor: the close of thinking "\n</think>\n\n" as "</think>" alone
std::string compact_think_close(std::string_view text) {
    std::string out(text);
    const std::string close = "\n" + kQwenThinkClose;
    for (size_t at = out.find(close); at != std::string::npos; at = out.find(close, at + kThinkEnd.size()))
        out.replace(at, close.size(), kThinkEnd);
    return out;
}

/// a request's template kwargs in Qwen's form: an effort level the template refuses (`refused_levels`) as the next one
/// up it takes, else the next one down
json qwen_kwargs(const json& kwargs, const std::vector<std::string>& refused_levels) {
    const json& e = jget(kwargs, "reasoning_effort");
    auto refused = [&](std::string_view level) {
        return std::find(refused_levels.begin(), refused_levels.end(), level) != refused_levels.end();
    };
    if (!e.is_string() || !refused(e.get_ref<const std::string&>())) return kwargs;
    const size_t n = std::size(kQwenEfforts);
    size_t at = 0;
    while (at < n && e.get_ref<const std::string&>() != kQwenEfforts[at]) ++at;
    std::optional<size_t> take;
    for (size_t k = at + 1; k < n && !take; ++k)
        if (!refused(kQwenEfforts[k])) take = k;
    for (size_t k = at; k-- > 0 && !take;)
        if (!refused(kQwenEfforts[k])) take = k;
    json out = kwargs;
    if (take) out["reasoning_effort"] = kQwenEfforts[*take];
    return out;
}
}   // namespace

ChatForm ChatForm::of_template(std::string_view source) {
    ChatForm f;
    if (std::optional<Hy4Tags> hy4_tags = Hy4Tags::from_template(source)) {
        f.kind_ = Kind::kHy4;
        f.hy4_ = std::move(*hy4_tags);
    } else if (std::optional<BlockTags> block_tags = BlockTags::from_template(source)) {
        f.kind_ = Kind::kBlocks;
        f.blocks_ = std::move(*block_tags);
    } else if (is_gemma4_template(source)) {
        f.kind_ = Kind::kGemma4;
    } else if (is_mistral_template(source)) {
        f.kind_ = Kind::kMistral;
    } else if (is_muse_template(source)) {
        f.kind_ = Kind::kMuse;
    } else {   // Qwen's: its flavor and the effort levels its template refuses, by renders of it
        const std::optional<std::string> off = probe_generation_prompt(source, {{"enable_thinking", false}});
        f.compact_ = off && ends_with(*off, std::string(kThinkStart) + std::string(kThinkEnd));
        for (const char* level : kQwenEfforts)
            if (!probe_generation_prompt(source, {{"reasoning_effort", level}})) f.refused_.emplace_back(level);
        if (f.refused_.size() == std::size(kQwenEfforts)) f.refused_.clear();   // it renders none: as it is
    }
    return f;
}

std::string ChatForm::to_model(std::string_view text, bool in_block) const {
    switch (kind_) {
        case Kind::kHy4: return qwen_to_hy4(text, hy4_);
        case Kind::kBlocks: return qwen_to_blocks(text, blocks_, in_block);
        case Kind::kGemma4: return qwen_to_gemma4(text);
        case Kind::kMistral: return qwen_to_mistral(text);
        case Kind::kMuse: return qwen_to_muse(text, in_block);
        case Kind::kQwen: break;
    }
    return compact_ ? compact_think_close(text) : std::string(text);
}

std::string ChatForm::to_parser(std::string_view text) const {
    // Hy4's, Gemma 4's and Mistral's replies reach the parser in Qwen's form already (Pieces)
    if (kind_ == Kind::kBlocks) return blocks_control(qwen_to_blocks(text, blocks_, false), blocks_);
    if (kind_ == Kind::kMuse) return muse_control(qwen_to_muse(text, false));
    return std::string(text);
}

std::string ChatForm::qwen_text(std::string_view text) const {
    switch (kind_) {
        case Kind::kHy4: return TagTranslator(hy4_).text(text);
        case Kind::kGemma4: return Gemma4Translator().text(text);
        case Kind::kMistral: return MistralTranslator().text(text);
        case Kind::kMuse: return muse_to_qwen(text);
        case Kind::kBlocks:
        case Kind::kQwen: break;
    }
    return std::string(text);
}

json ChatForm::template_tokens() const {
    if (kind_ == Kind::kGemma4) return {{"bos_token", std::string(g4::kBos)}};
    if (kind_ == Kind::kMistral) return {{"bos_token", std::string(kMsBos)}, {"eos_token", std::string(kMsEos)}};
    if (kind_ == Kind::kMuse) return {{"bos_token", std::string(kMuBos)}};
    return json::object();
}

std::vector<std::string_view> ChatForm::stop_texts() const {
    if (kind_ == Kind::kGemma4)
        return std::vector<std::string_view>(std::begin(g4::kReplyEnds), std::end(g4::kReplyEnds));
    if (kind_ == Kind::kMistral) return {};   // (its end of text the GGUF's eos)
    if (kind_ == Kind::kMuse) return {kMuEot};
    return {kImEnd, kEndOfText};
}

json ChatForm::kwargs(const json& kwargs) const {
    switch (kind_) {
        case Kind::kHy4: return hy4_kwargs(kwargs);
        case Kind::kBlocks: return block_kwargs(kwargs);
        case Kind::kGemma4: return gemma4_kwargs(kwargs);
        case Kind::kMistral: return mistral_kwargs(kwargs);
        case Kind::kMuse: return muse_kwargs(kwargs);
        case Kind::kQwen: break;
    }
    return qwen_kwargs(kwargs, refused_);
}

ChatForm::MediaTags ChatForm::media_tags() const {
    switch (kind_) {
        case Kind::kHy4: return {hy4_.image_start, hy4_.image_pad, hy4_.video_pad, ""};
        // a block form's picture block and the marker its template writes after the block's tag, no place for a video
        case Kind::kBlocks: return {blocks_.image, blocks_.image_pad, "", ""};
        case Kind::kGemma4:
            return {std::string(g4::kImageStart), std::string(g4::kImagePad), "", std::string(g4::kImageEnd)};
        // a picture's pads (its rows, the encoder's row breaks among them), then its end; no start, no video
        case Kind::kMistral: return {"", std::string(nemochonk::kImagePad), "", std::string(nemochonk::kImageEnd)};
        case Kind::kMuse: return {std::string(kMuImage), std::string(kMuPatch), "", std::string(kMuImageEnd)};
        case Kind::kQwen: break;
    }
    return {kQwenVisionStart, kQwenImagePad, kQwenVideoPad, ""};
}

std::string ChatForm::video_marker() const {
    return kind_ == Kind::kHy4 ? hy4_.video_start + hy4_.video_pad + hy4_.video_end : kQwenVideoGroup;
}

std::string ChatForm::video_text(int groups, const std::vector<double>& times) const {
    // Qwen3VLProcessor's: "<1.5 seconds><|vision_start|>" pads "<|vision_end|>" a pair of frames; the HunYuan team's
    // HY4 processor's: "<1.5 seconds><｜hy_image▁start｜>" pads "<｜hy_image▁end｜>" a frame, inside the video's own
    // tags
    const bool is_hy4 = kind_ == Kind::kHy4;
    const std::string group = is_hy4 ? hy4_.image_start + hy4_.video_pad + hy4_.image_end : kQwenVideoGroup;
    std::string out = is_hy4 ? hy4_.video_start : std::string();
    for (int g = 0; g < groups; ++g) {
        char t[64];
        std::snprintf(t, sizeof t, "<%.1f seconds>", g < (int) times.size() ? times[(size_t) g] : 0.0);
        out += t;
        out += group;
    }
    if (is_hy4) out += hy4_.video_end;
    return out;
}

std::optional<bool> ChatForm::thinks_after(std::string_view last_piece) const {
    switch (kind_) {
        case Kind::kHy4: return last_piece == hy4_.think_open;   // its last tag says
        case Kind::kGemma4:
            if (last_piece == g4::kChannelClose || last_piece == g4::kResponseClose) return false;
            break;
        case Kind::kMistral: return last_piece != kMsThinkEnd;   // (every effort level thinks)
        case Kind::kMuse: return last_piece != kMuMessage;       // (its answer opened)
        case Kind::kBlocks:
        case Kind::kQwen: break;
    }
    return std::nullopt;
}

ChatForm::Pieces::Pieces(const ChatForm& form, std::string_view prompt_end, bool thinking, bool native)
    : kind_(form.kind_), blocks_(form.blocks()) {
    if (kind_ == Kind::kHy4) hy4_.emplace(form.hy4_);
    if (kind_ == Kind::kGemma4) gemma4_.emplace(Gemma4Translator::start_of(prompt_end, thinking));
    if (kind_ == Kind::kMistral && !native) mistral_.emplace(MistralTranslator::start_of(prompt_end, thinking));
}

std::string ChatForm::Pieces::piece(std::string_view s) {
    switch (kind_) {
        case Kind::kHy4: return hy4_->piece(s);
        case Kind::kBlocks: return block_piece(s, *blocks_);
        case Kind::kGemma4: return gemma4_->text(s);
        case Kind::kMistral: return mistral_ ? mistral_->text(s) : std::string(s);
        case Kind::kMuse: return muse_control(s);
        case Kind::kQwen: break;
    }
    return std::string(s);
}

std::vector<int32_t> expand_media_pads(const std::vector<int32_t>& ids, const MediaTokens& media,
                                       const std::vector<int64_t>& rows) {
    const char* const mismatch = "the prompt and its images do not match";
    const bool wrapped = media.end >= 0;   // each pad before the end, after the start (Gemma 4's; Mistral's has none)
    std::vector<int32_t> out;
    size_t k = 0;
    for (size_t j = 0; j < ids.size(); ++j) {
        const int32_t t = ids[j];
        const bool pad = t == media.pad || t == media.video_pad;
        if (pad && (wrapped || (j > 0 && ids[j - 1] == media.start))) {
            if (k == rows.size()) throw RequestError(mismatch);
            if (wrapped && media.start >= 0) out.push_back(media.start);
            out.insert(out.end(), (size_t) rows[k++], t);
            if (wrapped) out.push_back(media.end);
        } else if (t == media.pad) {
            out.insert(out.end(), media.pad_text.begin(), media.pad_text.end());
        } else if (t == media.video_pad) {
            out.insert(out.end(), media.video_pad_text.begin(), media.video_pad_text.end());
        } else {
            out.push_back(t);
        }
    }
    if (k != rows.size()) throw RequestError(mismatch);
    return out;
}

}   // namespace lamina
