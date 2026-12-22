// src/server/dialect.hpp - the chat forms of a template that are not Qwen's: Hy4-flash's, Inkling 2's, Gemma 4's and
// Mistral's (below), and ChatForm, the one a template makes, which the server asks for whatever it writes or reads in
// the model's form.
// Hy4-flash's tags carry the template's suffix (HYTK, ":6124c78e"): reasoning in <think:..>; calls as
// <tool_calls:..><tool_call:..>NAME<arg_key:..>K</arg_key:..><arg_value:..>V</arg_value:..></tool_call:..>
// </tool_calls:..>; reasoning_effort no_think / low / high / max.  They are translated to Qwen's forms (<think>,
// <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>), which the output parser,
// the template's probes and the request flow read, and the server's own Qwen-form text (a forced call's opening, the
// close of thinking) back to Hy4's for a prompt.
#pragma once

#include "json.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lamina {

struct Hy4Tags {
    std::string think_open, think_close, calls_open, calls_close, call_open, call_close, key_open, key_close, val_open,
        val_close;
    std::string image_start, image_pad, image_end;   // a picture:
                                                     // <｜hy_image▁start｜><｜hy_image▁pad｜><｜hy_image▁end｜>
    std::string video_start, video_pad, video_end;   // a video: <｜hy_video▁start｜>, its frames, <｜hy_video▁end｜>
    /// a Hy4-flash template's tags (from its HYTK), or nullopt for another template
    static std::optional<Hy4Tags> from_template(std::string_view source);
};

/// Hy4's tags -> Qwen's.  `piece`: a token's text, translated when it is a whole tag (the tags are special tokens);
/// `text`: every tag in a rendered text.  A call's name is closed by the tag after it.
class TagTranslator {
public:
    explicit TagTranslator(Hy4Tags t) : t_(std::move(t)) {}
    std::string piece(std::string_view s);
    std::string text(std::string_view s);

private:
    std::optional<std::string> tag(std::string_view s);
    Hy4Tags t_;
    bool name_ = false;   // a call's name opened and not closed yet
};

/// the server's Qwen-form text for a prompt (the close of thinking, a forced call's opening) in Hy4's tags
std::string qwen_to_hy4(std::string_view s, const Hy4Tags& t);
/// a request's template kwargs (Qwen's: enable_thinking false, reasoning_effort low / medium / high / xhigh) as Hy4's
/// reasoning_effort (no_think / low / high; Hy4's own values pass)
json hy4_kwargs(const json& kwargs);

/// Inkling 2's chat form.  A reply is blocks between special tokens: <|message_model|>[NAME] then
/// <|content_thinking|>, <|content_text|> or <|content_invoke_tool_json|>, the block's text, <|end_message|>; a
/// call's text is the JSON {"name": NAME, "args": {...}}, its NAME in the header too.  The prompt has no generation
/// prompt: the reply opens its own first block.  BlockParser (frontend.hpp) reads such a reply, from the tags as
/// control characters that no text of the model's holds (block_piece); the server's own Qwen-form text is written
/// back as tags for a prompt (qwen_to_blocks).
struct BlockTags {
    std::string model = "<|message_model|>", think = "<|content_thinking|>", text = "<|content_text|>",
                call = "<|content_invoke_tool_json|>", end = "<|end_message|>", image = "<|content_image|>";
    std::string image_pad;   ///< the marker the template writes after `image` for a picture's rows ("": none)
    /// a template of this form's tags, or nullopt for another template
    static std::optional<BlockTags> from_template(std::string_view source);
};
/// the tags as BlockParser reads them
inline constexpr char kBlkModel = '\x1c', kBlkThink = '\x1d', kBlkText = '\x1e', kBlkCall = '\x1f', kBlkEnd = '\x1a';
inline bool is_block_control(char c) {
    return c == kBlkModel || c == kBlkThink || c == kBlkText || c == kBlkCall || c == kBlkEnd;
}
/// a token's text for BlockParser: a whole tag (the tags are special tokens) as its control character, any other
/// text without those characters
std::string block_piece(std::string_view piece, const BlockTags& t);
/// every tag in `text` as its control character (the server's own text fed to the parser as the model's)
std::string blocks_control(std::string_view text, const BlockTags& t);
/// the server's Qwen-form text (the close of thinking, the wrap-up before it, a forced call's opening
/// "<tool_call>\n<function=NAME>\n") as this form's tags, for a prompt; `in_block`: the reply has a block open, which
/// a close of thinking or a call's opening ends first
std::string qwen_to_blocks(std::string_view s, const BlockTags& t, bool in_block);
/// a request's template kwargs (Qwen's: enable_thinking false, reasoning_effort low / medium / high / xhigh) as
/// Inkling 2's reasoning_effort (none / low / medium / high, the template's default)
json block_kwargs(const json& kwargs);

/// Gemma 4's chat form (a template holding "<|tool_call>call:"): reasoning in <|channel>thought\n...<channel|>, a call
/// <|tool_call>call:NAME{KEY:VALUE,...}<tool_call|> in its own value language (strings between <|"|> quotes, bare keys,
/// JSON's numbers, booleans and null), a calling turn ended by <|tool_response>.  Gemma4Translator reads a reply's text
/// as Qwen's forms: a top-level argument as a <parameter=KEY>, its string raw, a nested value as JSON; a call ends a
/// thought left open (the template closes it before calls); a thought channel after the answer began is dropped
/// (Qwen's form has no reasoning after it), as is a channel other than a thought's.  Where the reply starts (start_of)
/// is what the prompt's end says: inside a thought, at a call's first key (a forced call), or, thinking, before a
/// thought the model may open (else its reasoning is empty).
class Gemma4Translator {
public:
    enum class Start { kText, kMayOpen, kThought, kCallKey };
    /// where a reply starts after a prompt ending in `prompt_end` (its last tokens' text)
    static Start start_of(std::string_view prompt_end, bool thinking);
    explicit Gemma4Translator(Start start = Start::kText);
    /// text (a token's, or a whole render's) with Gemma's tags and language as Qwen's forms
    std::string text(std::string_view s);

private:
    enum class St {
        kText,
        kMayOpen,
        kChanHead,
        kThought,
        kDropChan,
        kCallHead,
        kKey,
        kValue,
        kStr,
        kScalar,
        kNested,
        kAfterValue,
        kCallEnd
    };
    // a whole tag, by the state it arrives in
    void tag(std::string_view t, std::string& out);
    void text_tag(std::string_view t, std::string& out);
    void chan_head_tag(std::string_view t, std::string& out);
    void thought_tag(std::string_view t, std::string& out);
    void call_tag(std::string_view t, std::string& out);
    void nested_tag(std::string_view t, std::string& out);
    // a character of other text, by the state it arrives in
    void ch(char c, std::string& out);
    void chan_head(char c, std::string& out);
    void key(char c, std::string& out);
    void key_quote_tag();
    void value_start(char c, std::string& out);
    void scalar(char c, std::string& out);
    bool close_value(char c, std::string& out);
    void nested(char c, std::string& out);
    // the steps they share
    void no_thought(std::string& out);
    void open_channel(bool first);
    void channel_as_text(std::string& out);
    void open_call(std::string& out);
    void open_nested(char c, std::string& out);
    void end_call(std::string& out, bool in_param);
    St st_;
    bool swallow_ = false;   // the channel opening is the reply's first: the parser reads reasoning already
    std::string buf_;        // a channel's name, a call's head, a key
    std::string stack_;      // the nested containers open, '{' or '['
    // a nested dict's key read (inside its quotes; quoted: its text as it is), a nested string open
    bool nkey_ = false, key_quote_ = false, key_quoted_ = false, nstr_ = false;
};
/// the server's Qwen-form text for a prompt (the close of thinking, a forced call's opening) in Gemma 4's form
std::string qwen_to_gemma4(std::string_view s);
/// a request's template kwargs as Gemma 4's template takes them: enable_thinking, on unless turned off (its effort
/// levels all think)
json gemma4_kwargs(const json& kwargs);

/// Mistral's chat form (a template writing "[TOOL_CALLS]" and "[ARGS]": Mistral 5 Nano's): reasoning in
/// [THINK]...[/THINK], a call [TOOL_CALLS]NAME[ARGS]{its arguments' JSON}, the calls one after another. Every effort
/// level thinks, the model opening its thought itself. MistralTranslator reads a reply's text as Qwen's forms: a
/// top-level argument as a <parameter=KEY>, its string unescaped, another value as its JSON; a call ends a thought
/// left open; a thought after the answer began is dropped (Qwen's form has no reasoning after it). Where the reply
/// starts (start_of) is what the prompt's end says: at a forced call's arguments, inside a thought, or before a thought
/// the model may open (else its reasoning is empty).
class MistralTranslator {
public:
    enum class Start { kText, kMayOpen, kThought, kArgs };
    /// where a reply starts after a prompt ending in `prompt_end` (its last tokens' text)
    static Start start_of(std::string_view prompt_end, bool thinking);
    explicit MistralTranslator(Start start = Start::kText);
    /// text (a token's, or a whole render's) with Mistral's tags and JSON arguments as Qwen's forms
    std::string text(std::string_view s);

private:
    enum class St { kText, kMayOpen, kThought, kDropThought, kName, kArgs, kKey, kColon, kValue, kStr, kRaw, kAfter };
    void tag(std::string_view t, std::string& out);
    void ch(char c, std::string& out);
    void open_call();
    void close_call(std::string& out);
    bool string_char(char c, std::string& to);
    void raw(char c, std::string& out);
    void after(char c, std::string& out);
    St st_;
    bool in_key_ = false;    // the string read is a key's (into buf_), not a value's
    bool esc_ = false;       // a string's backslash read
    std::string hex_;        // a \u escape's digits so far ("" outside one)
    uint32_t high_ = 0;      // a surrogate pair's first half
    std::string buf_;        // a call's name, a key
    int depth_ = 0;          // a nested value's brackets open
    bool raw_str_ = false;   // a nested value's string open
};
/// the server's Qwen-form text for a prompt (the close of thinking, a forced call's opening) in Mistral's form
std::string qwen_to_mistral(std::string_view s);
/// a request's template kwargs (Qwen's levels) as Mistral's reasoning_effort: low (thinking off too), high (medium and
/// high), max (xhigh); its own values pass
json mistral_kwargs(const json& kwargs);

/// Muse's chat form (a template writing "<atem:function_calls>" and "<|start|>assistant": Muse Glimmer's): a reply is
/// messages, each to a recipient: "<|start|>assistant to=self<|message|>" reasoning, "to=user" or "to=commentary" text,
/// "to=NAME" a call, each ended by <|eom|>, the reply by <|eot|>. The prompt ends after "<|start|>assistant" (the
/// reply's first recipient is the model's), without thinking after its "to=user<|message|>". Reasoning, text and calls
/// come in any order, so a parser of its own reads them (make_output_parser of a form), its tags the block form's
/// control characters: kBlkModel a message's start, kBlkText its text's, kBlkEnd its end.
/// A call's text (<atem:invoke name="NAME"> and its <atem:parameter name="KEY">VALUE</atem:parameter>s, a value as it
/// is, unescaped) becomes Qwen's by MuseCall, a piece at a time.
class MuseCall {
public:
    /// the text so far as Qwen's form
    std::string text(std::string_view s);
    /// the message's end: what is held or open, closed
    std::string end();
    bool any() const { return any_; }   ///< an invoke has opened

private:
    enum class St { kOutside, kCall, kValue };
    bool step(std::string& out);
    St st_ = St::kOutside;
    bool any_ = false;
    std::string buf_;
};
/// a rendered Muse text with its reasoning and calls as Qwen's forms
std::string muse_to_qwen(std::string_view s);
/// the server's Qwen-form text for a prompt (the close of thinking, a forced call's opening) in Muse's form;
/// `in_block`: a message is open, which that text ends first
std::string qwen_to_muse(std::string_view s, bool in_block);
/// `s` with Muse's tags as the control characters its parser reads
std::string muse_control(std::string_view s);

/// The chat form a template's tags make: Qwen's (the server's own form, its tags as text), Hy4-flash's (Hy4Tags,
/// translated to Qwen's and back), Gemma 4's (Gemma4Translator's), Mistral's (MistralTranslator's) or a block form
/// (BlockTags, BlockParser's). Whatever the server writes into a prompt or reads from a reply in the model's form goes
/// through it. Read once with the template (Tokenizer); a Qwen form's flavor and effort levels by renders of it.
class ChatForm {
    enum class Kind { kQwen, kHy4, kBlocks, kGemma4, kMistral, kMuse };

public:
    /// a template's form: Hy4-flash's tags, else a block form's, else Gemma 4's, else Qwen's (its flavor, the levels
    /// its template refuses)
    static ChatForm of_template(std::string_view source);
    const BlockTags* blocks() const { return kind_ == Kind::kBlocks ? &blocks_ : nullptr; }
    bool gemma4() const { return kind_ == Kind::kGemma4; }
    bool mistral() const { return kind_ == Kind::kMistral; }
    bool muse() const { return kind_ == Kind::kMuse; }
    /// a rendered prompt as this form's model takes it with these kwargs: Muse's without thinking opens the answer
    /// (its own template has no such mode), any other as it is
    std::string prompt(std::string text, const json& kwargs) const;
    /// the special tokens' texts llama.cpp gives every template that this form's template writes (Gemma 4's
    /// bos_token, Mistral's bos_token and eos_token), as template variables; a form's template that writes them reads
    /// its tools in OpenAI's shape too, as llama.cpp gives them
    json template_tokens() const;
    bool qwen() const { return kind_ == Kind::kQwen; }
    /// the texts of the tokens a reply ends with (besides the file's end ids)
    std::vector<std::string_view> stop_texts() const;
    /// Qwen's form in its compact flavor (Qwen4's): "<think>" + the reasoning + "</think>" + the answer, no line breaks
    /// around the tags (Qwen3.5's: "<think>\n" ... "\n</think>\n\n"); its template's generation prompt with thinking
    /// off ends "<think></think>", as llama.cpp's qwen3-coder parser probes it
    bool compact_think() const { return compact_; }
    /// the server's own Qwen-form text (the close of thinking, a forced call's opening) in this form, for a prompt;
    /// `in_block`: the reply has a block open (a block form's), which that text ends first; the compact flavor's close
    /// of thinking is "</think>" alone
    std::string to_model(std::string_view text, bool in_block) const;
    /// that text as the output parser reads a reply's (a block form's tags as its control characters)
    std::string to_parser(std::string_view text) const;
    /// a model's text with Hy4's tags as Qwen's forms (another form's as it is): what the stop markers' check reads
    std::string qwen_text(std::string_view text) const;
    /// a request's template kwargs (Qwen's levels) as this template takes them: Hy4's and a block form's own efforts;
    /// in Qwen's form a level the template refuses is the next one up it takes, else the next one down (Qwen4's
    /// medium is its high)
    json kwargs(const json& kwargs) const;
    /// the tags a prompt's pictures and video groups are written with: a picture's start and its rows' pad, a group's
    /// pad ("": the template has no place for it), a picture's end. Without an end the template writes the start
    /// before the pad, the rows following it; with one (Gemma 4's) the pad alone, the rows going between the start
    /// and the end in its place, as mtmd puts them.
    struct MediaTags {
        std::string image_start, image_pad, video_pad, image_end;
    };
    MediaTags media_tags() const;
    /// a video's marker as the template writes it, and what takes its place: its frame groups' text, each its time
    /// and its pad, in this form's processor's way
    std::string video_marker() const;
    std::string video_text(int groups, const std::vector<double>& times) const;
    /// whether a prompt that ends in this token's text thinks, where the form's last tag says (Hy4's, Gemma 4's
    /// closed thought or tool response; Mistral's but after a closed thought); nullopt: as Qwen's form reads it (the
    /// prompt's end and the kwargs)
    std::optional<bool> thinks_after(std::string_view last_piece) const;

    /// a reply's tokens' texts as the output parser reads them: Hy4's and Gemma 4's as Qwen's forms, a block form's
    /// tags as its control characters, Qwen's as they are. One a reply (the translations keep their state across
    /// pieces); `prompt_end` (the prompt's last tokens' text) and `thinking`: where Gemma 4's reply starts; `native`:
    /// Mistral's tags as they are, for the parser that reads them (make_output_parser of a form)
    class Pieces {
    public:
        explicit Pieces(const ChatForm& form, std::string_view prompt_end = {}, bool thinking = false,
                        bool native = false);
        std::string piece(std::string_view s);

    private:
        Kind kind_;
        const BlockTags* blocks_;
        std::optional<TagTranslator> hy4_;
        std::optional<Gemma4Translator> gemma4_;
        std::optional<MistralTranslator> mistral_;
    };

private:
    Kind kind_ = Kind::kQwen;
    Hy4Tags hy4_;                        ///< Hy4-flash's form's tags
    BlockTags blocks_;                   ///< a block form's tags
    bool compact_ = false;               ///< Qwen's form in its compact flavor
    std::vector<std::string> refused_;   ///< Qwen's effort levels the template refuses (Qwen4's: medium)
};

/// a prompt's media tokens: ChatForm::MediaTags' tags as their ids (-1: the form has none), a pad's text as plain
/// text's ids (a message's literal pad)
struct MediaTokens {
    int32_t start = -1, pad = -1, video_pad = -1, end = -1;
    std::vector<int32_t> pad_text, video_pad_text;
};
/// The prompt's ids with each medium's pad (one a picture or a video group) as its rows (`rows`: their counts, in
/// prompt order), the pad repeated a row, before the end where the form has an end (after the start where it has one).
/// Only the pads the template and ChatForm::video_text write are media (right after the start, or every pad of a form
/// with an end); another one, a message's text, becomes its text. RequestError where the pads and the rows do not
/// match.
std::vector<int32_t> expand_media_pads(const std::vector<int32_t>& ids, const MediaTokens& media,
                                       const std::vector<int64_t>& rows);

}   // namespace lamina
