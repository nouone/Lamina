// tests/server/effort_end_config_test.cpp - the config's "effort_position" reaching the engine (config.cpp's
// effort_end_args) on a synthetic vocabulary (CPU only, no model).  Inkling 2's block form takes its own flag, which
// puts the read's checkpoint at the trailing effort turn's start; a Qwen-form template takes --tail-role-token with
// the id its own "system" token has; "start" (the default) passes nothing, so the engine keeps the effort in the
// first system turn.  The block branch is the one that used to fall through to the "system is one token" test and
// quietly leave Mini at "start".
#include "config.hpp"
#include "tokenizer.hpp"

#include "../core/gguf_fixture.hpp"

#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(const std::string& what, const std::optional<std::vector<std::string>>& got,
            const std::vector<std::string>& want) {
    const bool same = got && *got == want;
    if (same) return;
    std::string g = got ? "" : "(none)";
    if (got)
        for (const std::string& x : *got) g += x + " ";
    std::string w;
    for (const std::string& x : want) w += x + " ";
    std::printf("FAIL   %s: engine args [%s], expected [%s]\n", what.c_str(), g.c_str(), w.c_str());
    ++failures;
}

/// "start" (the default) gives the engine nothing extra: no flag at all, not an empty list
void expect_nothing(const std::string& what, const std::optional<std::vector<std::string>>& got) {
    if (!got) return;
    std::string g;
    for (const std::string& x : *got) g += x + " ";
    std::printf("FAIL   %s: engine args [%s], expected none\n", what.c_str(), g.c_str());
    ++failures;
}

/// a vocabulary of the 256 byte tokens plus the words the two branches look up ("ab" is the one merge's result,
/// which the fixture requires to be in the vocabulary)
std::vector<std::string> vocab() {
    std::vector<std::string> tokens;
    for (uint32_t b = 0, n = 0; b < 256; ++b) {
        const bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        const uint32_t c = direct ? b : 256 + n++;
        tokens.push_back(c < 0x80 ? std::string(1, (char) c)
                                  : std::string{(char) (0xC0 | (c >> 6)), (char) (0x80 | (c & 0x3F))});
    }
    tokens.push_back("ab");
    tokens.push_back("system");
    return tokens;
}

std::unique_ptr<lamina::Tokenizer> tokenizer_for(const std::string& pre, const std::string& chat_template) {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / ("lamina_effort_end_config_test_" + pre + ".gguf");
    fixture::write(path,
                   {fixture::str("tokenizer.ggml.model", "gpt2"), fixture::str("tokenizer.ggml.pre", pre),
                    fixture::str("tokenizer.chat_template", chat_template),
                    fixture::strs("tokenizer.ggml.tokens", vocab()), fixture::strs("tokenizer.ggml.merges", {"a b"})},
                   {});
    auto tok = lamina::Tokenizer::from_gguf(path.string());
    std::filesystem::remove(path);
    return tok;
}

const char* const kBlockTemplate =   // a block form: the tags ChatForm reads a form from
    "<|message_system|><|content_text|>{{ messages[-1].content }}<|end_message|>"
    "<|message_model|><|content_thinking|><|end_message|>";
const char* const kQwenTemplate =   // Qwen's form: im_start turns, no block tags
    "<|im_start|>system\n{{ messages[-1].content }}<|im_end|>\n<|im_start|>assistant\n";

}   // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("effort_end_config_test\n");
    try {
        const lamina::json end = {{"effort_position", "end"}};

        // ---- Inkling 2's native form: its own flag, no role token to look up
        const auto tok = tokenizer_for("inkling2", kBlockTemplate);
        expect("the block form is read as a block form", tok->form.blocks() ? std::vector<std::string>{"ok"}
                                                                            : std::vector<std::string>{},
               {"ok"});
        expect("a block form's own flag", lamina::effort_end_args(end, *tok), {"--effort-position", "end"});
        expect_nothing("a block form at start takes nothing", lamina::effort_end_args(lamina::json::object(), *tok));

        // ---- Qwen's form: --tail-role-token with the id its "system" has
        const auto tq = tokenizer_for("qwen4", kQwenTemplate);
        const std::vector<int32_t> sys = tq->encode("system", true);
        expect("system is one token here", sys.size() == 1 ? std::vector<std::string>{"ok"}
                                                           : std::vector<std::string>{},
               {"ok"});
        expect("Qwen's form takes the tail role token", lamina::effort_end_args(end, *tq),
               {"--tail-role-token", std::to_string(sys.empty() ? -1 : sys[0])});
        expect_nothing("Qwen's form at start takes nothing", lamina::effort_end_args(lamina::json::object(), *tq));
    } catch (const std::exception& e) {
        std::printf("FAIL   threw: %s\n", e.what());
        return 1;
    }

    if (failures) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
