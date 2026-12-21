// tests/core/saved_conversations_test.cpp - named conversations saved to disk by an engine that keeps its prompts'
// ends (whole_prompt, keep_ends: NemoChonk's cache): saved after an answer and at the end, back after a restart with
// the cells and the state they had, refused to another model, and gone once deleted. A fake engine; no model.
#include "lamina/core/prompt_cache.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace lamina::core;

namespace {

constexpr uint64_t kState = 64, kRow = 16;
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

/// Its cells and its state are functions of the tokens read, so a wrong one shows.
class Fake final : public SequenceCache {
public:
    Fake(const std::string& dir, const std::string& model) : SequenceCache(4, kState, 1u << 20, 0, 100) {
        whole_prompt = true;
        keep_ends = true;
        spill_dir = dir;
        spill_cap = 1u << 30;
        spill_fp = {model, SpillFingerprint::hash_text(model)};
        spill_open();
    }
    ~Fake() override { spill_stop(); }

    /// One request: the prompt read, then `answer`; the cells it continued from.
    int64_t request(const std::string& id, const std::vector<int64_t>& prompt, const std::vector<int64_t>& answer) {
        const int64_t n = (int64_t) prompt.size();
        set_identity(id, id, n);
        const int64_t reuse = begin(prompt, {}, 0, 0, nullptr, id);
        for (int64_t i = reuse; i < n; ++i) {
            step(prompt[(size_t) i]);
            set(i, &prompt[(size_t) i], 1);
            if (i + 1 == n / 2) checkpoint(i + 1);
        }
        if (n > reuse) checkpoint(n, nullptr, true);
        for (const int64_t t : answer) {
            step(t);
            append(0, t);
        }
        recapture_grown();
        return reuse;
    }
    /// A title's request, as NemoChonk's loop serves one: from an empty state, and nothing of it stays.
    void utility(const std::vector<int64_t>& prompt) {
        set_identity("", "", 0);
        begin({}, {});
        for (const int64_t t : prompt) step(t);
        drop(0);
    }
    /// The disk lists `n` conversations, once the writer has had the time.
    bool saves(size_t n) const {
        for (int i = 0; i < 500 && spill_conversations() != n; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return spill_conversations() == n;
    }
    /// The engine holds exactly what reading `tokens` from an empty state gives.
    bool holds(const std::vector<int64_t>& tokens) const {
        std::vector<uint64_t> want;
        uint64_t s = 0;
        for (const int64_t t : tokens) {
            s = s * 31 + (uint64_t) t;
            want.push_back(s);
        }
        return s == state && want.size() <= cells.size() && std::equal(want.begin(), want.end(), cells.begin());
    }

private:
    uint64_t state = 0;
    std::vector<uint64_t> cells;
    int64_t pos = 0;

    void step(int64_t t) {
        state = state * 31 + (uint64_t) t;
        cells.resize((size_t) pos);
        cells.push_back(state);
        ++pos;
    }
    bool state_save(int64_t, void* host, bool) override {
        std::memset(host, 0, kState);
        std::memcpy(host, &state, sizeof state);
        return true;
    }
    bool state_load(int64_t at, const void* host) override {
        std::memcpy(&state, host, sizeof state);
        pos = at;
        return true;
    }
    void state_zero() override {
        state = 0;
        pos = 0;
        cells.clear();
    }
    uint64_t kv_bytes(int64_t n) const override { return (uint64_t) n * kRow; }
    bool kv_copy(int64_t n, int64_t, uint8_t* host, bool to_host) override {
        if (!to_host) cells.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i)
            if (to_host) std::memcpy(host + i * (int64_t) kRow, &cells[(size_t) i], 8);
            else std::memcpy(&cells[(size_t) i], host + i * (int64_t) kRow, 8);
        return true;
    }
};

std::vector<int64_t> tokens(int64_t from, int64_t n) {
    std::vector<int64_t> v;
    for (int64_t i = 0; i < n; ++i) v.push_back(from + i * 7 % 101);
    return v;
}
std::vector<int64_t> operator+(std::vector<int64_t> a, const std::vector<int64_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

}   // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const auto dir = std::filesystem::temp_directory_path() / "lamina-saved-conversations-test";
    std::filesystem::remove_all(dir);
    const std::string where = dir.string();
    const auto a = tokens(1000, 600), a_said = tokens(1200, 50), more = tokens(1400, 40);
    const auto b = tokens(5000, 500), b_said = tokens(5200, 30);
    const auto a2 = a + a_said + more, b2 = b + b_said + more;
    const auto once = tokens(1600, 5);
    {
        Fake c(where, "model-1");
        check(c.request("chat-a", a, a_said) == 0, "a new conversation reads its whole prompt");
        check(c.saves(1), "it is on disk after its answer");
        check(c.request("chat-b", b, b_said) == 0, "so does the next one");
        check(c.saves(2), "a shorter one that follows it is on disk after its answer too");
        c.utility(b);
        check(c.request("chat-a", a2, once) >= 600, "back to the first: it goes on from RAM");
        check(c.holds(a2 + once), "with the cells and the state it had");
    }
    {
        Fake c(where, "model-1");
        check(c.spill_conversations() == 2, "a restart lists both conversations, each once");
        check(c.request("chat-a", a2 + once + more, once) >= (int64_t) a2.size(), "the first goes on from disk");
        check(c.restore_source() == 2, "(from the disk indeed)");
        check(c.holds(a2 + once + more + once), "with the cells and the state it had");
        check(c.request("chat-b", b2, once) >= 500, "so does the second");
        check(c.holds(b2 + once), "with the cells and the state it had");
        check(c.request("", tokens(8000, 900), once) == 0, "a request without an id reads its prompt");
    }
    {
        Fake c(where, "model-1");
        check(c.spill_conversations() == 2, "and is not saved, under its own name or another's");
        check(c.request("chat-b", b2 + once + more, {}) >= (int64_t) b2.size(), "the conversation before it is whole");
    }
    {
        Fake c(where, "model-1");
        const auto gone = c.delete_chat("chat-a");
        check(gone.disk >= 1, "a deletion takes the conversation from the disk");
        check(c.request("chat-c", a2, once) == 0, "and nothing continues from it");
    }
    {
        Fake c(where, "model-1");
        check(c.request("chat-b", b2 + once + more, once) >= (int64_t) b2.size(), "the others are still there");
    }
    {
        Fake c(where, "model-2");
        check(c.request("chat-b", b2 + once + more, once) == 0, "another model does not take them");
        check(c.holds(b2 + once + more + once), "and reads the prompt itself");
    }
    std::filesystem::remove_all(dir);
    std::printf("saved_conversations_test: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
