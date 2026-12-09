// tests/core/prompt_cache_poison_test.cpp - the prompt cache after non-finite logits (SequenceCache::poison,
// prompt_cache.hpp), on an engine stand-in of three sessions whose states are never saved: the poisoned session's
// conversation is forgotten at once, the others' at the next begin(), but for a session that decodes then, which
// keeps its conversation with its pictures and continues it whole (CPU only).
#include "lamina/core/prompt_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using lamina::core::ImgKey;
using lamina::core::SequenceCache;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr int kSessions = 3;
constexpr int kChain = 2;
constexpr uint64_t kCkptBytes = 4096;

// The cache of an engine whose checkpoints all fail and which parks nothing (no park budget): tokens alone
class Fake : public SequenceCache {
public:
    Fake() : SequenceCache(kChain, kCkptBytes, 0, 0, 0, kSessions) {}

protected:
    bool state_save(int64_t, void*, bool) override { return false; }
    bool state_load(int64_t, const void*) override { return false; }
    void state_zero() override {}
    uint64_t kv_bytes(int64_t cells) const override { return (uint64_t) cells; }
    bool kv_copy(int64_t, int64_t, uint8_t*, bool) override { return false; }
    void kv_settle() override {}
};

std::vector<int64_t> tokens(int64_t first, int64_t n) {
    std::vector<int64_t> t((size_t) n);
    for (int64_t i = 0; i < n; ++i) t[(size_t) i] = first + i;
    return t;
}

uint64_t decodes(int s) { return 1ull << s; }

}   // namespace

int main() {
    std::printf("prompt_cache_poison_test\n");
    Fake c;
    const std::vector<ImgKey> none, picture{{100, 0xC0FFEE}};
    // conversation A with a picture at cell 100, decoding in its session through what follows
    std::vector<int64_t> a = tokens(1, 1000);
    int sa = -1, sd = -1, sb = -1;
    check(c.begin(a, picture, 0, 0, &sa) == 0 && sa >= 0, "conversation A starts empty");
    c.set(0, a.data(), (int64_t) a.size());
    // conversation D, idle in another session
    std::vector<int64_t> d = tokens(20000, 400);
    c.begin(d, none, 0, decodes(sa), &sd);
    c.set(0, d.data(), (int64_t) d.size());
    c.touch(sd);
    // conversation B in the third, which takes non-finite logits
    const std::vector<int64_t> b = tokens(40000, 500);
    c.begin(b, none, 0, decodes(sa), &sb);
    c.set(0, b.data(), (int64_t) b.size());
    check(sa != sd && sd != sb && sb != sa, "three sessions");
    for (int64_t t = 5000; t < 5002; ++t) {   // A's decode steps meanwhile
        c.append(sa, t);
        a.push_back(t);
    }
    c.poison(sb);
    check(c.live_cells() == 0, "the poisoned session's conversation is forgotten at once");
    // the next request, while A still decodes: the rest is forgotten, but for A's conversation
    const std::vector<int64_t> e = tokens(60000, 300);
    int se = -1;
    check(c.begin(e, none, 0, decodes(sa), &se) == 0 && se != sa, "the next request starts empty beside A");
    c.set(0, e.data(), (int64_t) e.size());
    c.touch(se);
    c.touch(sa);   // A's answer ends
    d.push_back(20400);
    int s = -1;
    check(c.begin(d, none, 0, 0, &s) == 0, "the idle conversation D was forgotten: its next request reads it all");
    a.push_back(7000);
    check(c.begin(a, picture, 0, 0, &s) == 1002 && s == sa,
          "A, which decoded meanwhile, continues whole, its picture kept: 1,002 cells");
    std::printf(g_fail == 0 ? "all ok\n" : "%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
