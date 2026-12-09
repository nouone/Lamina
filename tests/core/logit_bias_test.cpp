// tests/core/logit_bias_test.cpp - a request's logit_bias from its GEN line to the row the sampler adds: the bias key
// parsed strictly (program/sampling.hpp, parse_gen), refused where gen_fits refuses it (a token outside the
// vocabulary or given twice, every token banned), and BiasRow's device row: the request's biases at their tokens, -inf
// a ban, zeros elsewhere, the last request's tokens cleared for the next one, none for a request without a bias.  The
// row's part needs a GPU (without one it is skipped).
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/serve_io.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using lamina::program::BiasRow;
using lamina::program::GenRequest;
using lamina::program::TokenBias;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr int64_t kVocab = 16;
constexpr float kBan = -std::numeric_limits<float>::infinity();

/// The line after GEN, parsed and checked: "" or the ERR text
std::string gen(const std::string& line, GenRequest& r) {
    std::string bad = lamina::program::parse_gen(line.c_str(), false, r);
    return bad.empty() ? lamina::program::gen_fits(r, kVocab, 1024) : bad;
}

void parsing() {
    GenRequest r;
    const std::vector<TokenBias> want = {{3, 1.5f}, {7, kBan}, {0, -2.0f}};
    check(gen("8 temperature=0.5 bias=3:1.5,7:-inf,0:-2 1,2,3", r).empty() && r.smp.bias == want &&
              r.ids == std::vector<int32_t>{1, 2, 3} && r.smp.temperature == 0.5f,
          "bias=3:1.5,7:-inf,0:-2 taken in its order beside the other keys");
    check(gen("8 1,2,3", r).empty() && r.smp.bias.empty() && !r.smp.bias_bad, "no bias key: none");
    for (const char* bad : {"bias=", "bias=3", "bias=3:", "bias=:1", "bias=3:x", "bias=3:1,", "bias=-1:1", "bias=3:nan",
                            "bias=3:inf", "bias=3:1;4:2", "bias=99999999999:1"})
        check(!gen(std::string("8 ") + bad + " 1,2", r).empty(), std::string(bad) + ": refused");
    check(gen("8 bias=16:1 1", r) == "a logit_bias token is outside the vocabulary", "a token past the vocabulary");
    check(gen("8 bias=3:1,3:2 1", r) == "a logit_bias token is given twice", "a token given twice");
    std::string all = "8 bias=";
    for (int t = 0; t < kVocab; ++t) all += (t ? "," : "") + std::to_string(t) + ":-inf";
    check(gen(all + " 1", r) == "logit_bias bans every token", "every token banned");
    all.replace(all.rfind(":-inf"), 5, ":-99");
    check(gen(all + " 1", r).empty(), "every token but one banned: taken");
}

/// The device row as floats
std::vector<float> row_of(const float* row) {
    std::vector<float> h((size_t) kVocab);
    if (cudaMemcpy(h.data(), row, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
    return h;
}

/// Each token's value as `bias` gives it, zeros elsewhere
std::vector<float> dense(const std::vector<TokenBias>& bias) {
    std::vector<float> want((size_t) kVocab, 0.0f);
    for (const TokenBias& b : bias) want[(size_t) b.first] = b.second;
    return want;
}

void device_row() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        (void) cudaGetLastError();
        std::printf("  (no GPU: the device row not checked)\n");
        return;
    }
    BiasRow br;
    std::string err;
    static const float stale = 0.0f;
    const float* row = &stale;   // (set clears it)
    check(br.set({}, kVocab, row, err) && row == nullptr, "no bias: no row");
    const std::vector<TokenBias> first = {{2, 0.5f}, {9, kBan}, {15, -3.25f}};
    check(br.set(first, kVocab, row, err) && row != nullptr && row_of(row) == dense(first),
          "the first request's biases at their tokens, -inf a ban, zeros elsewhere");
    const std::vector<TokenBias> second = {{9, 1.0f}, {4, 2.0f}};
    const float* again = nullptr;
    check(br.set(second, kVocab, again, err) && again == row && row_of(again) == dense(second),
          "the next request's row: the first one's tokens cleared, its own written, in the same buffer");
    check(br.set({}, kVocab, again, err) && again == nullptr && row_of(row) == dense(second),
          "a request without a bias takes no row (the buffer kept)");
}

}   // namespace

int main() {
    std::printf("logit_bias: the GEN key\n");
    parsing();
    std::printf("logit_bias: the device row\n");
    device_row();
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
