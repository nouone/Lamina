// split_stages_test - the stages a --prompt-split takes (PromptSplit::stages_problem): one or two, in the layers'
// order, each starting past the PLE block's layer, which the main GPU's prompt path runs, and before the model's last;
// a file whose ple.layers names a later layer moves the first layer a stage may start at.
#include "lamina/prefill/split.hpp"

#include <cstdio>
#include <initializer_list>
#include <vector>

using lamina::prefill::PromptSplit;

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%s: %s\n", name, ok ? "ok" : "FAIL");
        failed += !ok;
    };
    lamina::core::ModelGeometry g;   // Flash-Next's: 48 layers, the PLE block at layer 1
    auto takes = [&](std::initializer_list<int64_t> firsts) {
        std::vector<PromptSplit::Stage> stages;
        for (const int64_t f : firsts) {
            PromptSplit::Stage s;
            s.first = f;
            stages.push_back(s);
        }
        return PromptSplit::stages_problem(stages, g).empty();
    };
    check(takes({2}) && takes({26}) && takes({47}) && takes({17, 35}), "layers 2..47, two stages in order");
    check(!takes({0}) && !takes({1}), "a stage at or before the PLE block's layer refused");
    check(!takes({48}) && !takes({17, 48}), "a stage at the model's end refused");
    check(!takes({35, 17}) && !takes({17, 17}), "stages out of order refused");
    check(!takes({}) && !takes({10, 20, 30}), "one or two stages");
    g.ple_layer = 5;
    check(!takes({2}) && !takes({5}) && !takes({4, 26}), "a later PLE layer: a stage at or before it refused");
    check(takes({6}) && takes({6, 26}), "a later PLE layer: a stage past it taken");
    std::printf(failed ? "FAIL\n" : "PASS\n");
    return failed ? 1 : 0;
}
