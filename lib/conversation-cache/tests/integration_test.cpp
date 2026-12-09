#include "lamina/cache/provider.hpp"
#include "lamina/core/conversation_cache.hpp"

int main() {
    using namespace lamina::core;

    const auto enhanced = lamina::cache::select_parked_take_policy("enhanced");
    std::vector<Seq> live(1), parked(1);
    parked[0].tokens = {10, 20, 30, 40};
    parked[0].ckpts = {{2}, {4}};
    parked[0].tag = 7;

    const std::vector<int64_t> branch = {10, 20, 50};
    const auto native = choose_start(live, 0, parked, branch, {}, 7, false);
    if (native.kind != Start::kTake || native.cells != 2) return 1;

    const auto borrowed = choose_start(live, 0, parked, branch, {}, 7, false, 0, enhanced);
    if (borrowed.kind != Start::kBorrowParked || borrowed.cells != 2) return 2;

    const std::vector<int64_t> continuation = {10, 20, 30, 40, 50};
    const auto taken = choose_start(live, 0, parked, continuation, {}, 7, false, 0, enhanced);
    if (taken.kind != Start::kTake || taken.cells != 4) return 3;

    const auto wrong_tag = choose_start(live, 0, parked, continuation, {}, 8, false, 0, enhanced);
    if (wrong_tag.kind != Start::kFresh) return 4;

    parked[0].imgs = {{1, 100}};
    const auto wrong_image = choose_start(live, 0, parked, continuation, {{1, 200}}, 7, false, 0, enhanced);
    if (wrong_image.kind != Start::kFresh) return 5;

    parked[0].disk_bytes = 4096;
    const auto disk = choose_start(live, 0, parked, branch, {{1, 100}}, 7, false, 0, enhanced);
    if (disk.kind != Start::kBorrowParked || disk.cells != 2) return 6;
    return 0;
}
