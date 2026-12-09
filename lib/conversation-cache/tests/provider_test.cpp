#include "lamina/cache/provider.hpp"

int main() {
    using lamina::cache::select_parked_take_policy;
    if (select_parked_take_policy("") || select_parked_take_policy("native") || select_parked_take_policy("unknown"))
        return 1;

    const auto take = select_parked_take_policy("enhanced");
    if (!take || take(4, 5) || !take(5, 5) || !take(6, 5)) return 2;

    using lamina::cache::parse_storage_mode;
    using lamina::cache::StorageMode;
    auto mode = StorageMode::automatic;
    if (!parse_storage_mode("nvme", mode) || mode != StorageMode::nvme) return 3;
    if (parse_storage_mode("unknown", mode) || mode != StorageMode::nvme) return 4;
    if (!parse_storage_mode("ram", mode) || mode != StorageMode::ram) return 5;
    if (!parse_storage_mode("hybrid", mode) || mode != StorageMode::hybrid) return 6;
    if (!parse_storage_mode("", mode) || mode != StorageMode::automatic) return 7;
    using namespace lamina::cache;
    if (allows_disk(StorageMode::ram) || requires_disk(StorageMode::ram) ||
        parked_ram_budget(StorageMode::ram, 4096) != 4096)
        return 8;
    if (!allows_disk(StorageMode::nvme) || !requires_disk(StorageMode::nvme) ||
        parked_ram_budget(StorageMode::nvme, 4096) != 0)
        return 9;
    if (!allows_disk(StorageMode::hybrid) || !requires_disk(StorageMode::hybrid) ||
        parked_ram_budget(StorageMode::hybrid, 4096) != 4096)
        return 10;
    if (!allows_disk(StorageMode::automatic) || requires_disk(StorageMode::automatic) ||
        parked_ram_budget(StorageMode::automatic, 4096) != 4096)
        return 11;
    return 0;
}
