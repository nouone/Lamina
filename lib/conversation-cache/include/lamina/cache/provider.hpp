#pragma once

#include <cstdint>
#include <string_view>

namespace lamina::cache {

using ParkedTakePolicy = bool (*)(std::int64_t matched_cells, std::int64_t newest_checkpoint);

// A null policy leaves selection to the caller's native provider.
ParkedTakePolicy select_parked_take_policy(std::string_view provider) noexcept;

enum class StorageMode { automatic, ram, nvme, hybrid };

// False for an unrecognized value. The returned mode is unchanged on failure.
bool parse_storage_mode(std::string_view value, StorageMode& mode) noexcept;

constexpr bool allows_disk(StorageMode mode) noexcept { return mode != StorageMode::ram; }
constexpr bool requires_disk(StorageMode mode) noexcept {
    return mode == StorageMode::nvme || mode == StorageMode::hybrid;
}
constexpr std::uint64_t parked_ram_budget(StorageMode mode, std::uint64_t configured) noexcept {
    return mode == StorageMode::nvme ? 0 : configured;
}

}   // namespace lamina::cache
