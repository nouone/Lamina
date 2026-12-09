#include "lamina/cache/provider.hpp"

namespace lamina::cache {
namespace {

bool take_through_newest_checkpoint(std::int64_t matched_cells, std::int64_t newest_checkpoint) {
    return matched_cells >= newest_checkpoint;
}

}   // namespace

ParkedTakePolicy select_parked_take_policy(std::string_view provider) noexcept {
    if (provider == "enhanced") return take_through_newest_checkpoint;
    return nullptr;
}

bool parse_storage_mode(std::string_view value, StorageMode& mode) noexcept {
    if (value.empty() || value == "auto") mode = StorageMode::automatic;
    else if (value == "ram") mode = StorageMode::ram;
    else if (value == "nvme") mode = StorageMode::nvme;
    else if (value == "hybrid") mode = StorageMode::hybrid;
    else return false;
    return true;
}

}   // namespace lamina::cache
