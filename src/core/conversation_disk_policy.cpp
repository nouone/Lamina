#include "lamina/core/conversation_disk_policy.hpp"
#include "lamina/core/conversation_spill.hpp"

#include <algorithm>
#include <limits>

namespace lamina::core {

const char* ConversationDiskPolicy::configure(std::string_view mode, bool disk_configured,
                                              std::optional<uint64_t> write_mib,
                                              int64_t& park_mib, bool& prewarm) {
    if (mode.empty()) mode_ = Mode::Legacy;
    else if (mode == "ram-only") mode_ = Mode::RamOnly;
    else if (mode == "disk-first") mode_ = Mode::DiskFirst;
    else if (mode == "hybrid") mode_ = Mode::Hybrid;
    else if (mode == "automatic") mode_ = Mode::Automatic;
    else return "--conversation-cache-mode must be ram-only, disk-first, hybrid, or automatic";

    if (spill_on_park_refusal() && !disk_configured)
        return "disk cache mode needs a disk directory and a positive disk budget";

    if (mode_ == Mode::DiskFirst) {
        park_mib = 0;
        prewarm = false;
    }
    const uint64_t mib = write_mib.value_or(spill_on_park_refusal() ? 8192 : 0);
    write_budget_ = std::min<uint64_t>(mib, UINT64_MAX >> 20) << 20;
    return nullptr;
}

const char* ConversationDiskPolicy::mode_name() const {
    switch (mode_) {
        case Mode::RamOnly: return "ram-only";
        case Mode::DiskFirst: return "disk-first";
        case Mode::Hybrid: return "hybrid";
        case Mode::Automatic: return "automatic";
        case Mode::Legacy: break;
    }
    return "";
}

bool ConversationDiskPolicy::spill_on_park_refusal() const {
    return mode_ == Mode::DiskFirst || mode_ == Mode::Hybrid || mode_ == Mode::Automatic;
}

int64_t ConversationDiskPolicy::park_headroom(int64_t spare) const {
    if (mode_ != Mode::Automatic || spare == ConversationCache::kNoRamLimit) return spare;
    constexpr int64_t slack = 512ll << 20;
    return std::max(spare, std::numeric_limits<int64_t>::min() + slack) - slack;
}

bool ConversationDiskPolicy::fits_in_ram(uint64_t bytes, int64_t spare) {
    return spare == ConversationCache::kNoRamLimit || (spare >= 0 && bytes <= (uint64_t) spare);
}

bool ConversationDiskPolicy::admit_live_spill(ConversationSpill& spill, const SpillWriter* writer,
                                              int64_t tokens, uint64_t bytes, uint64_t staging_bytes,
                                              int64_t spare) const {
    return spill_on_park_refusal() && writer && bytes <= spill.cap() &&
           spill.cost().worth(tokens, bytes) && writer->can_accept(bytes) && fits_in_ram(staging_bytes, spare);
}

ConversationDiskPolicy::WriteDecision ConversationDiskPolicy::admit_parked_spill(
    ConversationSpill& spill, const SpillWriter& writer, const Seq& seq,
    uint64_t checkpoint_bytes, int64_t spare) const {
    if (spill.has_snapshot(seq)) return WriteDecision::already_saved;
    const uint64_t bytes = seq.kv_bytes + checkpoint_bytes + seq.tokens.size() * sizeof(int64_t);
    if (!writer.can_accept(bytes) || !fits_in_ram(checkpoint_bytes, spare) || bytes > spill.cap())
        return WriteDecision::refuse;
    return spill.cost().worth((int64_t) seq.tokens.size(), bytes) ? WriteDecision::write : WriteDecision::skip;
}

bool ConversationDiskPolicy::admit_restore(const ConversationSpill& spill, uint64_t serial,
                                           uint64_t checkpoint_bytes, int64_t spare) {
    const uint64_t needed = spill.restore_bytes(serial, checkpoint_bytes);
    return needed && fits_in_ram(needed, spare);
}

}  // namespace lamina::core
