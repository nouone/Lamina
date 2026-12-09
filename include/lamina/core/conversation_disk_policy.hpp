#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace lamina::core {

class ConversationSpill;
class SpillWriter;
struct Seq;

// Admission decisions for the disk tier. PromptCache owns capture and restore on the engine thread.
class ConversationDiskPolicy {
public:
    enum class WriteDecision { already_saved, skip, refuse, write };

    // Resolve the configured mode and apply its RAM park and preload overrides.
    // An empty mode selects the legacy spill-on-eviction behavior.
    const char* configure(std::string_view mode, bool disk_configured, std::optional<uint64_t> write_mib,
                          int64_t& park_mib, bool& prewarm);
    bool disk_enabled() const { return mode_ != Mode::RamOnly; }
    /// The configured mode as the Monitor names it: "ram-only", "disk-first", "hybrid", "automatic",
    /// or "" for the legacy spill-on-eviction policy (the card then shows no mode pill).
    const char* mode_name() const;
    bool spill_on_park_refusal() const;
    uint64_t write_budget() const { return write_budget_; }

    int64_t park_headroom(int64_t spare) const;
    static bool fits_in_ram(uint64_t bytes, int64_t spare);
    bool admit_live_spill(ConversationSpill& spill, const SpillWriter* writer, int64_t tokens,
                          uint64_t bytes, uint64_t staging_bytes, int64_t spare) const;
    WriteDecision admit_parked_spill(ConversationSpill& spill, const SpillWriter& writer,
                                     const Seq& seq, uint64_t checkpoint_bytes, int64_t spare) const;
    static bool admit_restore(const ConversationSpill& spill, uint64_t serial,
                               uint64_t checkpoint_bytes, int64_t spare);

private:
    enum class Mode { Legacy, RamOnly, DiskFirst, Hybrid, Automatic };
    Mode mode_ = Mode::Legacy;
    uint64_t write_budget_ = 0;
};

}  // namespace lamina::core
