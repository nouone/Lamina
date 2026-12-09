// include/lamina/core/cache_options.hpp - the prompt cache's options under --serve (prompt_cache.hpp), for the code
// that parses or passes them on without the cache itself.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace lamina::core {

/// The prompt cache's options under --serve, every path's flags and defaults
struct CacheOptions {
    int chain = 16;                   ///< --prompt-cache: checkpoints a conversation keeps (0: off)
    int64_t every = 16384;            ///< --prompt-cache-every: a long prompt's checkpoints, in cells
    int64_t park_mib = 16384;         ///< --conversation-cache-mib: the parked conversations' RAM
    int64_t park_slots = 0;           ///< --conversation-cache-slots: their number at most (0: no limit)
    int64_t min_tokens = 1024;        ///< --conversation-cache-min-tokens: shorter ones are not parked
    int64_t ram_reserve_mib = 6144;   ///< --ram-reserve-mib: they take no RAM below this much available to the system
    int64_t tail_role = -1;           ///< --tail-role-token: a trailing turn of this role stays after the turn's
                                      ///< checkpoint (-1: off)
    bool effort_end = false;          ///< --effort-position end (Inkling 2's path): the reasoning effort is a trailing
                                      ///< system turn, so the turn's checkpoint is its start (inkling2/effort_end.hpp)
    std::string spill_dir;            ///< --conversation-spill-dir: the disk tier's folder (empty: none)
    int64_t spill_mib = -1;           ///< --conversation-spill-mib: its files' MiB at most (-1: its default; 0: none)
    /// `a` with its value from next(), where it is one of these flags (--tail-role-token only with `tail`): true
    bool parse(const std::string& a, const std::function<std::string()>& next, bool tail = true);
};

}   // namespace lamina::core
