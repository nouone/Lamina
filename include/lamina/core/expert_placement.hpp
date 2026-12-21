// include/lamina/core/expert_placement.hpp - learned expert placement, for any engine.
//
// Which experts a model picks is counted while it serves and kept in a file per model; the next load ranks the experts
// by it and fills the GPUs in that order.  Nothing moves while the engine runs.  Three parts, each replaceable alone:
//   the recorder   LearnedPlacement::count: two additions an entry, on the host, from ids the engine has anyway;
//   the profile    ExpertUse in the file: counts only - no text, no token ids, no order of events;
//   the policy     PlacementPolicy: counts and the engine's own ranking in, a ranking out.
// An engine plugs in by describing its model (ExpertModel) and by filling its tiers from ranking() (assign_tiers does
// it for tiers of so many bytes).  Without a profile ranking() is the engine's own ranking, place for place.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lamina::core {

/// (layer, expert) pairs, the first to go on a GPU first.  A layer is the engine's own count of its MoE layers.
using ExpertRanking = std::vector<std::pair<int32_t, int32_t>>;

/// How often each expert was picked, [layers * experts], prompts and decoding apart: the two like different experts,
/// and a placement learned from decoding alone slowed prompts of code by 43%.
struct ExpertUse {
    std::vector<uint64_t> decode, prompt;
};

/// What an engine tells of its model: the adapter's half of the contract.
struct ExpertModel {
    std::string identity;   ///< the model's files (model_files_identity): counts are never used for another model
    int64_t layers = 0, experts = 0;
    ExpertRanking prior;   ///< the engine's own ranking of every pair, taken where there is no profile
};

/// From counts to a ranking.  `prior` ranks every pair once, and so must the result.
class PlacementPolicy {
public:
    virtual ~PlacementPolicy() = default;
    virtual ExpertRanking rank(const ExpertUse& use, const ExpertRanking& prior, int64_t layers,
                               int64_t experts) const = 0;
};

/// The default.  A pair's score is its share of the decode picks and of the prompt picks, at equal weight, plus a
/// share that falls linearly with its prior rank.  A phase with few picks counts for less (half at `half_trust` picks
/// a pair), so a short run moves little.
class BalancedPolicy final : public PlacementPolicy {
public:
    double decode_weight = 0.5, prompt_weight = 0.5, prior_weight = 1.0, half_trust = 64.0;
    ExpertRanking rank(const ExpertUse& use, const ExpertRanking& prior, int64_t layers,
                       int64_t experts) const override;
};

/// --ram-experts cpu|gpu: who computes the experts left in RAM while the model generates - the CPU, where they are, or
/// a GPU, which first copies each step's over its link.  An engine refuses the one it has no path for.
enum class RamExperts { Cpu, Gpu };
/// False for any other word.
bool parse_ram_experts(std::string_view word, RamExperts& out);

/// The tier of each place of `ranking`: the first of `capacity` (bytes) with room left for a blob of its layer
/// (`blob_bytes`, one a layer), capacity.size() where none has (host RAM).
std::vector<int> assign_tiers(const ExpertRanking& ranking, const std::vector<size_t>& blob_bytes,
                              const std::vector<size_t>& capacity);

/// A model's files by their content: the sizes and a few blocks of each, so a file moved or copied keeps its identity
/// and another quant or finetune of the same shape has its own.  Empty when one cannot be read.
std::string model_files_identity(const std::vector<std::string>& paths);

/// The file: an expert profile (expert_cache.hpp's format, which every reader of one takes) of the ranking in use, and
/// after it the model's identity, the prior and the counts.
bool write_expert_use(const std::string& path, const ExpertModel& model, const ExpertUse& use,
                      const ExpertRanking& ranking, std::string& err);
/// Its parts.  A plain profile gives its ranking as `prior`, no identity and no counts.
bool read_expert_use(const std::string& path, int64_t layers, int64_t experts, std::string& identity,
                     ExpertRanking& prior, ExpertUse& use, std::string& err);

class LearnedPlacement {
public:
    enum class Phase { Decode, Prompt };
    struct Options {
        std::string path;                          ///< the model's profile; empty: nothing is read, counted or saved
        double save_every_min = 1.0;               ///< between tick()'s saves; 0: only save() saves
        const PlacementPolicy* policy = nullptr;   ///< null: BalancedPolicy.  Only read in open and save
        /// Whether ExpertModel::prior was named by the user; else the one the profile was learned over goes first
        bool prior_named = false;
    };

    /// Reads the profile, if there is one, and ranks the experts.  Never fails a load: a file that cannot be read or
    /// is another model's is left as it is, nothing is recorded, and ranking() is the prior.  `note` says what
    /// happened.
    void open(ExpertModel model, Options options, std::string& note);

    const ExpertRanking& ranking() const { return ranking_; }
    bool recording() const { return !options_.path.empty(); }
    /// Whether ranking() comes from counts
    bool learned() const { return learned_; }

    /// `n` picks of `layer`.  One thread counts and saves.
    void count(int64_t layer, const int* experts, size_t n, Phase phase) {
        if (!recording()) return;
        uint64_t* at = (phase == Phase::Decode ? use_.decode : use_.prompt).data() + layer * model_.experts;
        for (size_t i = 0; i < n; ++i) ++at[experts[i]];
        dirty_ = true;
    }
    const ExpertUse& use() const { return use_; }

    /// Between requests: saves when it is time to.  At the engine's end: saves what is new.
    void tick();
    void save();

private:
    ExpertRanking rank() const;

    ExpertModel model_;
    Options options_;
    ExpertUse use_;
    ExpertRanking ranking_;
    bool learned_ = false, dirty_ = false;
    std::chrono::steady_clock::time_point saved_at_{};
};

}   // namespace lamina::core
