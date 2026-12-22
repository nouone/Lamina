// src/server/model_router.hpp - the models a server serves, one loaded at a time (Basalt's serve/router.py).
//
// A request names a model; the router answers that model, loading it on demand and swapping the loaded one out.
// A request holds its turn from the moment its model is its own until its reply ends; turns follow one rule so
// mixed traffic cannot starve or thrash:
//   * a request for the loaded model goes at once while nothing waits and no swap runs;
//   * the first waiting request decides the next swap, which starts when the loaded model's granted requests end;
//   * the swap ends the loaded model and then starts the next (one at a time: the engine families share one
//     serve_io in this process, src/server/engine.cpp set_serve_io);
//   * a failed load answers every request waiting for that model with the load's reason; the queue moves on and
//     the next request for it tries again;
//   * a model the swap starts takes every request waiting for it at that moment, in one batch.
#pragma once

#include "json.hpp"
#include "service.hpp"
#include "sync.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace lamina {

/// one configured model ("models": [...] in the config): its id, and every name a request may ask for - the id,
/// its "aliases", the keys of its "lora_models"
struct ModelSpec {
    std::string id{};
    std::vector<std::string> names{};
    int64_t context = 0;   ///< its --max-context from the profile (0: not stated)
    int gpus = 0;          ///< the cards its profile names (0: not stated)
    bool vision = false;   ///< its profile has a "vision" section (an image encoder)
    std::string name{};    ///< the profile's "model_name": what the model list shows (empty: the id)
    std::string file{};    ///< its model file's base name ("Qwen4-35B-A3B-UD-Q4_K_M": the quant the list shows)
};

/// one entry of a master config's "models" (read_models): the model's name and the profile it runs
struct ModelEntry {
    ModelSpec spec;
    json cfg;           ///< its own profile (a referenced config's content, or the entry's own object)
    std::string path;   ///< the referenced config's path ("" for an entry that carries its profile)
};

/// a master config's "models": each entry's profile read and its names settled. A config without "models" is one
/// model (no entries): the caller serves it as it always did. ConfigError on a bad list: an entry with neither a
/// profile nor a name, two models with one name, a referenced profile that cannot be read
std::vector<ModelEntry> read_models(const json& file_cfg);

/// a model built: its Service, and how to stop its engine. `svc` is null in a test's handle: the router never
/// dereferences it
struct ModelHandle {
    std::shared_ptr<Service> svc;
    std::function<void()> unload;   ///< stop the engine, its VRAM freed; throws when it does not stop
    /// what the Service borrows and the router must keep alive with it: Service holds `const Tokenizer& tok`, so the
    /// tokenizer outlives the Service, not the reverse
    std::shared_ptr<void> keep;
};

class ModelRouter;

/// a request's hold on a model: granted until released (the reply's end)
class ModelLease {
public:
    ModelLease() = default;
    ModelLease(ModelLease&& o) noexcept : router_(std::exchange(o.router_, nullptr)), index_(o.index_) {}
    ModelLease& operator=(ModelLease&& o) noexcept;
    ModelLease(const ModelLease&) = delete;
    ModelLease& operator=(const ModelLease&) = delete;
    ~ModelLease() { release(); }

    bool valid() const { return router_ != nullptr; }
    int index() const { return index_; }
    /// the model's Service (null before it is built: a test's)
    std::shared_ptr<Service> service() const;
    /// the request is done with the model (again: nothing)
    void release();

private:
    friend class ModelRouter;
    ModelLease(ModelRouter* router, int index) : router_(router), index_(index) {}
    ModelRouter* router_ = nullptr;
    int index_ = -1;
};

/// JoinOutcome::kGranted: the lease is the request's until released
/// JoinOutcome::kQueueFull / kTimeout / kLeft: nothing was granted, the loaded model was not touched
/// JoinOutcome::kLoadFailed: this model did not start (`error` says why); whatever was loaded is gone with it
enum class JoinOutcome { kGranted, kQueueFull, kTimeout, kLeft, kLoadFailed };

struct JoinResult {
    JoinOutcome outcome = JoinOutcome::kLoadFailed;
    std::string error;     ///< kLoadFailed's reason (also kLeft's)
    ModelLease lease;      ///< valid when kGranted
    double waited_s = 0;   ///< time in the queue
};

class ModelRouter {
public:
    struct Hooks {
        std::function<std::shared_ptr<ModelHandle>(int)> load;   ///< build model `index`; throws
    };

    /// `max_queue`: the most requests waiting (none: no limit); `queue_timeout_s`: how long one waits (none: forever)
    ModelRouter(std::vector<ModelSpec> specs, Hooks hooks, std::optional<int64_t> max_queue = std::nullopt,
                std::optional<double> queue_timeout_s = std::nullopt);
    ~ModelRouter();
    ModelRouter(const ModelRouter&) = delete;
    ModelRouter& operator=(const ModelRouter&) = delete;

    /// the model `asked` names; -1 when none. A request that names none goes to the only model configured, and to
    /// none when several are (Basalt's service_for)
    int resolve(const std::string& asked) const;
    bool known(const std::string& asked) const { return resolve(asked) >= 0; }
    /// the configured ids, in their order
    std::vector<std::string> names() const;
    /// the configured id of a model
    std::string id(int index) const;
    /// the configured facts of a model (the dashboard's model list): empty when the index is none
    ModelSpec spec(int index) const;

    /// the model's Service while it is built (null when it is not, or when it has none: a test's)
    std::shared_ptr<Service> service(int index) const;
    /// the model whose engine is built now, or -1 (also while a swap runs, between its end and its start)
    int current() const;
    /// the model a swap is loading now, or -1 (the model list's "loading" row)
    int loading() const;
    /// the model's last load's failure, empty while it loads or loads cleanly
    std::string error(int index) const;
    /// why the router refuses every request (an engine that did not stop), empty when it serves
    std::string broken() const;
    /// the requests waiting, and the ones this router refused since it started
    int64_t waiting() const;
    int64_t refused_full() const;
    int64_t refused_timeout() const;
    /// the model loads done since the start: the first one and every swap's
    int64_t swaps() const;
    /// a model's usual start and stop (the mean of its last few), in seconds: 0 before its first
    double usual_load_s(int index) const;
    double usual_unload_s(int index) const;
    /// how long the swap running now has run, in seconds (0 when none runs)
    double loading_elapsed_s() const;
    /// how long the swap running now usually takes: the loaded model's usual stop and the next one's usual start
    /// (0: none runs, or the next model never started). The Monitor fills its Loading bar against it
    double expected_swap_s() const;
    /// keep the load times in this file across restarts (read now, written after each load); none: memory only
    void remember_load_times(std::string path);

    /// a request's turn on model `index`: granted at once when it is the loaded model and nothing waits, else after
    /// the swap. `cancel` (a client that hung up) leaves the queue. Blocks: never call it holding a lease for
    /// another model of this router
    JoinResult join(int index, Cancel* cancel = nullptr);
    /// the granted request ended
    void release(int index);

private:
    struct Waiter {
        int index = -1;
        bool done = false;
        bool granted = false;
        std::string error;
    };

    void ensure_worker_locked();
    void run();
    void grant_locked(int target);
    void fail_locked(int target, const std::string& error);
    void leave_locked(Waiter* w);
    bool held_back_locked(int index) const;

    std::vector<ModelSpec> specs_;
    std::map<std::string, int> by_name_;
    Hooks hooks_;
    std::optional<int64_t> max_queue_;
    std::optional<double> queue_timeout_s_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<int64_t> busy_;
    std::vector<std::shared_ptr<ModelHandle>> handles_;
    std::vector<std::string> errors_;
    std::deque<Waiter*> queue_;
    int current_ = -1;
    int loading_ = -1;   ///< the model a swap is building (its engine is not up yet)
    bool swapping_ = false;
    bool stopping_ = false;
    std::string broken_;   ///< an engine that did not stop: the process cannot load another (empty: none)
    int64_t refused_full_ = 0, refused_timeout_ = 0, swaps_ = 0;
    struct Times {
        std::vector<double> load, unload;   ///< a model's last starts and stops, oldest first
    };
    std::map<std::string, Times> times_;   ///< by model id
    double swap_t0_ = 0.0;                 ///< when the swap running now started (mono)
    int swap_victim_ = -1;                 ///< the model it stops (-1: none was loaded)
    std::string load_times_file_;
    std::thread worker_;
};

}   // namespace lamina
