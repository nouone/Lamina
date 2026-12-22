// src/server/model_router.cpp - the models a server serves, one loaded at a time (model_router.hpp; Basalt's
// serve/router.py's turn rule over engines that share this process).
#include "model_router.hpp"

#include "config.hpp"
#include "log.hpp"
#include "params.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace lamina {

namespace {
constexpr double kQueueStepS = 0.25;   // a waiter's step: its cancel check, its queue deadline

/// a config's own "aliases": a list, or one comma-separated string (the Settings view's form)
void add_aliases(const json& v, std::vector<std::string>& out) {
    auto add = [&out](std::string_view s) {
        const std::string_view t = strip(s);
        if (!t.empty()) out.emplace_back(t);
    };
    if (v.is_string()) {
        for (const std::string& a : split(v.get<std::string>(), ",")) add(a);
        return;
    }
    if (v.is_array())
        for (const auto& a : v)
            if (a.is_string()) add(a.get<std::string>());
}

/// the name a profile answers to without an entry naming one: its "model_name", else its config file's stem
std::string profile_name(const json& cfg, const std::string& path) {
    if (const std::string n = jstr(cfg, "model_name"); !n.empty()) return n;
    if (!path.empty()) return u8_str(u8_path(path).stem());
    return std::string();
}

/// a model file's base name without its shard suffix and .gguf: "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" ->
/// "Qwen4-35B-A3B-UD-Q4_K_M" (the quant the model list shows, read from the file and not the typed name)
std::string file_base(const std::string& file) {
    std::string n = u8_str(u8_path(file).filename());
    if (ends_with(lower(n), ".gguf")) n.resize(n.size() - 5);
    // "-00001-of-0000N" at the end: '-', five digits, "-of-", five digits
    const size_t tail = 14;   // the suffix after the leading '-'
    if (n.size() > tail && n[n.size() - tail - 1] == '-' && n.compare(n.size() - tail + 5, 4, "-of-") == 0) {
        bool digits = true;
        for (size_t i = 0; i < 5; ++i) {
            const char a = n[n.size() - tail + i], b = n[n.size() - tail + 9 + i];
            if (a < '0' || a > '9' || b < '0' || b > '9') {
                digits = false;
                break;
            }
        }
        if (digits) n.resize(n.size() - tail - 1);
    }
    return n;
}
}   // namespace

namespace {
/// a model's engine options from its layers, the later winning flag by flag: the master config's shared "args", the
/// profile's own, the entry's (each an object or a list; null for none)
json layered_args(std::initializer_list<const json*> layers, const std::string& where) {
    json out = json::object();
    for (const json* layer : layers) {
        if (layer == nullptr || layer->is_null()) continue;
        const std::optional<json> flags = args_as_object(args_as_list(*layer));
        if (!flags)
            throw ConfigError(where + ": \"args\" that cannot be laid over one another (a value before the first "
                                      "option, or an option given twice)");
        for (auto it = flags->begin(); it != flags->end(); ++it) out[it.key()] = it.value();
    }
    return args_as_list(out);
}
}   // namespace

std::vector<ModelEntry> read_models(const json& file_cfg) {
    std::vector<ModelEntry> out;
    const json& ms = jget(file_cfg, "models");
    if (ms.is_null()) return out;   // one model: the config itself
    if (!ms.is_array() || ms.empty())
        throw ConfigError("\"models\" must be a non-empty list of the models this server serves "
                          "(each a profile's path, or {\"name\": ..., \"config\": PATH})");
    // the master config's "args": every model's engine options under its profile's own (and an entry's over both)
    const json& shared = jget(file_cfg, "args");
    if (!shared.is_null() && !shared.is_object() && !shared.is_array())
        throw ConfigError("\"args\" must be an object of engine options (or their list)");
    for (size_t i = 0; i < ms.size(); ++i) {
        const json& e = ms[i];
        const std::string where = "\"models\"[" + std::to_string(i) + "]";
        ModelEntry me;
        std::string asked;
        std::vector<std::string> entry_aliases;
        if (e.is_string()) {
            me.path = config_path(file_cfg, e.get<std::string>());
        } else if (e.is_object()) {
            const json& c = jget(e, "config");
            if (c.is_string() && !strip(c.get<std::string>()).empty())
                me.path = config_path(file_cfg, std::string(strip(c.get<std::string>())));
            else if (c.is_object()) me.cfg = c;   // the profile written in place
            if (jget(e, "name").is_string()) asked = std::string(strip(e["name"].get<std::string>()));
            add_aliases(jget(e, "aliases"), entry_aliases);
        } else {
            throw ConfigError(where + " must be a profile file's path or an object naming one");
        }
        if (me.path.empty() && me.cfg.is_null())
            throw ConfigError(where + " names no profile: give \"config\": PATH, or the profile in the entry");
        if (me.path.empty() && asked.empty())
            throw ConfigError(where + ": a profile written in the entry has no name of its own; add \"name\"");
        if (me.path.empty()) args_to_list(me.cfg);   // (a file's are lists already: read_config)
        if (me.cfg.is_null()) {
            try {
                me.cfg = read_config(me.path);
            } catch (const ConfigError& ce) {
                throw ConfigError(where + ": " + ce.what());
            }
        }
        // the entry's other settings over its profile's ("log", "sampling", ...: a variant of the profile)
        if (e.is_object()) {
            json rest = e;
            for (const char* k : {"config", "name", "aliases", "args"}) rest.erase(k);
            merge_settings(me.cfg, rest);
        }
        // the shared engine options under the profile's, the entry's own "args" over both
        const json no_args;
        const json& over = e.is_object() ? jget(e, "args") : no_args;
        if (!over.is_null() && !over.is_object() && !over.is_array())
            throw ConfigError(where + ": \"args\" must be an object of engine options (or their list)");
        if (!shared.is_null() || !over.is_null()) {
            if (!jget(me.cfg, "args").is_array())
                throw ConfigError(where + " builds on a preset (its profile has no \"args\"): the shared or the "
                                          "entry's \"args\" have nothing to go over. Give the profile its own");
            me.cfg["args"] = layered_args({&shared, &me.cfg["args"], &over}, where);
        }
        if (me.cfg.contains("models"))
            throw ConfigError(
                where + " (" + me.path +
                ") has a \"models\" list of its own: one server serves one list, the one this config names");
        me.spec.id = asked.empty() ? profile_name(me.cfg, me.path) : asked;
        if (me.spec.id.empty()) throw ConfigError(where + " has no name: add \"name\"");
        // the profile's own "model_name": the label the model list shows (and a name a request may ask for);
        // the entry's id stays what a switch sends
        // (an entry with a name and "args" of its own is a variant of its profile, called by its own name: the same
        // profile may then be listed twice)
        const bool variant = !asked.empty() && e.is_object() && e.size() > (e.contains("aliases") ? 3u : 2u);
        if (const std::string shown = jstr(me.cfg, "model_name"); !shown.empty() && !variant)
            me.spec.name = std::string(strip(shown));
        // the facts the model list shows before the model is built (its profile's own numbers)
        {
            const EngineArgs ea(config_args(me.cfg));
            const std::optional<std::string> ctx = ea.value_of({"--max-context", "--ctx"});
            if (ctx) me.spec.context = std::atoll(ctx->c_str());
            me.spec.gpus = (int) engine_cards(me.cfg).size();
            me.spec.vision = jget(me.cfg, "vision").is_object();
            me.spec.file = file_base(model_file(me.cfg));
        }
        // every name a request may ask for: the entry's own, the profile's "model_name" (the name it gives itself,
        // so no aliases list is needed), its "aliases", its LoRA models' keys
        std::vector<std::string> names;
        names.push_back(me.spec.id);
        for (const std::string& a : entry_aliases) names.push_back(a);
        if (const std::string mn = jstr(me.cfg, "model_name"); !mn.empty() && !variant) names.push_back(mn);
        add_aliases(jget(me.cfg, "aliases"), names);
        const json& lora = jget(me.cfg, "lora_models");
        if (lora.is_object())
            for (auto it = lora.begin(); it != lora.end(); ++it)
                if (!it.key().empty()) names.push_back(it.key());
        // the same name twice for one model is one name
        std::vector<std::string> uniq;
        for (const std::string& n : names)
            if (std::find(uniq.begin(), uniq.end(), n) == uniq.end()) uniq.push_back(n);
        me.spec.names = std::move(uniq);
        out.push_back(std::move(me));
    }
    // no name may mean two models: a request naming it would be answered by one and could unload the other
    std::map<std::string, size_t> owner;   // name -> the model that answers it
    for (size_t i = 0; i < out.size(); ++i) {
        for (const std::string& n : out[i].spec.names) {
            if (const auto it = owner.find(n); it != owner.end() && it->second != i)
                throw ConfigError("the name \"" + n + "\" names both \"" + out[it->second].spec.id + "\" and \"" +
                                  out[i].spec.id + "\": a request naming it could mean either");
            owner[n] = i;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------- ModelLease
std::shared_ptr<Service> ModelLease::service() const { return router_ != nullptr ? router_->service(index_) : nullptr; }

void ModelLease::release() {
    if (router_ == nullptr) return;
    ModelRouter* r = std::exchange(router_, nullptr);
    r->release(index_);
}

ModelLease& ModelLease::operator=(ModelLease&& o) noexcept {
    if (this != &o) {
        release();
        router_ = std::exchange(o.router_, nullptr);
        index_ = o.index_;
    }
    return *this;
}

// ---------------------------------------------------------------------------------------------- ModelRouter
ModelRouter::ModelRouter(std::vector<ModelSpec> specs, Hooks hooks, std::optional<int64_t> max_queue,
                         std::optional<double> queue_timeout_s)
    : specs_(std::move(specs)), hooks_(std::move(hooks)), max_queue_(max_queue), queue_timeout_s_(queue_timeout_s) {
    const size_t n = specs_.size();
    busy_.assign(n, 0);
    handles_.assign(n, nullptr);
    errors_.assign(n, std::string());
    for (int i = 0; i < (int) specs_.size(); ++i) {
        const ModelSpec& s = specs_[(size_t) i];
        by_name_[s.id] = i;
        for (const std::string& a : s.names) by_name_[a] = i;
    }
    // nothing is loaded at the start: the first request builds its model
}

ModelRouter::~ModelRouter() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_ = true;
        for (Waiter* w : queue_) {
            w->done = true;
            w->error = "the server is stopping";
        }
        queue_.clear();
        cv_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
}

int ModelRouter::resolve(const std::string& asked) const {
    if (asked.empty())   // a request that names none: the only configured model (several: the caller's answer)
        return specs_.size() == 1 ? 0 : -1;
    const auto it = by_name_.find(asked);
    return it == by_name_.end() ? -1 : it->second;
}

std::vector<std::string> ModelRouter::names() const {
    std::vector<std::string> out;
    for (const ModelSpec& s : specs_) out.push_back(s.id);
    return out;
}

std::string ModelRouter::id(int index) const {
    return index >= 0 && index < (int) specs_.size() ? specs_[(size_t) index].id : std::string();
}

ModelSpec ModelRouter::spec(int index) const {
    return index >= 0 && index < (int) specs_.size() ? specs_[(size_t) index] : ModelSpec{};
}

std::shared_ptr<Service> ModelRouter::service(int index) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (index < 0 || index >= (int) handles_.size()) return nullptr;
    const std::shared_ptr<ModelHandle>& h = handles_[(size_t) index];
    return h != nullptr ? h->svc : nullptr;
}

int ModelRouter::current() const {
    std::lock_guard<std::mutex> lk(mu_);
    return current_;
}

int ModelRouter::loading() const {
    std::lock_guard<std::mutex> lk(mu_);
    return loading_;
}

std::string ModelRouter::error(int index) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (index < 0 || index >= (int) errors_.size()) return "";
    return errors_[(size_t) index];
}

std::string ModelRouter::broken() const {
    std::lock_guard<std::mutex> lk(mu_);
    return broken_;
}

int64_t ModelRouter::waiting() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (const Waiter* w : queue_)
        if (!w->done) ++n;
    return n;
}

int64_t ModelRouter::refused_full() const {
    std::lock_guard<std::mutex> lk(mu_);
    return refused_full_;
}

int64_t ModelRouter::refused_timeout() const {
    std::lock_guard<std::mutex> lk(mu_);
    return refused_timeout_;
}

int64_t ModelRouter::swaps() const {
    std::lock_guard<std::mutex> lk(mu_);
    return swaps_;
}

namespace {
constexpr size_t kLoadTimesKept = 5;   // a model's last loads and stops: the mean follows a new disk or config soon

double mean_of(const std::vector<double>& v) {
    double sum = 0.0;
    for (double s : v) sum += s;
    return v.empty() ? 0.0 : sum / (double) v.size();
}

void keep_time(std::vector<double>& v, double s) {
    v.push_back(s);
    if (v.size() > kLoadTimesKept) v.erase(v.begin());
}

/// "1.5,2.0" -> {1.5, 2.0}: the last kLoadTimesKept of the parsable ones
std::vector<double> times_of(const std::string& text) {
    std::vector<double> secs;
    std::stringstream rest(text);
    for (std::string v; std::getline(rest, v, ',');) {
        char* end = nullptr;
        const double s = std::strtod(v.c_str(), &end);
        if (end != v.c_str() && std::isfinite(s) && s >= 0.0) secs.push_back(s);
    }
    if (secs.size() > kLoadTimesKept) secs.erase(secs.begin(), secs.end() - (std::ptrdiff_t) kLoadTimesKept);
    return secs;
}
}   // namespace

double ModelRouter::usual_load_s(int index) const {
    if (index < 0 || index >= (int) specs_.size()) return 0.0;
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = times_.find(specs_[(size_t) index].id);
    return it == times_.end() ? 0.0 : mean_of(it->second.load);
}

double ModelRouter::usual_unload_s(int index) const {
    if (index < 0 || index >= (int) specs_.size()) return 0.0;
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = times_.find(specs_[(size_t) index].id);
    return it == times_.end() ? 0.0 : mean_of(it->second.unload);
}

double ModelRouter::loading_elapsed_s() const {
    std::lock_guard<std::mutex> lk(mu_);
    return loading_ >= 0 ? std::max(0.0, mono() - swap_t0_) : 0.0;
}

double ModelRouter::expected_swap_s() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (loading_ < 0) return 0.0;
    const auto in = times_.find(specs_[(size_t) loading_].id);
    const double load = in == times_.end() ? 0.0 : mean_of(in->second.load);
    if (load <= 0.0) return 0.0;   // the start's time unknown: no estimate (the stop alone would mislead)
    double unload = 0.0;
    if (swap_victim_ >= 0) {
        const auto out = times_.find(specs_[(size_t) swap_victim_].id);
        if (out != times_.end()) unload = mean_of(out->second.unload);
    }
    return unload + load;
}

void ModelRouter::remember_load_times(std::string path) {
    // one line a model: its id, a tab, its loads' seconds comma-separated, a tab, its stops' (an id holds no tab)
    std::map<std::string, Times> read;
    std::ifstream in(path, std::ios::binary);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t tab = line.find('\t');
        if (tab == std::string::npos || tab == 0) continue;
        const size_t tab2 = line.find('\t', tab + 1);
        Times t;
        t.load = times_of(line.substr(tab + 1, tab2 == std::string::npos ? std::string::npos : tab2 - tab - 1));
        if (tab2 != std::string::npos) t.unload = times_of(line.substr(tab2 + 1));
        if (!t.load.empty() || !t.unload.empty()) read[line.substr(0, tab)] = std::move(t);
    }
    std::lock_guard<std::mutex> lk(mu_);
    load_times_file_ = std::move(path);
    for (auto& [id, t] : read) times_.emplace(id, std::move(t));   // (a load before this call wins)
}

/// whether a turn for `index` waits: it is not the loaded model, a swap is under way, or a queued request names
/// another model (one model loaded at a time, that waiter needs this one gone: later arrivals queue behind it, so a
/// stream of requests for the loaded model cannot starve the swap - Basalt's _held_back). Called with the lock held
bool ModelRouter::held_back_locked(int index) const {
    if (current_ != index) return true;
    if (swapping_ || !broken_.empty()) return true;
    for (const Waiter* w : queue_)
        if (w->index != index) return true;
    return false;
}

void ModelRouter::ensure_worker_locked() {
    if (worker_.joinable() || stopping_) return;
    worker_ = std::thread([this] { run(); });
}

JoinResult ModelRouter::join(int index, Cancel* cancel) {
    JoinResult out;
    if (index < 0 || index >= (int) specs_.size()) {
        out.outcome = JoinOutcome::kLoadFailed;
        out.error = "unknown model";
        return out;
    }
    const double t0 = mono();
    Waiter w;
    w.index = index;
    std::unique_lock<std::mutex> lk(mu_);
    if (stopping_ || !broken_.empty()) {
        out.outcome = JoinOutcome::kLoadFailed;
        out.error = stopping_ ? "the server is stopping" : broken_;
        return out;
    }
    if (!held_back_locked(index)) {   // the loaded model, no swap under way: granted at once
        ++busy_[(size_t) index];
        out.outcome = JoinOutcome::kGranted;
        out.lease = ModelLease(this, index);
        out.waited_s = 0;
        return out;
    }
    if (max_queue_ && (int64_t) queue_.size() >= *max_queue_) {
        ++refused_full_;
        out.outcome = JoinOutcome::kQueueFull;
        out.error = "the queue is full (" + std::to_string(queue_.size()) + " waiting, max_queue " +
                    std::to_string(*max_queue_) + "): request model \"" + specs_[(size_t) index].id + "\" again later";
        out.waited_s = mono() - t0;
        return out;
    }
    queue_.push_back(&w);
    ensure_worker_locked();
    cv_.notify_all();
    while (!w.done) {
        double step = kQueueStepS;
        if (queue_timeout_s_) {
            const double left = *queue_timeout_s_ - (mono() - t0);
            if (left <= 0) {
                leave_locked(&w);
                w.done = true;
                ++refused_timeout_;
                out.outcome = JoinOutcome::kTimeout;
                out.error = "no turn for model \"" + specs_[(size_t) index].id + "\" within " +
                            py_repr(*queue_timeout_s_) +
                            " s: the loaded model is still busy (raise "
                            "\"queue_timeout_s\", or request it later)";
                out.waited_s = mono() - t0;
                cv_.notify_all();
                return out;
            }
            step = std::min(step, left);
        }
        cv_.wait_for(lk, std::chrono::duration<double>(step), [&] { return w.done; });
        if (!w.done && cancel != nullptr && cancel->is_set()) {
            leave_locked(&w);
            w.done = true;
            out.outcome = JoinOutcome::kLeft;
            out.error = "the client left";
            out.waited_s = mono() - t0;
            cv_.notify_all();
            return out;
        }
    }
    out.waited_s = mono() - t0;
    if (w.granted) {
        out.outcome = JoinOutcome::kGranted;
        out.lease = ModelLease(this, index);
        return out;
    }
    out.outcome = JoinOutcome::kLoadFailed;
    out.error = w.error.empty() ? "the model did not load" : w.error;
    return out;
}

void ModelRouter::release(int index) {
    std::lock_guard<std::mutex> lk(mu_);
    if (index < 0 || index >= (int) busy_.size()) return;
    if (busy_[(size_t) index] > 0) --busy_[(size_t) index];
    cv_.notify_all();
}

/// `w` left the line (a timeout, a client that hung up)
void ModelRouter::leave_locked(Waiter* w) {
    const auto it = std::find(queue_.begin(), queue_.end(), w);
    if (it != queue_.end()) queue_.erase(it);
}

/// the model `target` is loaded now: every waiter for it, one batch
void ModelRouter::grant_locked(int target) {
    std::deque<Waiter*> rest;
    for (Waiter* w : queue_) {
        if (w->index != target) {
            rest.push_back(w);
            continue;
        }
        w->done = true;
        w->granted = true;
        ++busy_[(size_t) target];
    }
    queue_.swap(rest);
    cv_.notify_all();
}

/// the model `target` did not load: every waiter for it answered with the reason, the queue moves on
void ModelRouter::fail_locked(int target, const std::string& error) {
    std::deque<Waiter*> rest;
    for (Waiter* w : queue_) {
        if (w->index != target) {
            rest.push_back(w);
            continue;
        }
        w->done = true;
        w->granted = false;
        w->error = error;
    }
    queue_.swap(rest);
    cv_.notify_all();
}

void ModelRouter::run() {
    for (;;) {
        int target = -1;
        int victim = -1;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (;;) {
                if (stopping_) return;
                if (queue_.empty()) {
                    swapping_ = false;
                    cv_.wait(lk, [&] { return stopping_ || !queue_.empty(); });
                    continue;
                }
                target = queue_.front()->index;
                if (current_ == target) {   // the loaded model: every waiter for it, one batch
                    grant_locked(target);
                    continue;
                }
                if (current_ >= 0) {
                    // the loaded model's granted requests end first, then it stops and the target starts
                    if (busy_[(size_t) current_] > 0) {
                        cv_.wait(lk, [&] { return stopping_ || busy_[(size_t) current_] == 0; });
                        continue;
                    }
                    victim = current_;
                }
                swapping_ = true;
                loading_ = target;   // (the list says which model is coming up, whatever was loaded)
                swap_t0_ = mono();
                swap_victim_ = victim;
                break;
            }
        }
        // the victim's engine ends, then the target's starts: outside the lock (this thread alone touches a handle
        // while swapping_ is true)
        std::string error;
        std::shared_ptr<ModelHandle> built;
        if (victim >= 0) {
            std::shared_ptr<ModelHandle> old;
            {
                std::lock_guard<std::mutex> lk(mu_);
                old = handles_[(size_t) victim];
                handles_[(size_t) victim] = nullptr;
                current_ = -1;
            }
            if (old != nullptr && old->unload != nullptr) {
                const std::string& name = specs_[(size_t) victim].id;
                const double t0 = mono();
                try {
                    log_line("unloading model \"" + name + "\" ...");
                    old->unload();
                    const std::lock_guard<std::mutex> tl(mu_);
                    keep_time(times_[name].unload, mono() - t0);   // the next swap away from it expects as much
                    log_line("model \"" + name + "\" unloaded in " + std::to_string((int) std::lround(mono() - t0)) +
                             " s");
                } catch (const std::exception& e) {
                    error = std::string("the loaded model did not stop: ") + e.what();
                    std::lock_guard<std::mutex> blk(mu_);
                    broken_ = error;
                }
            }
        }
        double load_s = 0.0;
        if (error.empty()) {
            const std::string& name = specs_[(size_t) target].id;
            log_line("loading model \"" + name + "\" ...");
            const double t0 = mono();
            try {
                built = hooks_.load ? hooks_.load(target) : nullptr;
                load_s = mono() - t0;
            } catch (const std::exception& e) {
                error = e.what();
            }
        }
        bool broken_now = false;
        std::string save_times, save_body;
        {
            std::lock_guard<std::mutex> lk(mu_);
            swapping_ = false;
            loading_ = -1;
            if (error.empty()) {
                keep_time(times_[specs_[(size_t) target].id].load, load_s);
                save_times = load_times_file_;
                if (!save_times.empty())
                    for (const auto& [id, t] : times_) {
                        save_body += id;
                        for (const std::vector<double>* secs : {&t.load, &t.unload}) {
                            save_body += "\t";
                            for (size_t k = 0; k < secs->size(); ++k) {
                                char v[32];
                                std::snprintf(v, sizeof v, "%s%.1f", k ? "," : "", (*secs)[k]);
                                save_body += v;
                            }
                        }
                        save_body += "\n";
                    }
                handles_[(size_t) target] = built;
                errors_[(size_t) target].clear();
                current_ = target;
                ++swaps_;
                grant_locked(target);
            } else {
                errors_[(size_t) target] = error;
                broken_now = !broken_.empty();
                // the failed model stays unloaded; the next request for it tries again
                fail_locked(target, error);
            }
            cv_.notify_all();
        }
        if (!save_times.empty()) {   // written outside the lock, whole or not at all (a temp file, then a rename)
            const std::string temp = save_times + ".tmp";
            {
                std::ofstream out(temp, std::ios::binary | std::ios::trunc);
                out << save_body;
            }
            std::error_code ec;
            std::filesystem::rename(temp, save_times, ec);
        }
        // the swap's outcome on the console, where the operator sees it without reading a request's answer
        const std::string& name = specs_[(size_t) target].id;
        if (error.empty()) {
            log_line("model \"" + name + "\" loaded in " + std::to_string((int) std::lround(load_s)) + " s");
        } else {
            log_err("model \"" + name + "\" did not load: " + error);
            if (!broken_now) log_line("no model is loaded now: the next request naming one loads it");
        }
    }
}

}   // namespace lamina
