// src/socket/socket_serve.cpp - an engine DLL (lamina/engine_socket.h) as one of Lamina's engine paths: --serve's line
// protocol on one side, the DLL's functions on the other, and between requests the conversation cache every path has
// (SequenceCache), over the block of bytes the engine gives and takes back.
#include "lamina/artifact/gguf_split.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/expert_placement.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/serve_protocol.hpp"
#include "lamina/socket/engine.hpp"
#include "library.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace lamina::socket {
namespace {

using Clock = std::chrono::steady_clock;
namespace proto = lamina::program::proto;
using lamina::program::serve_print;

struct Args {
    std::string library;   ///< --engine-library
    std::string model;
    std::vector<std::string> files;   ///< the drafter's and the adapters': the saved conversations depend on them
    std::vector<std::string> engine;   ///< the engine's settings
    std::vector<std::pair<std::string, double>> loras;
    lamina::core::CacheOptions cache;
    bool serve = false;
};

/// The settings of Lamina's other paths, which its presets and its server may write into any model's line: `value`,
/// whether one follows
bool not_for_us(const std::string& a, bool& value) {
    static const char* const flags[] = {"--file-cache",    "--no-file-cache",    "--arena-place",   "--no-arena-place",
                                        "--kv-grow",       "--no-kv-grow",       "--ssd-keepalive", "--tier-doorbell",
                                        "--no-ssd-keepalive"};
    static const char* const values[] = {"--expert-cache", "--expert-profile", "--expert-profile-save",
                                         "--expert-profile-save-every", "--arena-pin", "--adapt-every", "--ple-io",
                                         "--pcie-mode", "--pcie-frac", "--cpu-threads", "--pool-workers"};
    const auto in = [&](const auto& list) {
        return std::any_of(std::begin(list), std::end(list), [&](const char* f) { return a == f; });
    };
    value = in(values);
    return value || in(flags);
}

/// --engine-args "WORDS": the engine's own options, split at spaces
void add_words(const std::string& text, std::vector<std::string>& out) {
    for (size_t at = 0; (at = text.find_first_not_of(' ', at)) != std::string::npos;) {
        const size_t end = std::min(text.find(' ', at), text.size());
        out.push_back(text.substr(at, end - at));
        at = end;
    }
}

int parse_args(int argc, char** argv, Args& o) {
    std::vector<std::string> own;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        bool missing = false, value = false;
        const auto next = [&]() -> std::string {
            if (i + 1 < argc) return argv[++i];
            missing = true;
            return {};
        };
        if (a == "--serve") o.serve = true;
        else if (a == "--engine-library") o.library = next();
        else if (a == "--engine-args") add_words(next(), own);
        else if (a == "--native" || a == "--model") {
            o.model = next();
            o.engine.insert(o.engine.end(), {"--native", o.model});
        } else if (o.cache.parse(a, next, false)) {
        } else if (not_for_us(a, value)) {
            if (value) next();
        } else {
            o.engine.push_back(a);
            if (a == "--drafter" || a == "--lora" || a == "--lora-scaled") {
                const std::string v = next();
                o.engine.push_back(v);
                for (size_t at = 0; at < v.size();) {
                    const size_t comma = a == "--drafter" ? v.size() : std::min(v.find(',', at), v.size());
                    std::string file = v.substr(at, comma - at);
                    at = comma + 1;
                    double scale = 1.0;
                    if (const size_t colon = file.rfind(':'); a == "--lora-scaled" && colon != std::string::npos) {
                        scale = std::atof(file.c_str() + colon + 1);
                        file.resize(colon);
                    }
                    if (a != "--drafter") o.loras.emplace_back(file, scale);
                    o.files.push_back(file);
                }
            }
        }
        if (missing) {
            std::fprintf(stderr, "lamina: %s needs a value\n", a.c_str());
            return 2;
        }
    }
    o.engine.insert(o.engine.end(), own.begin(), own.end());
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL is required\n");
        return 2;
    }
    if (std::find(o.engine.begin(), o.engine.end(), "--lora-init-without-apply") != o.engine.end())
        for (auto& l : o.loras) l.second = 0.0;
    return 0;
}

// ---- the engine, loaded

struct Host {
    std::atomic<bool> faulted{false};
    std::atomic<bool> ready{false};
};

void host_log(void*, int32_t level, const char* text) {
    if (level >= LAMINA_LOG_WARN) lamina::program::serve_warn(false, text);
    else std::fprintf(stderr, "%s\n", text);
}
void host_fault(void* user, const char* text) {
    Host& h = *static_cast<Host*>(user);
    if (h.faulted.exchange(true)) return;
    std::fprintf(stderr, "lamina: the engine cannot go on: %s\n", text);
    std::string line(text);
    std::replace(line.begin(), line.end(), '\n', ' ');
    serve_print("FAULT %s\n", line.c_str());
}

class Loaded {
public:
    const lamina_engine_api* api = nullptr;
    lamina_engine* e = nullptr;
    lamina_engine_info info{};
    Host host;
    char err[1024] = "";

    Loaded() = default;
    Loaded(const Loaded&) = delete;
    Loaded& operator=(const Loaded&) = delete;
    ~Loaded() {
        if (e != nullptr) api->unload(e);
    }
    bool load(const Args& o, int gpu) {
        const lamina_engine_host h{sizeof h, &host, host_log, host_fault, nullptr};
        std::vector<const char*> argv;
        for (const std::string& a : o.engine) argv.push_back(a.c_str());
        lamina_engine_config c{};
        c.size = sizeof c;
        c.argc = int32_t(argv.size());
        c.argv = argv.data();
        c.gpu = gpu;
        if (api->load(&h, &c, &e, err, sizeof err) != 0) {
            e = nullptr;
            return false;
        }
        info.size = sizeof info;
        return api->info(e, &info) == 0;
    }
};

// ---- the conversation cache

/// The engine's conversation is one block (kv_get), which the engine cuts back by itself to where a prompt leaves it.
/// So a parked conversation's K/V copy is the whole block, whatever its cells, and a checkpoint here holds nothing: it
/// marks a place a prompt may leave the conversation at and still be worth bringing it back for.
class SocketCache final : public lamina::core::SequenceCache {
public:
    static constexpr int kMarks = 64;
    static constexpr int64_t kMarkEvery = 1024;

    SocketCache(Loaded& l, const lamina::core::CacheOptions& o, const std::string& identity)
        : SequenceCache(with_marks(o, l), sizeof(uint64_t)), l_(l) {
        lamina::core::CacheOptions ram = o;
        ram.spill_dir.clear();   // (the saved conversations are the persistent tier's, open_saved)
        open(ram);
        open_saved(o, identity);
    }
    /// Saves the conversations, here where the hooks still reach this class
    ~SocketCache() override { spill_stop(); }

    /// After a request: the conversation is `ids` and `answer`, as far as the engine holds them
    void record(const std::vector<int32_t>& ids, const std::vector<int32_t>& answer) {
        int64_t held = 0;
        bytes_ = 0;
        if (l_.api->kv_size(l_.e, &bytes_, &held, l_.err, sizeof l_.err) != 0 || held <= 0) {
            drop(0);
            return;
        }
        std::vector<int32_t> all(ids);
        all.insert(all.end(), answer.begin(), answer.end());
        if (held < int64_t(all.size())) all.resize(size_t(held));
        // the marks: along the text, and before the prompt's last token (the same prompt sent again)
        const int64_t n = int64_t(all.size()), last = int64_t(ids.size()) - 1;
        int64_t at = std::min(live_cells(), n);
        set(at, all.data() + at, 0);
        while (at < n) {
            int64_t to = std::min(n, (at / kMarkEvery + 1) * kMarkEvery);
            if (at < last && last < to) to = last;
            set(at, all.data() + at, to - at);
            at = to;
            checkpoint(at);
        }
    }
    void print() {
        if (enabled()) serve_print("%s\n", cache_line().c_str());
    }
    void report() {
        if (!enabled()) return;
        shed();
        print();
    }
    /// "CACHE-DELETE <conversation>": it leaves the GPU, the RAM and the disk
    void remove(const std::string& id) {
        if (!proto::valid_conversation_id(id)) {
            serve_print("ERR invalid hash: %s\n", id.c_str());
            return;
        }
        const CacheDelete d = enabled() ? delete_chat(id) : CacheDelete{};
        serve_print("CACHE-DELETED %s ram=%d ram_bytes=%llu disk=%d disk_bytes=%llu\n", id.c_str(), d.ram,
                    (unsigned long long) d.ram_bytes, d.disk, (unsigned long long) d.disk_bytes);
        print();
    }

private:
    Loaded& l_;
    uint64_t bytes_ = 0;   ///< the block's, as the last request left it

    static lamina::core::CacheOptions with_marks(lamina::core::CacheOptions o, const Loaded& l) {
        if (l.api->kv_get == nullptr) o.chain = 0;
        if (o.chain > 0) o.chain = kMarks;
        return o;
    }

    void open_saved(const lamina::core::CacheOptions& o, const std::string& identity) {
        if (!enabled() || o.spill_dir.empty() || o.spill_mib == 0) return;
        if (identity.empty()) {
            std::fprintf(stderr, "lamina: conversations are not saved to disk: the model's files could not be "
                                 "identified\n");
            return;
        }
        constexpr uint64_t kGiB = 1ull << 30;
        spill_dir = o.spill_dir;
        spill_min_free = 4 * kGiB;
        spill_cap = uint64_t(std::max<int64_t>(0, o.spill_mib)) << 20;
        if (o.spill_mib < 0) {   // not given: 32 GiB, or a quarter of the disk's free space where that is less
            std::error_code ec;
            std::filesystem::create_directories(spill_dir, ec);
            const auto room = std::filesystem::space(spill_dir, ec);
            spill_cap = ec ? 32 * kGiB : std::min<uint64_t>(32 * kGiB, room.available / 4);
        }
        spill_fp = lamina::core::SpillFingerprint{identity, lamina::core::SpillFingerprint::hash_text(identity)};
        if (const auto resolve = lamina::program::spill_title_resolver()) spill_title_resolver = resolve;
        if (const auto echo = lamina::program::shutdown_notice())
            shutdown_notice = [echo](const char* line) { echo(line); };
        spill_open();
    }

    bool state_save(int64_t pos, void* host, bool) override {
        std::memcpy(host, &pos, sizeof pos);
        return true;
    }
    bool state_load(int64_t, const void*) override { return true; }
    void state_zero() override {
        l_.api->kv_clear(l_.e);
        bytes_ = 0;
    }
    uint64_t kv_bytes(int64_t cells) const override { return cells > 0 ? sizeof bytes_ + bytes_ : 0; }
    /// A copy: the block's size, then the block
    bool kv_copy(int64_t, int64_t, uint8_t* host, bool to_host) override {
        uint64_t n = bytes_;
        int32_t bad = 0;
        if (to_host) {
            bad = l_.api->kv_get(l_.e, host + sizeof n, bytes_, &n, l_.err, sizeof l_.err);
            std::memcpy(host, &n, sizeof n);
        } else {
            std::memcpy(&n, host, sizeof n);
            bad = l_.api->kv_set(l_.e, host + sizeof n, n, l_.err, sizeof l_.err);
        }
        if (bad) std::fprintf(stderr, "lamina serve: prompt cache: a conversation was not %s: %s\n",
                              to_host ? "copied" : "brought back", l_.err);
        else if (!to_host) bytes_ = n;
        return bad == 0;
    }
};

/// What the bytes of a saved conversation depend on: the engine and its version, the files, its settings
std::string saved_identity(const Args& o, const Loaded& l) {
    if (o.cache.spill_dir.empty()) return {};
    std::vector<std::string> files = lamina::gguf_split_paths(o.model);
    files.insert(files.end(), o.files.begin(), o.files.end());
    const std::string id = lamina::core::model_files_identity(files);
    if (id.empty()) return {};
    std::string s = std::string("lamina-socket-1;engine=") + l.api->name + " " + l.api->version + ";files=" + id +
                    ";context=" + std::to_string(l.info.context) + ";settings=";
    for (const std::string& a : o.engine) s += a + " ";
    return s;
}

// ---- the serve loop

struct Request {
    Loaded* l = nullptr;
    lamina::program::ServeInput* input = nullptr;
    std::optional<lamina::program::ProgressLines> progress;
    std::vector<int32_t> answer;
    bool resumed = false;
};

void on_prompt(void* user, int64_t reused, int64_t read, int64_t total, double) {
    Request& r = *static_cast<Request*>(user);
    if (!r.resumed && reused > 0) serve_print("RESUME %lld\n", (long long) reused);
    r.resumed = true;
    if (!r.progress) r.progress.emplace(total - reused, Clock::now());
    if (read > reused) r.progress->at(read - reused);
}
int32_t on_token(void* user, int32_t id) {
    Request& r = *static_cast<Request*>(user);
    serve_print("T %d\n", id);
    r.answer.push_back(id);
    return r.input->stop.load() ? 0 : 1;
}

/// The scales of a request's lora= (each adapter's in their order), and what the conversation's state depends on
bool read_scales(const std::string& text, size_t adapters, std::vector<lamina_engine_lora>& out) {
    const char* p = text.c_str();
    while (*p) {
        char* end = nullptr;
        const float s = std::strtof(p, &end);
        if (end == p || (*end && *end != ',') || out.size() >= adapters) return false;
        out.push_back({int32_t(out.size()), s});
        p = *end ? end + 1 : end;
    }
    return true;
}

void serve(Loaded& l, const Args& o) {
    lamina::program::ServeInput input(!lamina::program::serve_io().in_process);
    SocketCache cache(l, o.cache, saved_identity(o, l));
    serve_print("INFO engine=%s engine_version=%s\n", l.api->name, l.api->version);
    for (size_t i = 0; i < o.loras.size(); ++i) {
        std::string path;
        for (const char c : o.loras[i].first) path += c == '\\' || c == '"' ? std::string("\\") + c : std::string(1, c);
        serve_print("ADAPTER {\"id\":%zu,\"path\":\"%s\",\"scale\":%.9g}\n", i, path.c_str(), o.loras[i].second);
    }
    std::string stops;
    for (int32_t i = 0; i < l.info.n_stop_ids; ++i)
        stops += (i ? "," : " eos=") + std::to_string(l.info.stop_ids[i]);
    serve_print("READY %lld stop%s\n", (long long) l.info.context, stops.c_str());
    l.host.ready = true;
    cache.print();   // the conversations an earlier run saved

    std::string line;
    while (!l.host.faulted && input.next(line)) {
        if (line == proto::kQuit) {
            input.quit();
            break;
        }
        if (line.rfind("CACHE-DELETE ", 0) == 0) {
            cache.remove(line.substr(std::strlen("CACHE-DELETE ")));
            continue;
        }
        if (proto::has_fields(line, proto::kLend)) {
            lamina::program::print_no_loan(std::string(l.api->name) + " lends no VRAM");
            continue;
        }
        if (line == proto::kUnlend) {
            serve_print("UNLENT\n");
            continue;
        }
        if (!proto::has_fields(line, proto::kGen)) {
            serve_print("ERR %s\n", proto::has_fields(line, proto::kGenI)
                                        ? "this engine takes no pictures"
                                        : "expected GEN <max_new> [key=value ...] <ids>");
            continue;
        }
        lamina::program::GenRequest rq;
        std::string label, scales;
        std::string bad =
            lamina::program::parse_gen_line(line, false, rq, [&](const std::string& key, const char* value) {
                if (key == "lamina_conversation_id") label = value;
                else if (key == "lora") scales = value;
            });
        if (bad.empty()) bad = lamina::program::gen_fits(rq, l.info.vocab, l.info.context);
        if (bad.empty() && !rq.score.empty()) bad = std::string(l.api->name) + " gives no token scores";
        std::vector<lamina_engine_lora> loras;
        if (bad.empty() && !read_scales(scales, o.loras.size(), loras))
            bad = "lora=: a scale for each of the " + std::to_string(o.loras.size()) +
                  " LoRA adapters at most, comma-separated";
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            continue;
        }
        input.start_request();
        // (all as loaded: the same state as no list at all)
        if (std::all_of(loras.begin(), loras.end(),
                        [&](const lamina_engine_lora& x) { return x.scale == float(o.loras[size_t(x.adapter)].second); }))
            loras.clear();
        uint64_t tag = 0;
        for (const lamina_engine_lora& x : loras) {
            uint32_t bits = 0;
            std::memcpy(&bits, &x.scale, sizeof bits);
            tag = (tag ^ bits) * 1099511628211ull + 1;
        }

        // utility=1 (a title's request) is no conversation: the one before it is parked, and nothing of it is kept
        const bool track = cache.enabled() && !rq.utility;
        if (track)
            cache.set_identity(rq.conversation_hash, label.empty() ? rq.conversation_hash : label,
                               int64_t(rq.ids.size()));
        else cache.set_identity("", "", 0);
        if (cache.enabled()) {
            cache.begin(track ? std::vector<int64_t>(rq.ids.begin(), rq.ids.end()) : std::vector<int64_t>(), {}, tag, 0,
                        nullptr, track ? rq.conversation_hash : std::string());
            if (track) cache.print();   // the Monitor shows the conversation in VRAM from here
        }

        Request r;
        r.l = &l;
        r.input = &input;
        const lamina::kernels::SamplerParams sp = lamina::program::sampler_params(rq.smp);
        std::vector<lamina_engine_bias> biases;
        for (const auto& [id, b] : rq.smp.bias) biases.push_back({id, b});
        lamina_engine_request q{};
        q.size = sizeof q;
        q.ids = rq.ids.data();
        q.n_ids = int64_t(rq.ids.size());
        q.max_new = rq.max_new;
        q.temperature = sp.greedy ? 0.f : sp.temperature;
        q.top_p = sp.top_p;
        q.min_p = sp.min_p;
        q.top_k = sp.top_k;
        q.repeat_penalty = sp.penalty_repeat;
        q.presence_penalty = sp.penalty_present;
        q.frequency_penalty = sp.penalty_freq;
        q.penalty_window = sp.penalty_last_n;
        q.has_seed = 1;
        q.seed = uint32_t(sp.seed ^ (sp.seed >> 32));
        q.biases = biases.data();
        q.n_biases = int32_t(biases.size());
        q.loras = loras.data();
        q.n_loras = int32_t(loras.size());
        q.user = &r;
        q.on_prompt = on_prompt;
        q.on_token = on_token;

        // STOP: read on the input's thread, given to the engine at once (a long prompt's read ends too)
        std::atomic<bool> over{false};
        std::thread stopper([&] {
            while (!over && !input.stop) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (!over) l.api->cancel(l.e);
        });
        lamina_engine_result res{};
        res.size = sizeof res;
        const int32_t failed = l.api->generate(l.e, &q, &res, l.err, sizeof l.err);
        over = true;
        stopper.join();
        if (l.host.faulted) break;
        if (failed) {
            cache.drop(0);
            l.api->kv_clear(l.e);
            serve_print("ERR %s\n", l.err);
            continue;
        }
        const char* const finish = res.finish == LAMINA_FINISH_STOP     ? proto::kFinishStop
                                   : res.finish == LAMINA_FINISH_CANCEL ? proto::kFinishCancel
                                                                        : proto::kFinishLength;
        lamina::program::print_request_line(rq.ids.size(), size_t(res.reused), res.prompt_ms, res.generated,
                                            res.decode_ms, finish,
                                            lamina::program::drafts_tail(res.drafts_accepted, res.drafts_offered));
        lamina::program::print_done({res.generated, rq.ids.size(), res.prompt_ms, res.decode_ms, finish,
                                     res.drafts_accepted, res.drafts_offered, size_t(res.reused), 0, 0,
                                     (long long) (res.prompt - res.reused), 0});
        if (track) {
            cache.record(rq.ids, r.answer);
            cache.retire_live_ram_copies();
        } else {
            cache.drop(0);
        }
        cache.report();
        if (track && cache.spill_enabled()) cache.recapture_grown();   // the answer is out: its conversation to disk
    }
}

}   // namespace

int check_args(int argc, char** argv) {
    Args o;
    return parse_args(argc, argv, o);
}

int run(int argc, char** argv, const char* library, const char* title) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (!o.serve) {
        std::fprintf(stderr, "lamina: %s runs with --serve (its engine is a library)\n", title);
        return 2;
    }
    std::string why;
    Loaded l;
    l.api = load_library(o.library.empty() ? library_file(library) : o.library, why);
    if (l.api == nullptr) {
        std::fprintf(stderr, "lamina: %s: %s\n", title, why.c_str());
        return 1;
    }
    int gpu = 0;
    cudaGetDevice(&gpu);
    std::fprintf(stderr, "lamina: %s: the engine %s %s\n", title, l.api->name, l.api->version);
    if (!l.load(o, gpu)) {
        std::fprintf(stderr, "lamina: %s: %s\n", title, l.err);
        return l.host.faulted ? lamina::core::kCudaFault : 1;
    }
    serve(l, o);
    return l.host.faulted ? lamina::core::kCudaFault : 0;
}

}   // namespace lamina::socket
