// engines/glimmer-turbo/adapter.cpp - glimmer-turbo behind Lamina's engine socket (include/lamina/engine_socket.h).
//
// It drives turbo's server core (server_context: its slot, sampler, tree drafting and checkpoints) with token ids and
// without its HTTP server. All of turbo's work runs on one thread that lives as long as the DLL: turbo keeps some GPU
// buffers per thread and frees them with nothing but the process, so a new thread for each load would leak them.
#include "lamina/engine_socket.h"

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "lamina-hooks.h"
#include "llama.h"
#include "log.h"
#include "server-context.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define ADAPTER_EXPORT extern "C" __declspec(dllexport)
#else
#define ADAPTER_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#ifndef TURBO_VERSION
#define TURBO_VERSION "unknown"
#endif

namespace {

// ---- the thread turbo runs on

class Worker {
public:
    std::future<void> post(std::function<void()> f) {
        std::packaged_task<void()> t(std::move(f));
        auto done = t.get_future();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) {
                std::thread([this] { run(); }).detach();   // for the process's life
                started_ = true;
            }
            tasks_.push_back(std::move(t));
        }
        cv_.notify_one();
        return done;
    }

private:
    void run() {
        for (;;) {
            std::packaged_task<void()> t;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return !tasks_.empty(); });
                t = std::move(tasks_.front());
                tasks_.pop_front();
            }
            t();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<void()>> tasks_;
    bool started_ = false;
};

Worker& worker() {
    static Worker* w = new Worker;   // never destroyed: its thread may still wait on it when the process ends
    return *w;
}

// ---- what Lamina gave, for turbo's callbacks, which carry no pointer of ours

std::mutex g_host_mu;
lamina_engine_host g_host{};
bool g_has_host = false;
std::atomic<bool> g_faulted{false};
std::string g_last_error;   // llama.cpp's last error line: why a load failed
std::string g_cuda_error;   // ggml's "CUDA error: out of memory", which it logs before it aborts

void host_log(int level, const std::string& text) {
    lamina_engine_host h;
    {
        std::lock_guard<std::mutex> lk(g_host_mu);
        if (!g_has_host) return;
        h = g_host;
    }
    if (h.log) h.log(h.user, level, text.c_str());
}

/// ggml calls this right before abort(), which would end Lamina: the thread stays here for ever instead
void on_abort(const char* message) {
    if (!g_faulted.exchange(true)) {
        lamina_engine_host h{};
        std::string what = message ? message : "unknown error";
        if (const size_t folder = what.find_last_of("/\\"); folder != std::string::npos) what.erase(0, folder + 1);
        {
            std::lock_guard<std::mutex> lk(g_host_mu);
            if (g_has_host) h = g_host;
            if (!g_cuda_error.empty()) what = g_cuda_error + ", " + what;
        }
        if (h.fault) h.fault(h.user, what.c_str());
    }
    for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
}

void on_llama_log(ggml_log_level level, const char* text, void* user) {
    if (level == GGML_LOG_LEVEL_ERROR && text) {
        std::lock_guard<std::mutex> lk(g_host_mu);
        g_last_error = text;
        while (!g_last_error.empty() && (g_last_error.back() == '\n' || g_last_error.back() == ' '))
            g_last_error.pop_back();
        if (g_last_error.rfind("CUDA error", 0) == 0) g_cuda_error = g_last_error;
    }
    common_log_default_callback(level, text, user);   // turbo's own log: stderr, Lamina's log file for this model
}

int32_t fail(char* err, size_t size, const std::string& why) {
    if (err && size) std::snprintf(err, size, "%s", why.c_str());
    return 1;
}

/// turbo's start script's settings for one conversation at a time (its 512k mode), which the config's own come after.
/// Its prompt cache is off: Lamina keeps the conversations
const char* const kDefaultArgs[] = {"-ngl",
                                    "999",
                                    "-fa",
                                    "on",
                                    "-np",
                                    "1",
                                    "-b",
                                    "2048",
                                    "-ub",
                                    "2048",
                                    "-ctk",
                                    "q8_0",
                                    "-ctv",
                                    "q8_0",
                                    "--cache-type-k-swa",
                                    "q8_0",
                                    "--cache-type-v-swa",
                                    "q8_0",
                                    "--cache-ram",
                                    "0",
                                    "-t",
                                    "4",
                                    "--poll",
                                    "0",
                                    "--image-max-tokens",
                                    "4096",
                                    "--no-ui"};
const char* const kDraftArgs[] = {"-ngld", "999", "--spec-type", "draft-dflash", "--spec-draft-n-max", "15"};
const char* const kDefaultEnv[] = {"GLIMMER_Q8_ATTN=1",
                                   "GLIMMER_Q8_SWA_PREFILL=1",
                                   "GLIMMER_MASK_FREE=1",
                                   "GLIMMER_MASKFREE_SKIP=auto",
                                   "GLIMMER_TREE_MASK_FREE=1",
                                   "GLIMMER_U4_S8=1",
                                   "GLIMMER_U4_P2=0",
                                   "GLIMMER_S1_ATTN=1",
                                   "GLIMMER_CASCADE_ATTN=1",
                                   "GLIMMER_W16_DBUF=0",
                                   "GLIMMER_W16_TARGET82=1",
                                   "GLIMMER_PREFILL_W8A8_MIN_M=768",
                                   "GLIMMER_PREFILL_W8A8_BUDGET_MB=384",
                                   "GLIMMER_W8A8_PAIR_DEQUANT=1",
                                   "GLIMMER_W8A8_FUSE_DOWN=1",
                                   "GLIMMER_PREFILL_PARTS_MB=96",
                                   "GLIMMER_HIDRAFT=1",
                                   "GLIMMER_HIDRAFT_HOST_MB=2048",
                                   "GLIMMER_PINNED_CACHE_MB=2048",
                                   "SPEC_TREE_N=32",
                                   "SPEC_TREE_GROW=0.01,0.5,0.8",
                                   "SPEC_TREE_SFX=1"};

/// turbo's parser ends the process on these, or they start what the socket has no use for
const char* const kRefusedArgs[] = {"-h",
                                    "--help",
                                    "--usage",
                                    "--version",
                                    "--license",
                                    "--list-devices",
                                    "--completion-bash",
                                    "-cl",
                                    "--cache-list",
                                    "-hf",
                                    "-hfr",
                                    "--hf-repo",
                                    "-mu",
                                    "--model-url",
                                    "-dr",
                                    "--docker-repo",
                                    "--device",
                                    "-dev",
                                    "--spec-draft-device",
                                    "-devd",
                                    "--device-draft",
                                    "-mmdev",
                                    "--mmproj-device",
                                    "-np",
                                    "--parallel"};

void set_env(const std::string& pair, bool replace) {
    const size_t eq = pair.find('=');
    if (eq == std::string::npos || eq == 0) return;
    const std::string name = pair.substr(0, eq), value = pair.substr(eq + 1);
    if (!replace && std::getenv(name.c_str())) return;
#ifdef _WIN32
    _putenv_s(name.c_str(), value.c_str());
#else
    setenv(name.c_str(), value.c_str(), 1);
#endif
}

/// Lamina's settings as turbo's options
struct Settings {
    std::vector<std::string> args;
    std::string drafter;
    std::vector<std::pair<std::string, float>> loras;
};

std::string read_settings(const lamina_engine_config& c, Settings& s) {
    bool draft = true, lora_off = false;
    for (int i = 0; i < c.argc; ++i) {
        const std::string a = c.argv[i];
        for (const char* r : kRefusedArgs)
            if (a == r) return "the option " + a + " cannot be used for this engine in Lamina";
        const auto takes = [&](std::string& v) {
            if (i + 1 >= c.argc) return false;
            v = c.argv[++i];
            return true;
        };
        std::string v;
        const std::string no_value = a + " needs a value";
        if (a == "--no-mtp" || a == "--no-drafter") {
            draft = false;
        } else if (a == "--lora-init-without-apply") {
            lora_off = true;
        } else if (a == "--native") {
            if (!takes(v)) return no_value;
            s.args.insert(s.args.end(), {"-m", v});
        } else if (a == "--max-context" || a == "--ctx") {
            if (!takes(v)) return no_value;
            s.args.insert(s.args.end(), {"-c", v});
        } else if (a == "--drafter" || a == "--model-draft" || a == "-md" || a == "--spec-draft-model") {
            if (!takes(s.drafter)) return no_value;
        } else if (a == "--drafts-per-step") {
            if (!takes(v)) return no_value;
            if (std::atoi(v.c_str()) <= 0) draft = false;
            else s.args.insert(s.args.end(), {"--spec-draft-n-max", v});
        } else if (a == "--kv") {
            if (!takes(v)) return no_value;
            if (v == "fp16") v = "f16";
            if (v != "f16" && v != "q8_0") return "--kv is fp16 or q8_0 for this engine, not " + v;
            for (const char* o : {"-ctk", "-ctv", "--cache-type-k-swa", "--cache-type-v-swa"})
                s.args.insert(s.args.end(), {o, v});
        } else if (a == "--lora" || a == "--lora-scaled") {   // FILE[,FILE...], FILE:SCALE[,FILE:SCALE...]
            if (!takes(v)) return no_value;
            for (size_t at = 0; at <= v.size();) {
                const size_t comma = std::min(v.find(',', at), v.size());
                std::string file = v.substr(at, comma - at);
                at = comma + 1;
                float scale = 1.f;
                if (a == "--lora-scaled") {
                    const size_t colon = file.rfind(':');
                    char* end = nullptr;
                    if (colon != std::string::npos) scale = std::strtof(file.c_str() + colon + 1, &end);
                    if (colon == std::string::npos || end == file.c_str() + colon + 1 || *end)
                        return "--lora-scaled takes FILE:SCALE, not " + file;
                    file.resize(colon);
                }
                s.loras.emplace_back(file, scale);
            }
        } else {
            s.args.push_back(a);
        }
    }
    if (!draft) s.drafter.clear();
    if (lora_off)
        for (auto& l : s.loras) l.second = 0.f;
    return "";
}

struct Engine {
    std::unique_ptr<server_context> ctx;
    common_params params;
    std::future<void> loop;
    std::vector<int32_t> stops;
    lamina_engine_info info{};
    std::atomic<bool> cancelled{false};
    mtmd_context* pictures = nullptr;   ///< turbo's picture reader, asked for at the first picture
};

Engine* of(lamina_engine* e) { return reinterpret_cast<Engine*>(e); }

bool loading_progress(float p, void*) {
    lamina_engine_host h;
    {
        std::lock_guard<std::mutex> lk(g_host_mu);
        h = g_host;
    }
    return !h.loading || h.loading(h.user, p) != 0;
}

/// on turbo's thread
std::string load_model(Engine& e, const lamina_engine_config& c) {
    for (int i = 0; i < c.envc; ++i) set_env(c.envv[i], true);
    for (const char* d : kDefaultEnv) set_env(d, false);

    static bool once = [] {
        common_init();
        llama_backend_init();
        return true;
    }();
    (void) once;
    llama_log_set(on_llama_log, nullptr);
    ggml_set_abort_callback(on_abort);
    g_lamina_hooks.every_token = true;

    const std::string dev = "CUDA" + std::to_string(c.gpu);
    if (!ggml_backend_dev_by_name(dev.c_str())) return "GPU " + std::to_string(c.gpu) + " is not one turbo can see";

    std::vector<std::string> args{"glimmer-turbo"};
    args.insert(args.end(), std::begin(kDefaultArgs), std::end(kDefaultArgs));
    args.insert(args.end(), {"--device", dev, "--mmproj-device", dev});
    Settings s;
    if (std::string why = read_settings(c, s); !why.empty()) return why;
    if (!s.drafter.empty()) {
        args.insert(args.end(), std::begin(kDraftArgs), std::end(kDraftArgs));
        args.insert(args.end(), {"--spec-draft-device", dev});
    }
    args.insert(args.end(), s.args.begin(), s.args.end());
    if (!s.drafter.empty()) args.insert(args.end(), {"--model-draft", s.drafter});
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    if (!common_params_parse(int(argv.size()), argv.data(), e.params, LLAMA_EXAMPLE_SERVER))
        return "turbo refused its options (its words are in the log)";
    e.params.load_progress_callback = loading_progress;
    // (not as turbo's option: FILE:SCALE splits there at a drive's colon)
    for (const auto& [file, scale] : s.loras) e.params.lora_adapters.push_back({file, scale, "", "", nullptr});

    {
        std::lock_guard<std::mutex> lk(g_host_mu);
        g_last_error.clear();
    }
    e.ctx = std::make_unique<server_context>();
    if (!e.ctx->load_model(e.params)) {
        e.ctx.reset();
        std::lock_guard<std::mutex> lk(g_host_mu);
        return g_last_error.empty() ? "turbo could not load the model (its words are in the log)" : g_last_error;
    }
    const llama_vocab* vocab = llama_model_get_vocab(llama_get_model(e.ctx->get_llama_context()));
    const auto meta = e.ctx->get_meta();
    for (int32_t id = 0; id < meta.model_vocab_n_tokens; ++id)
        if (llama_vocab_is_eog(vocab, id)) e.stops.push_back(id);
    e.info.context = meta.slot_n_ctx;
    e.info.vocab = meta.model_vocab_n_tokens;
    e.info.stop_ids = e.stops.data();
    e.info.n_stop_ids = int32_t(e.stops.size());
    e.info.picture_id = -1;
    if (!e.params.mmproj.path.empty())
        if (const llama_tokens pad = common_tokenize(vocab, "<|patch|>", false, true); pad.size() == 1)
            e.info.picture_id = pad[0];
    return "";
}

int32_t api_load(const lamina_engine_host* host, const lamina_engine_config* c, lamina_engine** out, char* err,
                 size_t err_size) {
    if (g_faulted) return fail(err, err_size, "the engine had a GPU fault; restart Lamina");
    {
        std::lock_guard<std::mutex> lk(g_host_mu);
        g_host = *host;
        g_has_host = true;
    }
    auto e = std::make_unique<Engine>();
    std::string why;
    try {
        worker().post([&] { why = load_model(*e, *c); }).get();
    } catch (const std::exception& x) {
        why = x.what();
    }
    if (!why.empty()) {
        worker().post([&] { e->ctx.reset(); }).get();
        return fail(err, err_size, why);
    }
    Engine* p = e.release();
    p->loop = worker().post([p] { p->ctx->start_loop(); });
    *out = reinterpret_cast<lamina_engine*>(p);
    return 0;
}

void api_unload(lamina_engine* h) {
    Engine* e = of(h);
    if (!e || g_faulted) return;   // a faulted engine's thread never comes back: its memory goes with the process
    e->ctx->terminate();
    try {
        e->loop.get();
    } catch (const std::exception& x) {
        host_log(LAMINA_LOG_WARN, x.what());
    }
    worker().post([e] { e->ctx.reset(); }).get();
    delete e;
    common_log_flush(common_log_main());
}

int32_t api_info(lamina_engine* h, lamina_engine_info* out) {
    const uint32_t size = out->size;
    lamina_engine_info i = of(h)->info;
    i.size = size;
    std::memcpy(out, &i, std::min<size_t>(size, sizeof i));
    return 0;
}

/// a task on turbo's one slot, `chat` handed to it through the hooks: "" or why it failed
std::string slot_task(Engine& e, server_task_type type, lamina_server_hooks::chat_memory* chat,
                      int64_t* tokens = nullptr) try {
    if (g_faulted) return "the engine had a GPU fault; restart Lamina";
    server_task task(type);
    auto reader = e.ctx->get_response_reader();
    task.id = reader.get_new_id();
    task.slot_action.id_slot = 0;
    g_lamina_hooks.chat = chat;   // read by turbo's thread once the task is posted, and done with before its result
    reader.post_task(std::move(task));
    server_task_result_ptr x = reader.next([] { return g_faulted.load(); });
    g_lamina_hooks.chat = nullptr;
    if (!x) return "the engine had a GPU fault; restart Lamina";
    if (x->is_error()) return static_cast<server_task_result_error*>(x.get())->err_msg;
    if (auto* r = dynamic_cast<server_task_result_slot_save_load*>(x.get()); r && tokens)
        *tokens = int64_t(r->n_tokens);
    return "";
} catch (const std::exception& x) {
    g_lamina_hooks.chat = nullptr;
    return x.what();
}

/// a picture as turbo's piece of a prompt (`rgb` null: only its size counts)
mtmd::input_chunk_ptr picture_chunk(Engine& e, int32_t width, int32_t height, const uint8_t* rgb, uint64_t key) {
    if (!e.pictures) {
        g_lamina_hooks.pictures = &e.pictures;
        const std::string why = slot_task(e, SERVER_TASK_TYPE_SLOT_SAVE, nullptr);
        g_lamina_hooks.pictures = nullptr;
        if (!why.empty()) throw std::runtime_error(why);
        if (!e.pictures) throw std::runtime_error("no image projector is loaded (--mmproj)");
    }
    mtmd::bitmap picture(mtmd_bitmap_init(uint32_t(width), uint32_t(height), rgb));
    char id[24];
    std::snprintf(id, sizeof id, "%016llx", (unsigned long long) key);
    picture.set_id(id);
    const std::string marker = mtmd_get_marker(e.pictures);
    const mtmd_input_text text{marker.data(), marker.size(), false, true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const mtmd_bitmap* bitmaps[] = {picture.ptr.get()};
    if (mtmd_tokenize(e.pictures, chunks.ptr.get(), &text, bitmaps, 1) != 0)
        throw std::runtime_error("turbo could not read the picture");
    mtmd::input_chunk_ptr found;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (mtmd_input_chunk_get_type(chunks[i]) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (found) throw std::runtime_error("turbo reads this picture in several pieces, which Lamina cannot place");
        found.reset(mtmd_input_chunk_copy(chunks[i]));
    }
    if (!found) throw std::runtime_error("turbo found no picture in it");
    return found;
}

/// the prompt with its pictures in their places
server_tokens prompt_tokens(Engine& e, const lamina_engine_request& r) {
    if (!r.n_pictures) return server_tokens(llama_tokens(r.ids, r.ids + r.n_ids), false);
    server_tokens out(llama_tokens{}, true);
    int64_t at = 0;
    for (int32_t i = 0; i < r.n_pictures; ++i) {
        const lamina_engine_picture& p = r.pictures[i];
        const mtmd::input_chunk_ptr chunk = picture_chunk(e, p.width, p.height, p.rgb, p.key);
        if (int64_t(mtmd_input_chunk_get_n_tokens(chunk.get())) != p.n || p.at < at || p.at + p.n > r.n_ids)
            throw std::runtime_error("a picture and its places in the prompt do not match");
        for (; at < p.at; ++at) out.push_back(r.ids[at]);
        out.push_back(chunk.get());
        at += p.n;
    }
    for (; at < r.n_ids; ++at) out.push_back(r.ids[at]);
    return out;
}

int32_t api_picture_places(lamina_engine* h, int32_t width, int32_t height, int64_t* places, char* err,
                           size_t err_size) try {
    *places = int64_t(mtmd_input_chunk_get_n_tokens(picture_chunk(*of(h), width, height, nullptr, 0).get()));
    return 0;
} catch (const std::exception& x) {
    return fail(err, err_size, x.what());
}

int32_t api_generate(lamina_engine* h, const lamina_engine_request* r, lamina_engine_result* out, char* err,
                     size_t err_size) try {
    Engine& e = *of(h);
    if (g_faulted) return fail(err, err_size, "the engine had a GPU fault; restart Lamina");
    e.cancelled = false;

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    auto reader = e.ctx->get_response_reader();
    task.id = reader.get_new_id();
    task.tokens = prompt_tokens(e, *r);
    task_params& p = task.params;
    p.sampling = e.params.sampling;
    p.speculative = e.params.speculative;
    p.stream = true;
    p.return_progress = true;
    p.timings_per_token = true;
    p.cache_prompt = true;
    p.n_predict = int32_t(std::min<int64_t>(r->max_new, INT32_MAX));
    p.sampling.temp = r->temperature;
    p.sampling.top_p = r->top_p;
    p.sampling.min_p = r->min_p;
    p.sampling.top_k = r->top_k;
    p.sampling.penalty_repeat = r->repeat_penalty;
    p.sampling.penalty_present = r->presence_penalty;
    p.sampling.penalty_freq = r->frequency_penalty;
    p.sampling.penalty_last_n = r->penalty_window;
    p.sampling.seed = r->has_seed ? r->seed : LLAMA_DEFAULT_SEED;
    for (int32_t i = 0; i < r->n_biases; ++i) p.sampling.logit_bias.push_back({r->biases[i].id, r->biases[i].bias});
    for (size_t i = 0; i < e.params.lora_adapters.size(); ++i) p.lora[int(i)] = e.params.lora_adapters[i].scale;
    for (int32_t i = 0; i < r->n_loras; ++i) p.lora[r->loras[i].adapter] = r->loras[i].scale;

    lamina_engine_result res{};
    res.size = out->size;
    res.finish = LAMINA_FINISH_CANCEL;
    res.prompt = r->n_ids;
    const auto stop = [&] { return e.cancelled.load() || g_faulted.load(); };
    const auto stats = [&](const server_slot_stats& s) {
        if (!s.t_start) return;
        res.reused = int64_t(s.n_prompt_cached);
        res.prompt_ms = s.t_prompt_ms();
        res.decode_ms = s.t_gen_us() / 1000.0;
        res.drafts_offered = int64_t(s.n_draft_tokens);
        res.drafts_accepted = int64_t(s.n_draft_accepted);
    };
    reader.post_task(std::move(task));
    while (reader.has_next()) {
        server_task_result_ptr x = reader.next(stop);
        if (!x) break;
        if (x->is_error()) {
            auto* bad = static_cast<server_task_result_error*>(x.get());
            return fail(err, err_size, bad->err_msg);
        }
        if (auto* part = dynamic_cast<server_task_result_cmpl_partial*>(x.get())) {
            if (part->is_begin) continue;
            if (part->is_progress) {
                if (r->on_prompt)
                    r->on_prompt(r->user, part->progress.cache, part->progress.processed, part->progress.total,
                                 double(part->progress.time_ms));
                continue;
            }
            stats(part->stats);
            for (const llama_token t : part->tokens) {
                ++res.generated;
                if (!r->on_token(r->user, t)) e.cancelled = true;
            }
        } else if (auto* end = dynamic_cast<server_task_result_cmpl_final*>(x.get())) {
            stats(end->stats);
            res.finish = end->stop == STOP_TYPE_EOS ? LAMINA_FINISH_STOP : LAMINA_FINISH_LENGTH;
        }
        if (stop()) break;
    }
    if (g_faulted) return fail(err, err_size, "the engine had a GPU fault; restart Lamina");
    std::memcpy(out, &res, std::min<size_t>(out->size, sizeof res));
    return 0;   // the reader's end cancels what still runs
} catch (const std::exception& x) {
    return fail(err, err_size, x.what());
}

void api_cancel(lamina_engine* h) { of(h)->cancelled = true; }

int32_t api_kv_size(lamina_engine* h, uint64_t* bytes, int64_t* tokens, char* err, size_t err_size) {
    lamina_server_hooks::chat_memory m;
    const std::string why = slot_task(*of(h), SERVER_TASK_TYPE_SLOT_SAVE, &m, tokens);
    *bytes = m.size;
    return why.empty() ? 0 : fail(err, err_size, why);
}

int32_t api_kv_get(lamina_engine* h, void* data, uint64_t size, uint64_t* written, char* err, size_t err_size) {
    lamina_server_hooks::chat_memory m{static_cast<uint8_t*>(data), size_t(size)};
    const std::string why = slot_task(*of(h), SERVER_TASK_TYPE_SLOT_SAVE, &m);
    if (written) *written = why.empty() ? m.size : 0;
    return why.empty() ? 0 : fail(err, err_size, why);
}

int32_t api_kv_set(lamina_engine* h, const void* data, uint64_t size, char* err, size_t err_size) {
    // (a restore only reads it)
    lamina_server_hooks::chat_memory m{static_cast<uint8_t*>(const_cast<void*>(data)), size_t(size)};
    const std::string why = slot_task(*of(h), SERVER_TASK_TYPE_SLOT_RESTORE, &m);
    return why.empty() ? 0 : fail(err, err_size, why);
}

void api_kv_clear(lamina_engine* h) { slot_task(*of(h), SERVER_TASK_TYPE_SLOT_ERASE, nullptr); }

const lamina_engine_api kApi = {sizeof(lamina_engine_api),
                                LAMINA_ENGINE_ABI,
                                "glimmer-turbo",
                                TURBO_VERSION,
                                api_load,
                                api_unload,
                                api_info,
                                api_generate,
                                api_cancel,
                                api_kv_size,
                                api_kv_get,
                                api_kv_set,
                                api_kv_clear,
                                api_picture_places};

}   // namespace

ADAPTER_EXPORT const lamina_engine_api* lamina_engine_entry(uint32_t abi) {
    return abi == LAMINA_ENGINE_ABI ? &kApi : nullptr;
}
