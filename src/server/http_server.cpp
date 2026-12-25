// src/server/http_server.cpp - the HTTP side of lamina (http_server.hpp).
#include "http_server.hpp"

#include "api.hpp"
#include "conversation_titles.hpp"
#include "frontend.hpp"
#include "http_exchange.hpp"
#include "images.hpp"
#include "lamina/embedded.hpp"
#include "lamina/platform/whole_file.hpp"
#include "log.hpp"
#include "mcp.hpp"
#include "model_router.hpp"
#include "net.hpp"
#include "params.hpp"
#include "prometheus.hpp"
#include "responses.hpp"
#include "runconfig.hpp"
#include "structured.hpp"
#include "vision.hpp"

#include <httplib.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>

namespace lamina {
using namespace http;
namespace {

constexpr double kUnloadWaitMaxS = 3600;                // ?wait= of /unload and /v1/unload, at most
constexpr int kIoTimeoutS = 60;                         // a connection's read and write timeouts
constexpr const char* kAssetMaxAge = "max-age=86400";   // the web app's fonts and the generated images, a day
const std::string kImageMaxAge = std::string("private, ") + kAssetMaxAge;   // (an image's URL is its access)

/// the built-in web app's version: a hash of its files, sent as X-Lamina-Web on every GET, so a page left open
/// across a restart with a newer build sees it is out of date and reloads (app.js checkWeb)
const std::string& web_stamp() {
    static const std::string stamp = [] {
        uint64_t h = 1469598103934665603ULL;   // FNV-1a
        for (const char* name : {"index.html", "app.js", "app.css", "components.css", "tokens.css", "monitor.html",
                                 "monitor.js", "sprite.svg"})
            if (const EmbeddedFile* f = web_asset(name))
                for (const char c : f->data) h = (h ^ (unsigned char) c) * 1099511628211ULL;
        char b[17];
        std::snprintf(b, sizeof b, "%016llx", (unsigned long long) h);
        return std::string(b);
    }();
    return stamp;
}

constexpr size_t kChunkedBodyMax = 256u << 20;   // a million-token conversation with room to spare

// Anthropic clients add /v1/messages to their base URL: a base that already ends in /v1 posts /v1/v1/messages
const std::map<std::string, std::string> kV1V1 = {{"/v1/v1/messages", "/v1/messages"},
                                                  {"/v1/v1/messages/count_tokens", "/v1/messages/count_tokens"}};

/// #1997: the `wait` of POST /unload?wait=...: absent / 0 / false: 0; 1 / true / yes: `dflt`; seconds above 1
double unload_wait(const std::optional<std::string>& value, double dflt) {
    if (!value) return 0.0;
    const std::string v = lower(strip(*value));
    if (v.empty() || v == "0" || v == "false" || v == "no" || v == "off") return 0.0;
    if (v == "1" || v == "true" || v == "yes" || v == "on") return dflt;
    try {
        return std::min(kUnloadWaitMaxS, std::max(0.0, std::stod(v)));
    } catch (const std::exception&) {
        return dflt;
    }
}

// ---- the conversation cache's control endpoints: the title (get / set), the display name (set) and the
// permanent deletion.  Each is its own path so a client's capability descriptor names one call unambiguously
// (the reference /props advertises /api/conversation-name for set_name and /api/cache-delete for delete).
constexpr const char* kPromptTitlePath = "/api/prompt-title";
constexpr const char* kConversationNamePath = "/api/conversation-name";
constexpr const char* kCacheDeletePath = "/api/cache-delete";

/// a full lowercase SHA-256 hash: exactly the 64 characters the tier's identities and the title store key on
bool cache_hash_valid(const std::string& s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

/// a cache pill's shortened ID: up to 8 filename-safe characters (the pills' ids are 8-hex, but a client's own
/// canonical id may carry - or _) - what the Monitor's pills and the shutdown report show
bool cache_pill_id(const std::string& id) {
    return !id.empty() && id.size() <= 8 &&
           id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") ==
               std::string::npos;
}

/// one of the cache control endpoints' answer to "which conversation did this caller mean?": a full hash is
/// taken exactly as sent; a pill's shortened ID names the conversation it matches in the cache and every entry
/// of that conversation the engine holds (the CARD line's identities, which are the tier's 64-hex hashes).
struct CacheIdentity {
    std::string conversation;              // the hash the title store and the record key on
    std::vector<std::string> identities;   // every cache entry the ID addresses, ascending
};

enum class IdentityMatch { Full, Resolved, Unknown, Ambiguous, Malformed };

IdentityMatch resolve_cache_identity(Service& svc, const std::string& given, CacheIdentity& out) {
    if (cache_hash_valid(given)) {
        out.conversation = given;
        out.identities = {given};
        return IdentityMatch::Full;
    }
    if (!cache_pill_id(given)) return IdentityMatch::Malformed;
    std::set<std::string> matched;
    if (svc.engine && svc.engine->alive()) {   // the card's pills, wherever the engine holds the conversation
        const json cache = svc.engine->cache_view();
        for (const char* key : {"gpu_ids", "ram_ids", "disk_ids", "spill_ids"})
            for (const auto& id : jget(cache, key))
                if (id.is_string() && cache_pill_id(id.get<std::string>()) &&
                    id.get<std::string>().substr(0, given.size()) == given)
                    matched.insert(id.get<std::string>());
    }
    if (matched.empty()) return IdentityMatch::Unknown;
    out.conversation = matched.size() == 1 ? *matched.begin() : std::string();
    if (out.conversation.empty()) return IdentityMatch::Ambiguous;   // two conversations share the short ID
    out.identities.assign(matched.begin(), matched.end());
    return IdentityMatch::Resolved;
}

/// the title's stored text: one line (controls and CR/LF stripped), at most 64 characters; "" clears
std::string sanitize_title(const std::string& raw) {
    std::string out;
    for (const char c : raw) {
        const auto b = static_cast<unsigned char>(c);
        if (b >= 0x20 && b != 0x7F) out += c;
    }
    if (out.size() > 64) out.resize(64);
    return out;
}

/// a conversation id the deletion list takes: 1-128 letters, digits, - _ . ~
bool exclusion_id_valid(const std::string& id) {
    return !id.empty() && id.size() <= 128 &&
           id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.~") ==
               std::string::npos;
}

/// The conversation cache's deletion list (`<spill_dir>/cache-exclusions.txt`, one id per line): the engine
/// re-reads it at every request's start, drops the listed conversations' snapshots and parked copies, and writes
/// none again while they are listed - so a deletion's effect sticks past the saves it was queued against.  The
/// list is the shared mechanism of POST /api/cache-exclusions and of the deletion the cache endpoints queue.
std::vector<std::string> read_cache_exclusions(Service& svc) {
    std::vector<std::string> lines;
    if (svc.spill_dir.empty()) return lines;
    std::ifstream in(svc.spill_dir + "/cache-exclusions.txt");
    for (std::string l; in >> l;) lines.push_back(l);
    return lines;
}

void write_cache_exclusions(Service& svc, const std::vector<std::string>& lines) {
    std::filesystem::create_directories(std::filesystem::path(svc.spill_dir));
    std::ofstream out(svc.spill_dir + "/cache-exclusions.txt", std::ios::trunc);
    for (const std::string& l : lines) out << l << '\n';
}

/// Adds `id` to the deletion list when it is not on it yet (a repeated deletion costs nothing).  Throws when the
/// run has no spill tier or the id is not one the list takes.
void add_cache_exclusion(Service& svc, const std::string& id) {
    if (!exclusion_id_valid(id)) throw RequestError("a conversation id is 1-128 letters, digits, - _ . ~");
    if (svc.spill_dir.empty()) throw RequestError("this run has no conversation cache (no --conversation-spill-dir)");
    std::vector<std::string> lines = read_cache_exclusions(svc);
    if (std::find(lines.begin(), lines.end(), id) == lines.end()) lines.push_back(id);
    write_cache_exclusions(svc, lines);
}

}   // namespace

size_t body_limit() {
    // the most a request body may hold (read into memory); a larger one is answered 413 before it is read
    const char* v = std::getenv("LAMINA_MAX_BODY_MIB");
    long long mib = 0;
    if (v != nullptr) {
        try {
            mib = std::stoll(v);
        } catch (const std::exception&) {
            mib = 0;
        }
    }
    return mib > 0 ? (size_t) mib << 20 : kChunkedBodyMax;
}

// ============================================================================================ one request
namespace {}   // namespace

// ============================================================================================ the server
// the routes, by method (below)
void do_get(Service* svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);
void do_post(Service* svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);
void do_delete(Service* svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);
void do_options(Service* svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);

HttpServer::HttpServer(Service& svc) : svc_(&svc), site_(svc.opt), http_(std::make_unique<httplib::Server>()) {
    wire();
}

HttpServer::HttpServer(ModelRouter& router, ServiceOptions site)
    : router_(&router), site_(std::move(site)), http_(std::make_unique<httplib::Server>()) {
    wire();
}

void HttpServer::wire() {
    auto& h = *http_;
    h.set_payload_max_length(body_limit());
    h.set_read_timeout(kIoTimeoutS, 0);
    h.set_write_timeout(kIoTimeoutS, 0);
    // on Windows SO_REUSEADDR lets a second server bind a port that is already serving (requests then land on either);
    // without it a forgotten second start fails loudly
    h.set_socket_options([](socket_t sock) {
#ifdef _WIN32
        BOOL on = TRUE;
        setsockopt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*) &on, sizeof on);
#else
        int on = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
#endif
    });
    h.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        // with an API key a POST's body is read only once its key is right (here, before the body: up to 256 MiB of it)
        if (req.method == "POST" && truthy(site_.api_key) && !key_matches(given_key(req), site_.api_key)) {
            Exchange x(svc_, *this, req, res);
            x.authorized();                          // the 401, as a handler gives it
            res.set_header("Connection", "close");   // the unread body is not drained
            return httplib::Server::HandlerResponse::Handled;
        }
        // without an API key every request first passes the Host check (DNS rebinding); with a key a rebinding page
        // cannot authenticate, so tunnels and proxies that pass their own name keep working
        const std::string host = req.get_header_value("Host");
        const bool any =
            std::find(site_.allowed_hosts.begin(), site_.allowed_hosts.end(), "*") != site_.allowed_hosts.end();
        if (truthy(site_.api_key) || host_allowed(host, site_.host_names, any))
            return httplib::Server::HandlerResponse::Unhandled;
        log_line(
            "refused a request for Host " + py_repr_value(json(host)) + " from " + req.remote_addr +
            ": not a name this server answers to (add it to \"allowed_hosts\" in the config or LAMINA_ALLOWED_HOSTS, or "
            "set an API key)");
        res.status = 403;
        res.set_content(
            py_dumps({{"error",
                       {{"type", "forbidden"},
                        {"message", "Host " + py_repr_value(json(host)) +
                                        " is not allowed (DNS rebinding "
                                        "protection). Reaching Lamina under this name on purpose? Add it to "
                                        "\"allowed_hosts\" in the config or to the "
                                        "LAMINA_ALLOWED_HOSTS environment variable, or set an API key "
                                        "(\"api_key\"), which turns this check off"}}}},
                     false),
            "application/json");
        return httplib::Server::HandlerResponse::Handled;
    });
    h.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.status == 413 && res.body.empty())
            res.set_content(
                py_dumps({{"error",
                           {{"type", "invalid_request_error"},
                            {"message", "the request body is larger than " + std::to_string(body_limit() >> 20) +
                                            " MiB (LAMINA_MAX_BODY_MIB raises the limit)"}}}},
                         false),
                "application/json");
    });
    h.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
        std::string what = "unknown error";
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {}
        log_line("500: " + what);
        res.status = 500;
        res.set_content(py_dumps(error_json(what, "server_error"), false), "application/json");
    });
    auto route = [this](void (*fn)(Service*, HttpServer&, const httplib::Request&, httplib::Response&)) {
        return [this, fn](const httplib::Request& req, httplib::Response& res) {
            if (router_ == nullptr) {
                fn(svc_, *this, req, res);
                return;
            }
            // a routed server: a GET or DELETE of the loaded model alone (kept alive for the answer); a POST
            // resolves its own model in do_post and is given none here
            if (fn == &do_post) {
                fn(nullptr, *this, req, res);
                return;
            }
            const int cur = router_->current();
            const std::shared_ptr<Service> loaded = cur >= 0 ? router_->service(cur) : nullptr;
            fn(loaded.get(), *this, req, res);
        };
    };
    h.Get(".*", route(&do_get));
    h.Post(".*", route(&do_post));
    h.Delete(".*", route(&do_delete));
    h.Options(".*", route(&do_options));
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::bind(const std::string& host, int port) {
    if (port == 0) {
        port_ = http_->bind_to_any_port(host);
        if (port_ <= 0) throw std::runtime_error("cannot listen on " + host + ": no free port");
        return;
    }
    if (!http_->bind_to_port(host, port)) {
        const int code = probe_listen(host, port);
        throw std::runtime_error(listen_problem(host, port, code));
    }
    port_ = port;
}

void HttpServer::start() {
    thread_ = std::thread([this] { http_->listen_after_bind(); });
}

void HttpServer::stop() {
    if (http_ != nullptr) http_->stop();
    if (thread_.joinable()) thread_.join();
}

// ============================================================================================ GET
namespace {

json config_view(Service& svc);   // (with POST /config's, below)

void get_props(Exchange& x) {
    Service& svc = *x.svc;
    const std::string model = x.param("model").value_or(svc.model);
    const auto names = svc.model_names();
    if (std::find(names.begin(), names.end(), model) == names.end()) {
        x.reply(404, error_json("model not found"));
        return;
    }
    if (!svc.loaded() && !svc.engine->unloaded()) {
        x.reply(503, error_json("the engine is not running"));
        return;
    }
    json defaults = model_card_sampling(svc.opt.model_arch, true);
    const json config_defaults = svc.sampling_defaults_now();
    for (auto it = config_defaults.begin(); it != config_defaults.end(); ++it) defaults[it.key()] = it.value();
    const json shared = svc.shared();
    for (auto it = shared.begin(); it != shared.end(); ++it) defaults[it.key()] = it.value();
    json params = json::object();
    for (auto it = defaults.begin(); it != defaults.end(); ++it) {
        static const std::set<std::string> keep = {
            "temperature",       "top_p",         "top_k", "min_p", "seed", "repetition_penalty", "presence_penalty",
            "frequency_penalty", "penalty_last_n"};
        if (!keep.count(it.key())) continue;
        const std::string k = it.key() == "repetition_penalty" ? "repeat_penalty"
                              : it.key() == "penalty_last_n"   ? "repeat_last_n"
                                                               : it.key();
        params[k] = it.value();
    }
    params["n_predict"] = shared.contains("max_tokens") ? shared["max_tokens"] : json(-1);
    json props = {{"default_generation_settings", {{"n_ctx", svc.reported_ctx()}, {"params", params}}},
                  {"total_slots", std::max(1, svc.engine->batch())},   // #1004: the batch slots
                  {"model_alias", svc.model},
                  {"chat_template", svc.tpl->source()},
                  {"chat_template_caps", svc.tpl->caps()},
                  {"modalities", {{"vision", svc.vision != nullptr}}},
                  {"models_autoload", svc.engine->auto_load()},
                  {"is_sleeping", !svc.loaded()}};
    // the conversation cache's control calls, in the shape the client's detectors read (props-compatibility
    // specs): each call its own endpoint, the parameter names the client sends, the formats it may name a
    // conversation by, and the error codes its 400/404/409 answers use.  supported/mode/naming/deletion are the
    // top-level signals; naming is independent of disk storage because titles live in the metadata store.
    // Deletion remains gated by the persistent cache tier.
    const bool disk = !svc.spill_dir.empty();
    const json formats = json::array({"lowercase_sha256_hex", "cache_pill_id"});
    const json errors = {{"malformed", 400}, {"unknown_pill_id", 404}, {"ambiguous_pill_id", 409}};
    json conversation_cache = {{"supported", disk},
                               {"mode", disk ? "hybrid" : "ram"},
                               {"naming", true},
                               {"deletion", disk},
                               {"get",
                                {{"endpoint", kPromptTitlePath},
                                 {"method", "GET"},
                                 {"location", "query"},
                                 {"parameter", "hash"},
                                 {"formats", formats},
                                 {"pill_id_max_length", 8},
                                 {"errors", errors}}},
                               {"set_name",
                                {{"endpoint", kConversationNamePath},
                                 {"method", "POST"},
                                 {"location", "json_body"},
                                 {"hash_parameter", "hash"},
                                 {"name_parameter", "name"},
                                 {"formats", formats},
                                 {"pill_id_max_length", 8},
                                 {"errors", errors}}},
                               {"delete",
                                {{"endpoint", kCacheDeletePath},
                                 {"method", "POST"},
                                 {"location", "json_body"},
                                 {"parameter", "hash"},
                                 {"formats", formats},
                                 {"pill_id_max_length", 8},
                                 {"errors", errors}}},
                               {"identity",
                                {{"parameter", "lamina_conversation_id"},
                                 {"location", "json_body"},
                                 {"endpoints", json::array({"/v1/chat/completions", "/v1/messages", "/v1/responses"})},
                                 {"type", "string"},
                                 {"format", "non_empty"},
                                 {"hash", {{"overridden_by", "client_metadata.x-codex-turn-metadata.thread_id"}}}}}};
    props["capabilities"] = {{"conversation_cache", conversation_cache}};
    if (!svc.engine->model_path.empty()) props["model_path"] = svc.engine->model_path;
    const json version = jget(svc.engine->info(), "version");
    if (truthy(version)) props["build_info"] = "Lamina " + py_str(version);
    x.reply(200, props);
}

void get_models(Exchange& x) {
    Service& svc = *x.svc;
    bool loaded = svc.loaded();
    json model = {{"id", svc.model},
                  {"object", "model"},
                  {"status", {{"value", "loaded"}}},
                  {"meta", {{"n_ctx", svc.reported_ctx()}}},
                  {"architecture",
                   {{"input_modalities", svc.vision == nullptr                 ? json::array({"text"})
                                         : svc.vision->video_refusal().empty() ? json::array({"text", "image", "video"})
                                                                               : json::array({"text", "image"})},
                    {"output_modalities", json::array({"text"})}}}};
    // the folder whose files alone a request may name (absent, or "/": any file; "": none), so that a client on this
    // computer sends a file's path where the server reads it, and uploads it where not (POST /v1/media/check answers
    // it for a file)
    if (svc.vision != nullptr && (!svc.vision->media_path().empty() || !svc.vision->local_files()))
        model["meta"]["media_path"] = svc.vision->local_files() ? svc.vision->media_path() : "";
    if (!loaded && (svc.idle_unload_s || svc.engine->unloaded())) {
        model["status"] = {{"value", "unloaded"}};   // like llama-server's router: listed, loads on use
        loaded = true;
    }
    const std::vector<std::string> aliases = svc.aliases_now();
    if (!aliases.empty()) model["aliases"] = aliases;   // #297: each alias listed under its own id too
    json data = json::array({model});
    for (const auto& a : aliases) {
        json m = model;
        m["id"] = a;
        m["alias_of"] = svc.model;
        data.push_back(m);
    }
    const json lm = svc.lora_models_now();   // the names that run with LoRA adapters, each with its scales
    for (auto it = lm.begin(); it != lm.end(); ++it) {
        json m = model;
        m["id"] = it.key();
        m["alias_of"] = svc.model;
        m["lora"] = it.value();
        data.push_back(m);
    }
    if (!loaded) data = json::array();
    if (svc.images != nullptr)   // the image model: POST /v1/images/generations
        data.push_back(
            {{"id", svc.images->model},
             {"object", "model"},
             {"status", {{"value", "loaded"}}},
             {"architecture",
              {{"input_modalities", json::array({"text"})}, {"output_modalities", json::array({"image"})}}}});
    x.reply(200, {{"object", "list"}, {"data", data}});
}

/// a routed server's /v1/models: one row per configured model, the loaded one (if any) as it is on a one-model
/// server, the others listed with their state (unloaded, loading, failed), as llama-server's router lists them
void get_models_routed(Exchange& x) {
    ModelRouter& r = *x.server.router();
    json data = json::array();
    const int cur = r.current();
    const int coming = r.loading();   // the model a swap is building now
    for (int i = 0; i < (int) r.names().size(); ++i) {
        const std::string id = r.id(i);
        json m = {{"id", id}, {"object", "model"}, {"owned_by", "lamina"}};
        const std::shared_ptr<Service> svc = r.service(i);
        const std::string err = r.error(i);
        const ModelSpec cfgm = r.spec(i);   // the profile's own facts: the model list shows them before it loads
        if (!cfgm.name.empty()) m["name"] = cfgm.name;   // its "model_name": the label the picker shows
        if (cfgm.context > 0) m["context_length"] = cfgm.context;
        if (cfgm.gpus > 0) m["gpus"] = cfgm.gpus;
        if (!cfgm.file.empty()) m["file"] = cfgm.file;   // its model file's base name: the quant the picker shows
        if (cfgm.vision)
            m["vision"] = {{"image", true}};   // its profile has an image encoder (video: the loaded row's)
        if (i == cur && svc != nullptr) {      // the loaded model: the row a one-model server gives
            m["status"] = {{"value", "loaded"}};
            m["meta"] = {{"n_ctx", svc->reported_ctx()}};
            m["architecture"] = {{"input_modalities", svc->vision == nullptr ? json::array({"text"})
                                                      : svc->vision->video_refusal().empty()
                                                          ? json::array({"text", "image", "video"})
                                                          : json::array({"text", "image"})},
                                 {"output_modalities", json::array({"text"})}};
            if (svc->vision != nullptr && (!svc->vision->media_path().empty() || !svc->vision->local_files()))
                m["meta"]["media_path"] = svc->vision->local_files() ? svc->vision->media_path() : "";
            const std::vector<std::string> aliases = svc->aliases_now();
            if (!aliases.empty()) m["aliases"] = aliases;
        } else {
            m["status"] = {{"value", i == coming ? "loading" : !err.empty() ? "failed" : "unloaded"}};
            if (!err.empty() && i != coming) m["status"]["message"] = err;
            if (i == coming) {   // the Monitor's Loading bar: how far the swap is against how long it usually takes
                m["status"]["elapsed_s"] = std::round(r.loading_elapsed_s() * 10) / 10;
                if (const double expected = r.expected_swap_s(); expected > 0)
                    m["status"]["expected_s"] = std::round(expected * 10) / 10;
            }
        }
        // its usual start and stop (none before the first): a page's own pick estimates its swap from them
        if (const double usual = r.usual_load_s(i); usual > 0) m["load_s"] = std::round(usual * 10) / 10;
        if (const double usual = r.usual_unload_s(i); usual > 0) m["unload_s"] = std::round(usual * 10) / 10;
        data.push_back(m);
    }
    x.reply(200, {{"object", "list"}, {"data", data}});
}

/// a routed server's /health: the loaded model's facts, or the server's with nothing loaded
void health_routed(Exchange& x) {
    ServiceOptions o = x.server.site();
    const std::shared_ptr<Service> svc = x.server.router()->service(x.server.router()->current());
    if (svc == nullptr) {
        x.reply(200, {{"status", "ok"},
                      {"model", nullptr},
                      {"images", false},
                      {"videos", false},
                      {"api_key", truthy(o.api_key)},
                      {"image_generation", false},
                      {"loaded", false},
                      {"routed", true},
                      {"models", x.server.router()->names()},
                      {"service", "lamina"}});
        return;
    }
    x.reply(200, {{"status", "ok"},
                  {"max_context", svc->reported_ctx()},
                  {"model", svc->model},
                  {"images", svc->vision != nullptr},
                  {"videos", svc->vision != nullptr && svc->vision->video_refusal().empty()},
                  {"api_key", truthy(o.api_key)},
                  {"image_generation", svc->images != nullptr},
                  {"loaded", svc->loaded()},
                  {"routed", true},
                  {"models", x.server.router()->names()},
                  {"service", "lamina"}});
}

void get_slots(Exchange& x) {
    Service& svc = *x.svc;
    const bool loaded = svc.engine->alive();
    bool busy;
    int64_t in_use;
    {
        std::lock_guard<std::mutex> lk(svc.status_mu);
        busy = svc.status.cur.busy;
        // llama.cpp's name for what the slot's context holds (#562: a context meter divides it by n_ctx)
        in_use = svc.status.cur.req ? svc.status.cur.req->prompt_tokens.value_or(0) : 0;
    }
    json slots = json::array();
    const json view = svc.engine->batch() ? svc.engine->slots_view() : json(nullptr);
    if (view.is_array()) {
        const int64_t n_ctx = svc.reported_ctx();
        for (const auto& s : view) {
            const json& pt = truthy(jget(s, "prompt_tokens")) ? s["prompt_tokens"] : jget(s, "held_tokens");
            slots.push_back({{"id", s["slot"]},
                             {"n_ctx", n_ctx},
                             {"is_processing", jstr(s, "state") != kSlotIdle},
                             {"n_prompt_tokens", pt.is_number() ? pt.get<int64_t>() : 0}});
        }
    } else {
        slots.push_back(
            {{"id", 0}, {"n_ctx", svc.reported_ctx()}, {"is_processing", busy}, {"n_prompt_tokens", in_use}});
    }
    x.reply(200, loaded ? slots : json::array());
}

void get_status(Exchange& x) {
    Service& svc = *x.svc;
    if (!x.authorized()) return;   // #212: it shows the end of the last answer
    json s = svc.live_view().to_json();
    if (truthy(jget(s, "busy")) && jget(s, "started").is_number()) {
        s["elapsed_s"] = py_round(now_s() - s["started"].get<double>(), 1);
        if (truthy(jget(s, "first_token"))) {
            s["tokens_per_s"] = py_round(svc.tok_s(), 1);
            s["tokens_per_s_mean"] = py_round(svc.tok_s_mean(), 1);
        }
    }
    s.erase("started");
    s.erase("first_token");
    x.reply(200, s);
}

/// an upload's facts: its id, the reference a request names it by, its size
json media_json(const std::string& id, uintmax_t bytes) {
    return {{"id", id}, {"object", "media"}, {"url", std::string(kMediaScheme) + id}, {"bytes", bytes}};
}

/// GET /v1/media/<id>: whether this server still has an upload (a client checks before it names one again)
void get_media(Exchange& x, const std::string& id) {
    const auto bytes = x.svc->vision != nullptr ? x.svc->vision->media_bytes(id) : std::nullopt;
    if (!bytes) {
        x.reply(404, error_json("no upload " + id +
                                    " on this server (it was restarted, or later uploads took its "
                                    "room): upload it again",
                                "invalid_request_error", "media_not_found"));
        return;
    }
    x.reply(200, media_json(id, *bytes));
}

void serve_asset(Exchange& x, const std::string& name, const char* type, const char* cache) {
    const EmbeddedFile* a = web_asset(name);
    if (a == nullptr) {
        x.reply(404, error_json("not found"));
        return;
    }
    x.raw(200, std::string(a->data), type, cache);
}

// ---- the conversation's cache deletion and its stored title (the Monitor's cache card and /api/prompt-title):
// one-shot control calls, never a request in flight - the solo engine's turn is held across the deletion, and a
// busy engine refuses the call the way /unload does

/// the deletion itself: the conversation's cache entries leave the RAM park and the disk tier (the engine's
/// CACHE-DELETE, per identity), and with `clear_titles` its whole record goes too - the title entry, its
/// previews, the manual name, the queued attempt.  false: the 4xx/5xx was answered already.
bool purge_conversation_cache(Exchange& x, Service& svc, const std::string& hash, bool clear_titles, json& result) {
    if (!cache_hash_valid(hash) && !cache_pill_id(hash)) {
        x.reply(400, error_json("Expected a full lowercase chat hash or the ID shown on a cache pill"));
        return false;
    }
    if (!svc.engine || !svc.engine->alive()) {
        x.reply(503, error_json("the engine is not running"));
        return false;
    }
    const bool batch = svc.engine->batch() > 0;
    lamina::Hold turn;
    if (!batch) {
        turn = svc.try_turn();
        if (!turn) {
            x.reply(409, error_json("the engine is busy; retry when it is idle"));
            return false;
        }
    }
    CacheIdentity target;
    const IdentityMatch match = resolve_cache_identity(svc, hash, target);
    if (match == IdentityMatch::Unknown) {
        x.reply(404, error_json("No cached conversation has that pill ID"));
        return false;
    }
    if (match == IdentityMatch::Ambiguous) {
        x.reply(409, error_json("Pill ID matches multiple cached conversations; send the full hash"));
        return false;
    }
    int64_t ram = 0, ram_bytes = 0, disk = 0, disk_bytes = 0;
    bool found = false;
    for (const auto& identity : target.identities) {
        const json one = svc.engine->cache_delete(identity);
        if (one.contains("error")) {
            x.reply(503, error_json(jstr(one, "error")));
            return false;
        }
        found = found || truthy(jget(one, "found"));
        auto add = [&](const char* key, int64_t& into) {
            const json& v = jget(one, key);
            if (v.is_number()) into += v.get<int64_t>();
        };
        add("ram", ram);
        add("ram_bytes", ram_bytes);
        add("disk", disk);
        add("disk_bytes", disk_bytes);
    }
    if (clear_titles) {
        // the conversation's whole record goes with its cache: the title entry, the manual name, the previews
        for (const auto& identity : target.identities) try {
                forget_conversation_record(identity);
            } catch (const std::exception& e) {
                // the cache itself is already gone: a store that cannot be rewritten is reported, the call answers
                log_line(std::string("[lamina] deleted the cache but could not update its record: ") + e.what());
            }
    }
    result = {
        {"hash", target.identities.front()}, {"found", found}, {"ram", ram}, {"ram_bytes", ram_bytes}, {"disk", disk},
        {"disk_bytes", disk_bytes}};
    if (match == IdentityMatch::Resolved) {
        result["conversation"] = target.conversation;
        if (target.identities.size() > 1) result["hashes"] = json(target.identities);
    }
    return true;
}

/// resolve the caller's hash or pill ID to one conversation, answering 400/404/409 (or 503 for a pill with no
/// engine) and filling `target`; false: the error was answered already.  Shared by the title, name and delete
/// calls, so a shortened display hash means the same thing whichever one sent it.
bool resolve_conversation(Exchange& x, Service& svc, const std::string& given, CacheIdentity& target) {
    if (given.empty() || (!cache_hash_valid(given) && !cache_pill_id(given))) {
        x.reply(400, error_json("Expected a full lowercase chat hash or the ID shown on a cache pill"));
        return false;
    }
    if (cache_pill_id(given) && (!svc.engine || !svc.engine->alive())) {
        x.reply(503, error_json("the engine is not running"));
        return false;
    }
    switch (resolve_cache_identity(svc, given, target)) {
        case IdentityMatch::Malformed:
            x.reply(400, error_json("Expected a full lowercase chat hash or the ID shown on a cache pill"));
            return false;
        case IdentityMatch::Unknown: x.reply(404, error_json("No cached conversation has that pill ID")); return false;
        case IdentityMatch::Ambiguous:
            x.reply(409, error_json("Pill ID matches multiple cached conversations; send the full hash"));
            return false;
        default: return true;   // Full / Resolved
    }
}

/// GET /api/prompt-title?hash=... : the conversation's stored title ({"hash", "title", "found"});
/// POST {"hash", "title"} sets it (an empty title clears; a set title is kept ahead of a generated one).
void prompt_title(Exchange& x, Service& svc, bool update) {
    std::string given, title;
    if (update) {
        json body;
        std::string parse_error;
        if (!py_loads(x.req.body, body, &parse_error) || !jget(body, "hash").is_string()) {
            x.reply(400, error_json("Expected a chat hash or a cache pill ID, and a title"));
            return;
        }
        given = jstr(body, "hash");
        const json& value = jget(body, "title");
        title = sanitize_title(value.is_string() ? value.get<std::string>() : std::string());
    } else {
        given = x.param("hash").value_or("");
    }
    CacheIdentity target;
    if (!resolve_conversation(x, svc, given, target)) return;
    json reply = {{"hash", target.conversation}, {"found", false}};
    try {
        if (update) {
            reply["title"] = conversation_title(target.conversation, &title);
            if (target.identities.size() > 1 ||
                (target.identities.size() == 1 && target.identities.front() != target.conversation))
                reply["identity"] = target.identities.front();
        } else {
            const std::string stored = conversation_title(target.conversation);
            reply["title"] = stored;
            reply["found"] = !stored.empty();
        }
    } catch (const std::exception& e) {
        x.reply(500, error_json(e.what()));
        return;
    }
    x.reply(200, reply);
}

/// POST /api/conversation-name {"hash", "name"} : the conversation's display name.  Stored under the same title
/// store as a manual name (conversation-names.txt via the title record), so it rides ahead of any generated
/// title and survives a restart; an empty name clears it.  {"hash", "name"} back, the resolved conversation.
void conversation_name(Exchange& x, Service& svc) {
    json body;
    std::string parse_error;
    if (!py_loads(x.req.body, body, &parse_error) || !jget(body, "hash").is_string()) {
        x.reply(400, error_json("Expected a chat hash or a cache pill ID, and a name"));
        return;
    }
    const std::string given = jstr(body, "hash");
    const json& value = jget(body, "name");
    const std::string name = sanitize_title(value.is_string() ? value.get<std::string>() : std::string());
    CacheIdentity target;
    if (!resolve_conversation(x, svc, given, target)) return;
    json reply = {{"hash", target.conversation}};
    try {
        reply["name"] = conversation_title(target.conversation, &name);
        if (target.identities.size() > 1 ||
            (target.identities.size() == 1 && target.identities.front() != target.conversation))
            reply["identity"] = target.identities.front();
    } catch (const std::exception& e) {
        x.reply(500, error_json(e.what()));
        return;
    }
    x.reply(200, reply);
}

/// POST /api/cache-delete {"hash"} : the conversation's cache leaves RAM and disk, its record with it.  The
/// permanent deletion the /props "delete" descriptor names; same 400/404/409 resolution as the title calls.
/// The deletion is queued, not waited on: the engine's CACHE-DELETE line joins its input where the running
/// request leaves off, so the call answers 202 at once - no request waits behind a deletion, and a deletion
/// never holds the engine's turn across the engine's post-request work.  The id rides the deletion list from
/// here, so a snapshot the tier had already queued for the conversation writes no entry back.
void cache_delete(Exchange& x, Service& svc) {
    json body;
    std::string error;
    if (!py_loads(x.req.body.empty() ? "{}" : x.req.body, body, &error) || !jget(body, "hash").is_string()) {
        x.reply(400, error_json("Expected a JSON body with a cache hash or pill ID"));
        return;
    }
    const std::string given = jstr(body, "hash");
    if (!cache_hash_valid(given) && !cache_pill_id(given)) {
        x.reply(400, error_json("Expected a full lowercase chat hash or the ID shown on a cache pill"));
        return;
    }
    if (!svc.engine || !svc.engine->alive()) {
        x.reply(503, error_json("the engine is not running"));
        return;
    }
    CacheIdentity target;
    switch (resolve_cache_identity(svc, given, target)) {
        case IdentityMatch::Malformed:
            x.reply(400, error_json("Expected a full lowercase chat hash or the ID shown on a cache pill"));
            return;
        case IdentityMatch::Unknown: x.reply(404, error_json("No cached conversation has that pill ID")); return;
        case IdentityMatch::Ambiguous:
            x.reply(409, error_json("Pill ID matches multiple cached conversations; send the full hash"));
            return;
        default: break;
    }
    // the conversation's identities: what the pill named, and the forms its snapshots and stores may stand
    // under beside it (the sha256("client:"+id) pair) - a deletion covers the whole conversation, not one key
    std::vector<std::string> all = target.identities;
    for (const std::string& id : target.identities)
        for (const std::string& legacy : legacy_conversation_identities(id))
            if (std::find(all.begin(), all.end(), legacy) == all.end()) all.push_back(legacy);
    std::vector<std::string> fresh;
    {
        std::lock_guard<std::mutex> lk(svc.cache_del_mu_);
        for (const std::string& id : all)
            if (svc.cache_del_queued_.insert(id).second) fresh.push_back(id);
    }
    // the deletion list first: from here the engine writes no entry of these conversations again, whatever it
    // had queued when the line is posted.  A list that cannot be written is said, not fatal: the engine's line
    // still deletes what stands, and the next request's re-read catches a later save only if the list holds it
    std::string exclusion_error;
    for (const std::string& id : all) try {
            add_cache_exclusion(svc, id);
        } catch (const std::exception& e) {
            exclusion_error = e.what();
        }
    // the conversation's whole record goes with its cache: the title entry, the manual name, the previews
    for (const std::string& id : all) try {
            forget_conversation_record(id);
        } catch (const std::exception& e) {
            log_line(std::string("[lamina] deleted the cache but could not update its record: ") + e.what());
        }
    bool posted = false;
    for (const std::string& id : all)
        if (svc.engine->post_cache_delete(id)) posted = true;
        else {
            std::lock_guard<std::mutex> lk(svc.cache_del_mu_);
            svc.cache_del_queued_.erase(id);   // the post failed: the next call posts it again
        }
    json reply = {{"status", "accepted"},
                  {"hash", target.identities.front()},
                  {"conversation", target.conversation},
                  {"queued", fresh.size()},
                  {"posted", posted}};
    if (!exclusion_error.empty()) reply["warning"] = exclusion_error;
    x.reply(202, reply);
}

}   // namespace

void do_get(Service* sp, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    res.set_header("X-Lamina-Web", web_stamp());
    if (server.router() != nullptr) {   // a routed server: the model list is the router's, whatever is loaded
        Exchange x(sp, server, req, res);
        if (x.path == "/v1/models" || x.path == "/models") {
            if (x.authorized()) get_models_routed(x);
            return;
        }
        if (x.path == "/health" || x.path == "/api/health") return health_routed(x);
        if (sp == nullptr) {
            if (!x.authorized()) return;
            x.reply(503, error_json("no model is loaded; send a request naming one", "server_error", "no_model"));
            return;
        }
    } else if (sp == nullptr) {
        Exchange x(nullptr, server, req, res);
        if (!x.authorized()) return;
        x.reply(503, error_json("no model is loaded", "server_error", "no_model"));
        return;
    }
    Service& svc = *sp;
    Exchange x(&svc, server, req, res);
    const std::string& path = x.path;
    if (const auto font = after_prefix(path, "/fonts/")) {   // the web app's font (Outfit, OFL); else the system's
        const std::string name(*font);
        if (name.find_first_of("/\\") != std::string::npos || !ends_with(name, ".woff2")) {
            x.reply(404, error_json("not found"));
            return;
        }
        serve_asset(x, "fonts/" + name, "font/woff2", kAssetMaxAge);
        return;
    }
    if (const auto file = after_prefix(path, "/web/")) {   // the web app's own files: same origin, no CDN
        const std::string name(*file);
        const std::string ext = name.find('.') == std::string::npos ? "" : name.substr(name.rfind('.'));
        const char* type = ext == ".css"   ? "text/css; charset=utf-8"
                           : ext == ".js"  ? "text/javascript; charset=utf-8"
                           : ext == ".svg" ? "image/svg+xml"
                                           : nullptr;
        if (name.find_first_of("/\\") != std::string::npos || type == nullptr) {
            x.reply(404, error_json("not found"));
            return;
        }
        serve_asset(x, name, type, "no-cache");
        return;
    }
    if (path == "/metrics/prometheus") {
        if (x.authorized()) x.raw(200, svc.prometheus(), "text/plain; version=0.0.4; charset=utf-8");
        return;
    }
    if (path == "/metrics") {
        std::string query;
        for (const auto& [k, v] : req.params) query += (query.empty() ? "" : "&") + k + "=" + v;
        if (prometheus::wants_prometheus(x.header("Accept"), query)) {
            if (x.authorized())   // a scraper: the text format, vLLM's names
                x.raw(200, prometheus::render(svc.metrics(), server.latencies->snapshot()), prometheus::kContentType);
            return;
        }
        // the last 12 requests; ?requests=all every one kept (the Monitor's "Show all", issue #35)
        const bool all = x.param("requests") == "all";
        if (x.authorized()) x.reply(200, svc.metrics(all));
        return;
    }
    if (path == "/api/requests" && svc.api_monitor) {
        if (!x.authorized()) return;
        const std::optional<std::string> id = x.param("id");
        const json records = svc.request_records(id.value_or(""));
        if (records.is_null()) x.reply(404, error_json("request no longer retained"));
        else if (id) x.reply(200, records);
        else
            x.reply(200, {{"requests", records},
                          {"retention", kApiMonitorKeep},
                          {"persistent", false},
                          {"loaded", svc.loaded()},
                          {"auto_load", svc.engine->auto_load()}});
        return;
    }
    if (path == kPromptTitlePath) {   // the conversation's stored title: GET ?hash=... reads it
        if (x.authorized() && x.own_page("prompt titles can be read")) prompt_title(x, svc, false);
        return;
    }
    if (path == "/settings") {
        if (x.authorized()) {
            const json shared = svc.shared();
            x.reply(200, {{"shared", truthy(shared)}, {"defaults", shared}});
        }
        return;
    }
    if (path == "/config") {   // #564: the Settings view's keys, as this session runs them
        if (!x.authorized()) return;
        json view;
        try {
            std::lock_guard<std::mutex> lk(svc.config_mu);
            view = config_view(svc);
        } catch (const std::exception& e) {
            x.reply(500, {{"error",
                           {{"type", "server_error"},
                            {"message", std::string("the run config cannot be read: ") + e.what()}}}});
            return;
        }
        x.reply(200, view);
        return;
    }
    if (path == "/mcp") {   // the MCP servers, their state and tools (the web app's switch and Monitor card)
        if (x.authorized())
            x.reply(200, svc.mcp != nullptr ? svc.mcp->status() : json{{"servers", json::array()}, {"tools", 0}});
        return;
    }
    if (path.empty() || (path == "/api-monitor" && svc.api_monitor)) {
        // never in another site's frame: the pages act with this server's rights (its MCP tools)
        res.set_header("Content-Security-Policy", "frame-ancestors 'none'");
        res.set_header("X-Frame-Options", "DENY");
        serve_asset(x, path.empty() ? "index.html" : "monitor.html", "text/html; charset=utf-8", nullptr);
        return;
    }
    if (path == "/health" || path == "/api/health") {
        x.reply(200, {{"status", "ok"},
                      {"max_context", svc.reported_ctx()},
                      {"model", svc.model},
                      {"images", svc.vision != nullptr},
                      {"videos", svc.vision != nullptr && svc.vision->video_refusal().empty()},
                      {"api_key", truthy(svc.opt.api_key)},
                      {"image_generation", svc.images != nullptr},
                      {"loaded", svc.loaded()},
                      {"service", "lamina"}});
    } else if (const auto image = after_prefix(path, images::kImageFilesPath)) {
        // response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
        const auto f = svc.images != nullptr ? svc.images->file(std::string(*image)) : std::nullopt;
        std::string body;
        if (f) lamina::platform::read_whole_file(*f, body);
        if (!f || body.empty()) {
            x.reply(404, error_json("not found (the server keeps the newest images only)"));
            return;
        }
        x.raw(200, std::move(body), "image/png", kImageMaxAge.c_str());
    } else if (const auto media = after_prefix(path, "/v1/media/")) {
        if (x.authorized()) get_media(x, std::string(*media));
    } else if (path == "/status") {
        get_status(x);
    } else if (path == "/v1/models" || path == "/models") {
        if (x.authorized()) get_models(x);
    } else if (path == "/props") {
        if (x.authorized()) get_props(x);
    } else if (path == "/slots") {
        if (x.authorized()) get_slots(x);
    } else if (path == "/lora-adapters") {   // llama.cpp's: the adapters and the scales a request that names none takes
        if (x.authorized()) x.reply(200, svc.lora_adapters());
    } else if (path == "/v1/status") {
        if (x.authorized()) x.reply(200, svc.v1_status());
    } else {
        x.reply(404, error_json("not found"));
    }
}

void do_options(Service* sp, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    // a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
    Exchange x(sp, server, req, res);
    res.status = 204;
    x.cors();
}

// ============================================================================================ DELETE

void do_delete(Service* sp, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    Exchange x(sp, server, req, res);
    if (!x.authorized()) return;
    if (sp == nullptr) {
        x.reply(503, error_json("no model is loaded; send a request naming one", "server_error", "no_model"));
        return;
    }
    Service& svc = *sp;
    if (x.path == kPromptTitlePath) {   // DELETE ?hash=...: the conversation's cache goes from RAM and disk, and
                                        // its whole record with it (the title entry included)
        if (!x.own_page("conversations can be deleted from the cache")) return;
        json result;
        const std::string hash = x.param("hash").value_or("");
        if (purge_conversation_cache(x, svc, hash, true, result)) x.reply(200, result);
        return;
    }
    x.reply(404, error_json("not found"));
}

// ============================================================================================ POST
namespace {

/// the image job's turn on the GPU (upstream's gpu_turn, serve/images.py): the service's exclusive job, the text
/// engine given room per the config's policy; -> the policy used
std::string image_turn(Service& svc, images::ImageGen& gen, const images::Job& job, Cancel* cancel,
                       const std::function<void()>& work) {
    std::string policy;
    svc.exclusive_job(cancel, "generating an image", [&] {
        const int64_t need = images::need_mib(gen.cfg, job.width, job.height);
        // auto -> keep or unload: the text engine stays unless the job's VRAM is not free beside it
        if (!svc.engine->alive() || !svc.engine->auto_load()) {
            policy = "keep";
        } else if (gen.policy != "auto") {
            policy = gen.policy;
        } else if (truthy(jget(gen.cfg, "uma"))) {
            policy = "keep";   // an APU: the job and the engine share the RAM either way
        } else {
            // the job's own card (-1: not known, the engine's main one); unloading frees nothing on a card the engine
            // does not use
            const int card = images::job_card(gen.cfg);
            const std::vector<int>& on = svc.opt.gpu_indices;
            const bool shared = card < 0 || on.empty() || std::find(on.begin(), on.end(), card) != on.end();
            const auto free = card < 0 ? svc.free_vram_mib() : svc.free_vram_mib(card);
            policy = !free || *free >= need || !shared ? "keep" : "unload";
        }
        const bool unloaded = policy == "unload";
        if (unloaded) {
            svc.engine->unload();
            if (svc.vision != nullptr) svc.vision->unload();
        }
        auto reload = [&] {
            if (!unloaded || gen.reload != "eager") return;
            try {
                svc.ensure_loaded();   // the turn is still held
            } catch (const std::exception& e) {
                gen.say(std::string("image job: the model did not load again yet (") + e.what() +
                        "); the next request loads it");
            }
        };
        try {
            work();
        } catch (...) {
            reload();
            throw;
        }
        reload();
    });
    return policy;
}

void post_images(Exchange& x, const json& req) {
    Service& svc = *x.svc;
    if (svc.images == nullptr) {
        x.reply(
            404,
            error_json(
                "image generation is not set up on this server (the config's images section: docs/USING.md, Image generation)",
                "invalid_request_error", "images_not_set_up"));
        return;
    }
    images::ImageGen& gen = *svc.images;
    const images::Job job = images::parse_request(req, gen.cfg);   // ImageRequestError: a 400
    {
        std::lock_guard<std::mutex> lk(svc.status_mu);   // (the idle unload reads it under the lock)
        svc.last_request_at = now_s();
    }
    Cancel& cancel = x.watch_client();
    log_line("image: " + std::to_string(job.width) + "x" + std::to_string(job.height) + ", n=" + std::to_string(job.n) +
             ", " + std::to_string(job.steps) + " steps, seed " + std::to_string(job.seed));
    std::vector<std::string> pictures;
    json figures;
    std::string policy;
    try {
        policy = image_turn(svc, gen, job, &cancel, [&] { std::tie(pictures, figures) = gen.run(job, &cancel); });
    } catch (const images::ImageJobFailed& e) {
        x.reply(500, error_json(e.what(), "server_error", "image_generation_failed"));
        return;
    }
    figures["gpu_policy"] = policy;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.1f", figures["seconds"].get<double>());
    log_line("image done in " + std::string(buf) + " s (" + policy + ")");
    std::string host = x.header("Host");
    if (host.empty()) host = "127.0.0.1:" + std::to_string(x.server.port());
    const std::string scheme = lower(x.header("X-Forwarded-Proto")) == "https" ? "https" : "http";
    x.reply(200, gen.response(pictures, job, figures, scheme + "://" + host));
}

void post_settings(Exchange& x) {
    // they change what every client gets, so only the app's own page may set them
    if (!x.own_page("settings can be changed")) return;
    json req;
    std::string err;
    if (!py_loads(x.req.body.empty() ? "{}" : x.req.body, req, &err)) {
        x.reply(400, error_json(err, "invalid_request_error"));
        return;
    }
    if (!req.is_object() || !req.contains("defaults")) {
        x.reply(400,
                {{"error",
                  {{"type", "invalid_request_error"},
                   {"message",
                    "the body must be {\"defaults\": {...}} to set them, or {\"defaults\": null} to clear them"}}}});
        return;
    }
    json shared;
    try {
        shared = x.svc->set_shared(req["defaults"]);
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
        return;
    }
    if (truthy(shared)) {
        std::string list;
        for (auto it = shared.begin(); it != shared.end(); ++it)
            list += (list.empty() ? "" : ", ") + it.key() + "=" + py_str(it.value());
        log_line("other apps now use the Chat settings: " + list);
    } else {
        log_line("other apps use their own settings again");
    }
    x.reply(200, {{"shared", truthy(shared)}, {"defaults", shared}});
}

/// the session's config file as it is now, and the settings a start takes from it (its preset's under its own, for a
/// config that names a model and has no "args"); under config_mu
runconfig::FileSettings file_settings(const Service& svc, const json& file) {
    runconfig::FileSettings fs;
    fs.path = svc.opt.config_path;
    fs.file = file;
    fs.preset = svc.preset_config;
    fs.gives = svc.preset_config;
    merge_settings(fs.gives, file);
    fs.engine_options = jget(file, "args").is_array();
    return fs;
}

/// GET /config's answer: the session's values, marked against what the config file gives (when the session has
/// one); under config_mu
json config_view(Service& svc) {
    const std::vector<std::string> command_line(svc.command_line_keys.begin(), svc.command_line_keys.end());
    if (svc.opt.config_path.empty()) return runconfig::view(svc.live_config, svc.started_config, command_line, nullptr);
    json file;
    try {
        file = runconfig::load(svc.opt.config_path);
    } catch (const std::exception& e) {   // moved, or edited into something else: Apply still works, Save cannot
        json v = runconfig::view(svc.live_config, svc.started_config, command_line, nullptr);
        v["file"] = u8_str(u8_path(svc.opt.config_path).filename());
        v["note"] = "The config file cannot be read (" + std::string(e.what()) +
                    "): Apply's changes last for this "
                    "session, and Save configuration waits for the file.";
        return v;
    }
    const runconfig::FileSettings fs = file_settings(svc, file);
    return runconfig::view(svc.live_config, svc.started_config, command_line, &fs);
}

std::string joined(const std::vector<std::string>& v) {
    std::string out;
    for (const auto& s : v) out += (out.empty() ? "" : ", ") + s;
    return out;
}

void post_config(Exchange& x) {
    // #564: a few documented keys, from Lamina's own page only: {"set": {...}} changes them for this session (Apply),
    // "save": true also writes the session's values into the config file (Save configuration): the keys whose value is
    // not the one the file gives; every other key of the file stays as it is
    if (!x.own_page("the run config can be changed")) return;
    Service& svc = *x.svc;
    const std::string name = u8_str(u8_path(svc.opt.config_path).filename());
    json view;
    std::vector<std::string> changed, at_start, skipped;
    std::string bak;
    bool save = false;
    try {
        json req;
        std::string err;
        if (!py_loads(x.req.body.empty() ? "{}" : x.req.body, req, &err)) throw RequestError(err);
        const json set = req.is_object() ? jget(req, "set") : json(nullptr);
        save = req.is_object() && jget(req, "save") == true;
        if (save && svc.opt.config_path.empty())
            throw RequestError("this session runs without a config file: its changes last until the server stops");
        std::lock_guard<std::mutex> lk(svc.config_mu);
        std::optional<json> file;   // the config file as it is now, read once; a save's before anything changes
        const auto file_now = [&]() -> const json& {
            try {
                if (!file) file = runconfig::load(svc.opt.config_path);
            } catch (const std::exception& e) {   // the file's fault, not the request's
                throw runconfig::ConfigFileError(name + " cannot be read: " + e.what());
            }
            return *file;
        };
        if (save) file_now();
        if (!save || (set.is_object() && !set.empty())) {
            for (auto it = set.is_object() ? set.begin() : set.end(); it != set.end(); ++it) {
                const runconfig::Editable* e = runconfig::editable(it.key());
                if (e == nullptr || e->live) continue;   // a start-up setting the session cannot keep is refused
                if (svc.opt.config_path.empty())
                    throw RequestError(it.key() + " is read when the server starts, and this session has no config "
                                                  "file to keep it in: the command line sets it");
                const runconfig::FileSettings fs = file_settings(svc, file_now());
                if (!runconfig::savable(*e, &fs))
                    throw RequestError(it.key() + " is an engine option, read when the server starts, and a config "
                                                  "without \"args\" holds none: the command line sets it (or a config "
                                                  "lamina write-config writes)");
            }
            json updated;
            std::tie(updated, changed) = runconfig::apply(svc.live_config, set);
            for (const auto& key : changed) {
                if (runconfig::editable(key)->live) svc.apply_setting(key, runconfig::value_of(updated, key));
                else at_start.push_back(key);
            }
            svc.live_config = std::move(updated);
        }
        if (save) {
            std::vector<std::string> in_file;
            const json written = runconfig::saved(svc.live_config, file_settings(svc, *file), in_file, skipped);
            try {
                if (!in_file.empty()) bak = runconfig::save(svc.opt.config_path, written);
            } catch (const std::exception& e) {
                throw runconfig::ConfigFileError(name + " cannot be written: " + e.what());
            }
        }
        view = config_view(svc);
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
        return;
    } catch (const std::exception& e) {
        x.reply(500, error_json(e.what(), "server_error"));
        return;
    }
    if (!changed.empty()) {
        std::vector<std::string> now;
        for (const auto& k : changed)
            if (std::find(at_start.begin(), at_start.end(), k) == at_start.end()) now.push_back(k);
        std::string line = now.empty() ? "" : "applied " + joined(now) + " for this session";
        if (!at_start.empty())
            line += (line.empty() ? "changed " : "; ") + joined(at_start) + " for the next start (once saved)";
        log_line("the Settings view " + line);
    }
    if (save)
        log_line(
            "the Settings view saved the session's settings to " + name +
            (bak.empty() ? " (nothing new for it)" : " (the earlier file: " + u8_str(u8_path(bak).filename()) + ")") +
            (skipped.empty() ? "" : "; " + joined(skipped) + " not: a config without \"args\" holds no engine option"));
    view["changed"] = changed;
    view["at_start"] = at_start;
    view["saved"] = save;
    view["backup"] = bak.empty() ? json(nullptr) : json(u8_str(u8_path(bak).filename()));   // null: the file
                                                                                            // did not change
    view["skipped"] = skipped;
    x.reply(200, view);
}

json error_for(const std::string& path, const std::string& message, const char* kind, const char* code) {
    if (path == "/v1/responses")
        return responses::error_body(message, kind, nullptr, code != nullptr ? json(code) : json(nullptr));
    json e = {{"type", kind}};
    if (code != nullptr) e["code"] = code;
    e["message"] = message;
    return {{"error", e}};
}

/// a failure before the response started, in llama-server's form ({"error": {"type", "code", "message"}}): every
/// route's answer after its own (the Responses API's in its form for five of them, as Python's server answered them
/// there: error_for)
ErrorAnswer server_error_answer(const Failure& f, const std::string& path) {
    using K = Failure::Kind;
    switch (f.kind) {
        case K::kNonFinite:   // #879, twice: not the request's fault
            return {503, error_for(path, f.what, "server_error", nullptr), std::nullopt, "503: " + f.what};
        case K::kToolCall:   // the model's output, not the request
            return {502, error_for(path, f.what, "server_error", "tool_call_failed"), std::nullopt, "502: " + f.what};
        case K::kInvalid:   // Python's ValueError
        case K::kResponses:
            return {400, error_for(path, f.what, "invalid_request_error", nullptr), std::nullopt,
                    "400 invalid request: " + f.what};
        case K::kMalformed:   // a body that is JSON but of the wrong shape: a 400 that says so, not a dropped
                              // connection
            return {400, error_for(path, "the request is malformed (" + f.what + ")", "invalid_request_error", nullptr),
                    std::nullopt, "400 malformed request (" + f.what + ")"};
        case K::kModelBusy: return {409, error_json(f.what, "model_busy")};
        case K::kQueueWait: {
            const json error = error_json(f.what, "rate_limit_error", "queue_wait_timeout");
            return {429,
                    path == "/v1/responses" ? error_for(path, f.what, "server_error", "queue_wait_timeout") : error, 1,
                    "", error};
        }
        case K::kStructured: return {502, error_json(f.what, "structured_output_failed", "structured_output_failed")};
        case K::kGpuBusy:   // #1997: a refusal worth retrying
            return {503, error_json(f.what, "server_error"),
                    f.retry_after ? std::optional<int>(f.retry_after) : std::nullopt};
        case K::kDied: return {503, error_json(f.told, "server_error")};   // before the answer started (not streamed)
        case K::kStarting:
        case K::kStuck:   // an unload or restart that could not end the engine
            return {503, error_json(f.what, "server_error")};
        case K::kGone:   // #1999: the client left while the request was prepared
        case K::kOther: break;
    }
    return {0, nullptr, std::nullopt, "", {{"outcome", "disconnected"}}};
}

}   // namespace

namespace {

/// POST /v1/media: a picture's or video's bytes (the body as it is), kept so that requests name them by the answer's
/// "url" (lamina-media:<id>) in place of sending them again every turn
void post_media(Exchange& x, const std::string& bytes) {
    if (x.svc->vision == nullptr) {
        x.reply(400, error_json("this server reads no pictures or videos (it was started without the vision encoder), "
                                "so it keeps no uploads",
                                "invalid_request_error"));
        return;
    }
    try {
        x.reply(200, media_json(x.svc->vision->put_media(bytes), bytes.size()));
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
    } catch (const std::exception& e) {
        log_line(std::string("an upload could not be kept: ") + e.what());
        x.reply(500, error_json(std::string("the upload could not be kept: ") + e.what(), "server_error"));
    }
}

/// POST /v1/media/check: whether a request would read a video, as it reads its last turn's: the body {"url",
/// "video_start"?, "video_end"?}, the video's URL and part as a request names them, answers {"object": "media", "url",
/// "bytes"} (the size of the file the server reads, where it reads one), else a 400 saying why, "code":
/// "media_unreadable" where the server does not read the file the URL names (none there, a path it may not read, an
/// upload it no longer has): a client then tries another way (a share's path, an upload), where any other refusal
/// (the part, the file's video) holds for every way
void post_media_check(Exchange& x, const std::string& body) {
    json req;
    if (!py_loads(body.empty() ? "{}" : body, req) || !req.is_object() || !jget(req, "url").is_string()) {
        x.reply(400, error_json("the body must be a JSON object with the video's \"url\" (and its part's "
                                "\"video_start\" and \"video_end\", seconds, where it names one)",
                                "invalid_request_error"));
        return;
    }
    json item = {{"type", "video"}, {"source", req["url"]}};
    copy_video_range(req, item);
    try {
        x.no_local_images(json::array({{{"role", "user"}, {"content", json::array({item})}}}));
        const std::shared_ptr<VideoJob> job = x.svc->plan_video_part(item, false);
        json out = {{"object", "media"}, {"url", req["url"]}};
        if (job->file != nullptr && job->file->bytes > 0) out["bytes"] = job->file->bytes;
        x.reply(200, out);
    } catch (const MediaUnreadable& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error", "media_unreadable"));
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
    } catch (const std::exception& e) {
        log_line(std::string("a video could not be checked: ") + e.what());
        x.reply(500, error_json(std::string("the video could not be checked: ") + e.what(), "server_error"));
    }
}

}   // namespace

namespace {

/// what a router answers a request naming no model it serves: the name asked and the ones it has, as one message
std::string unknown_model_text(const ModelRouter& r, const std::string& asked) {
    std::string names;
    for (const std::string& n : r.names()) names += (names.empty() ? "" : ", ") + n;
    return (asked.empty() ? std::string("no model was named") : "unknown model \"" + asked + "\"") +
           ". This server serves: " + names + ".";
}

/// a routed server's answer to a request naming no model it serves: a completion-shaped reply saying so, not an
/// error - nothing was leased and the loaded model was not touched (the router's own message, as agreed).
/// (json::object inside json::array: without it, a list of one object is read as the object's pairs, each an array)
void unknown_model_reply(Exchange& x, const std::string& path, const std::string& asked, const std::string& text) {
    const std::string id = random_hex(24);
    if (path == "/v1/messages") {
        x.reply(200, {{"id", "msg_" + id},
                      {"type", "message"},
                      {"role", "assistant"},
                      {"model", asked},
                      {"content", json::array({json::object({{"type", "text"}, {"text", text}})})},
                      {"stop_reason", "end_turn"},
                      {"stop_sequence", nullptr},
                      {"usage", {{"input_tokens", 0}, {"output_tokens", 0}}}});
        return;
    }
    if (path == "/v1/responses") {
        const json part = {{"type", "output_text"}, {"text", text}, {"annotations", json::array()}};
        x.reply(200, {{"id", "resp_" + id},
                      {"object", "response"},
                      {"status", "completed"},
                      {"model", asked},
                      {"output", json::array({json::object({{"id", "msg_" + id},
                                                            {"type", "message"},
                                                            {"role", "assistant"},
                                                            {"status", "completed"},
                                                            {"content", json::array({part})}})})},
                      {"usage", {{"input_tokens", 0}, {"output_tokens", 0}, {"total_tokens", 0}}}});
        return;
    }
    x.reply(200, {{"id", "chatcmpl-" + id},
                  {"object", "chat.completion"},
                  {"created", (int64_t) now_s()},
                  {"model", asked},
                  {"choices", json::array({json::object({{"index", 0},
                                                         {"message", {{"role", "assistant"}, {"content", text}}},
                                                         {"finish_reason", "stop"}})})},
                  {"usage", {{"prompt_tokens", 0}, {"completion_tokens", 0}, {"total_tokens", 0}}}});
}

/// a routed server's answer to a request whose turn was refused: the queue full or the wait's deadline (a 429, as the
/// one-model server's queue is), the model that did not load (a 503 saying why), or the server stopping
void join_refused_reply(Exchange& x, const JoinResult& jr, const std::string& model) {
    if (jr.outcome == JoinOutcome::kQueueFull || jr.outcome == JoinOutcome::kTimeout) {
        const std::string why =
            jr.error.empty() ? "the server is busy: request model \"" + model + "\" again later" : jr.error;
        x.reply(429,
                error_json(why, "rate_limit_error",
                           jr.outcome == JoinOutcome::kQueueFull ? "queue_full" : "queue_wait_timeout"),
                json::object(), 1);
        return;
    }
    const std::string why = jr.error.empty() ? "model \"" + model + "\" did not load" : jr.error;
    log_line("503: model \"" + model + "\" did not load: " + why);
    x.reply(503, error_json(why, "server_error", "model_load_failed"));
}

}   // namespace

void do_post(Service* sp, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    auto xp = std::make_shared<Exchange>(sp, server, req, res);
    Exchange& x = *xp;
    if (!x.authorized()) return;
    std::string path = x.path;   // issue #55: Claude Code posts /v1/messages?beta=true
    if (kV1V1.count(path)) path = kV1V1.at(path);
    x.path = path;
    if (starts_with(path, "/v1/") && x.foreign_page(path != "/v1/media")) return;
    // a routed server: nothing is bound yet. Every path below that needs a model resolves it here, once
    if (sp == nullptr && server.router() != nullptr) {
        ModelRouter& router = *server.router();
        const auto bind_loaded = [&] {
            const int cur = router.current();
            const std::shared_ptr<Service> loaded = cur >= 0 ? router.service(cur) : nullptr;
            if (loaded == nullptr) return false;
            // the loaded model alone: the shared_ptr keeps its Service alive past a concurrent swap's unload
            x.bind_model(loaded, nullptr);
            return true;
        };
        // these name no model: they use the loaded one (POST /v1/media, /settings, /config ...)
        const bool model_less = path == "/v1/media" || path == "/v1/media/check" || path == "/settings" ||
                                path == "/config" || path == "/api/cache-exclusions" || path == "/lora-adapters" ||
                                path == kPromptTitlePath || path == kConversationNamePath || path == kCacheDeletePath;
        if (path == "/api/switch-model") {   // the dashboard's model picker: load this model now (the router's swap)
            if (!x.control_body() || !x.own_page("the model can be switched")) return;
            json body;
            std::string err;
            if (!py_loads(req.body.empty() ? "{}" : req.body, body, &err)) {
                x.reply(400, error_json(err, "invalid_request_error"));
                return;
            }
            const std::string asked = jstr(body, "model");
            const int idx = router.resolve(asked);
            if (idx < 0) {
                x.reply(400, error_json(unknown_model_text(router, asked), "invalid_request_error", "model_not_found"));
                return;
            }
            JoinResult jr = router.join(idx, nullptr);
            if (jr.outcome != JoinOutcome::kGranted) {
                join_refused_reply(x, jr, router.id(idx));
                return;
            }
            jr.lease.release();   // loaded, nothing running: the next request naming it is granted at once
            x.reply(200, {{"status", "loaded"}, {"model", router.id(idx)}});
            return;
        }
        if (path == "/load" || path == "/unload" || path == "/v1/load" || path == "/v1/unload") {
            // a routed server loads a model when a request names it: no explicit load or unload endpoint
            x.reply(400, error_json("this server loads models on demand: name one in a request (there is no load or "
                                    "unload endpoint)",
                                    "invalid_request_error", "routed_model"));
            return;
        }
        if (model_less) {
            if (!bind_loaded()) {
                x.reply(503, error_json("no model is loaded; send a request naming one", "server_error", "no_model"));
                return;
            }
        } else {
            json body;
            std::string err;
            if (!py_loads(req.body.empty() ? "{}" : req.body, body, &err)) {
                x.reply(400, error_json(err, "invalid_request_error"));
                return;
            }
            if (!body.is_object()) {
                x.reply(400, error_json("send a JSON object", "invalid_request_error"));
                return;
            }
            const std::string asked = jstr(body, "model");
            const int idx = router.resolve(asked);
            if (idx < 0) {   // a router message, not a completion: nothing is leased, the loaded model stays
                const std::string text = unknown_model_text(router, asked);
                if (path == "/v1/chat/completions" || path == "/v1/messages" || path == "/v1/responses")
                    unknown_model_reply(x, path, asked, text);
                else x.reply(400, error_json(text, "invalid_request_error", "model_not_found"));
                return;
            }
            JoinResult jr = router.join(idx, nullptr);
            if (jr.outcome != JoinOutcome::kGranted) {
                join_refused_reply(x, jr, router.id(idx));
                return;
            }
            const std::shared_ptr<Service> bound = router.service(idx);
            if (bound == nullptr) {   // the lease goes back with x
                x.reply(503, error_json("the model has no service", "server_error", "no_model"));
                return;
            }
            if (jr.waited_s >= 1.0)   // (a swap waited on: said, so a slow answer is not taken for a slow model)
                log_line("model \"" + router.id(idx) + "\" ready after " + std::to_string((int) (jr.waited_s + 0.5)) +
                         " s of queueing (a swap underway)");
            x.bind_model(bound, std::make_shared<ModelLease>(std::move(jr.lease)));
        }
    }
    if (x.svc == nullptr) {   // no model, no router: nothing can be served
        x.reply(503, error_json("no model is loaded", "server_error", "no_model"));
        return;
    }
    Service& svc = *x.svc;
    if (path == "/v1/media") {
        post_media(x, req.body);
        x.finish();
        return;
    }
    if (path == "/v1/media/check") {
        post_media_check(x, req.body);
        x.finish();
        return;
    }
    if (path == "/settings") {
        post_settings(x);
        return;
    }
    if (path == "/config") {
        post_config(x);
        return;
    }
    if (path == kPromptTitlePath) {   // set the conversation's stored title: {"hash", "title"}
        if (!x.control_body() || !x.own_page("prompt titles can be set")) return;
        prompt_title(x, svc, true);
        return;
    }
    if (path == kConversationNamePath) {   // set the conversation's display name: {"hash", "name"}
        if (!x.control_body() || !x.own_page("conversations can be named")) return;
        conversation_name(x, svc);
        return;
    }
    if (path == kCacheDeletePath) {   // the conversation's permanent deletion: {"hash"}
        if (!x.control_body() || !x.own_page("conversations can be deleted from the cache")) return;
        cache_delete(x, svc);
        return;
    }
    if (path == "/api/cache-exclusions") {   // the conversation cache's deletion list: {"add": id} / {"remove": id}
        if (!x.control_body() || !x.own_page("conversations can be deleted from the cache")) return;
        try {
            json body;
            std::string err;
            if (!py_loads(req.body.empty() ? "{}" : req.body, body, &err)) throw RequestError(err);
            const std::string id = jstr(body, "add").empty() ? jstr(body, "remove") : jstr(body, "add");
            if (!exclusion_id_valid(id)) throw RequestError("a conversation id is 1-128 letters, digits, - _ . ~");
            if (svc.spill_dir.empty())
                throw RequestError("this run has no conversation cache (no --conversation-spill-dir)");
            std::vector<std::string> lines = read_cache_exclusions(svc);
            auto present = [&] { return std::find(lines.begin(), lines.end(), id) != lines.end(); };
            const bool add = jstr(body, "remove").empty();
            if (add && !present()) lines.push_back(id);
            else if (!add && present()) lines.erase(std::remove(lines.begin(), lines.end(), id), lines.end());
            write_cache_exclusions(svc, lines);
            if (!add) {
                std::lock_guard<std::mutex> lk(svc.cache_del_mu_);
                svc.cache_del_queued_.erase(id);
            }
            x.reply(200, {{"status", "ok"}, {"excluded", lines}});
        } catch (const std::exception& e) {
            x.reply(400, error_json(e.what(), "invalid_request_error"));
        }
        return;
    }
    if (path == "/unload" || path == "/load") {
        if (!x.control_body()) return;
        // JSON from Lamina's own page only, as /settings: else a plain form POST from any site unloads the model
        if (!x.own_page("the model can be loaded or unloaded")) return;
        if (path == "/unload") {   // give the GPU back now (between requests)
            try {
                const double wait_s = unload_wait(x.param("wait"), Service::kUnloadWaitS);
                const UnloadResult r = wait_s ? svc.unload_waiting(wait_s) : svc.unload();
                x.reply(r == UnloadResult::kBusy ? 409 : 200, {{"status", unload_result_name(r)}});
            } catch (const EngineStuck& e) {
                x.reply(503, error_json(e.what(), "server_error"));
            }
        } else {   // load now, e.g. ahead of a request
            try {
                svc.load();
                x.reply(200, {{"status", "loaded"}});
            } catch (const GpuBusy& e) {
                x.reply(503, error_json(e.what(), "server_error"),
                        e.retry_after ? json{{"Retry-After", e.retry_after}} : json::object());
            }
        }
        return;
    }
    if (path == "/lora-adapters") {   // llama.cpp's: [{"id": N, "scale": X}, ...], the adapters left out at 0
        if (!x.control_body() || !x.own_page("the LoRA adapters' scales can be set")) return;
        try {
            json body;
            std::string err;
            if (!py_loads(req.body.empty() ? "[]" : req.body, body, &err)) throw RequestError(err);
            svc.set_lora(body);
            x.reply(200, {{"success", true}});
        } catch (const std::invalid_argument& e) {
            x.reply(400, error_json(e.what(), "invalid_request_error"));
        }
        return;
    }
    try {
        if (path == "/v1/chat/completions" || path == "/v1/messages" || path == "/v1/responses") {
            const auto r = svc.reserve_inference();
            if (!r) {
                x.reply(503,
                        error_for(path, "this instance is draining; retry against the next instance", "server_error",
                                  "server_draining"),
                        json::object(), 1);
                return;
            }
            if (!*r) {
                x.reply(429,
                        path == "/v1/responses"
                            ? responses::error_body("the inference admission limit is full; retry later",
                                                    "server_error", nullptr, "admission_full")
                            : json{{"error",
                                    {{"type", "rate_limit_error"},
                                     {"code", "admission_full"},
                                     {"message", "the inference admission limit is full; retry later"}}}},
                        json::object(), 1);
                return;
            }
            x.reserved = true;
        }
        json body;
        std::string err;
        if (!py_loads(req.body.empty() ? "{}" : req.body, body, &err)) throw RequestError(err);
        if (!body.is_object()) throw RequestError("send a JSON object");
        if (starts_with(path, "/v1/responses/")) {   // retrieve/delete/cancel/compact: nothing is stored
            x.reply(404,
                    responses::error_body("this server keeps no responses (stateless); send the whole conversation to "
                                          "POST /v1/responses",
                                          "invalid_request_error", nullptr, "not_found"));
            x.finish();
            return;
        }
        if (path == "/v1/load" || path == "/v1/unload") {
            if (!x.own_page("the model can be loaded or unloaded")) {
                x.finish();
                return;
            }
            if (!body["model"].is_null() && body["model"] != svc.model) {
                x.reply(404, error_json("model not found"));
                x.finish();
                return;
            }
            std::string result;
            if (path == "/v1/unload") {
                const double wait_s = unload_wait(x.param("wait"), Service::kUnloadWaitS);
                const UnloadResult r = wait_s ? svc.unload_waiting(wait_s) : svc.unload();
                if (r == UnloadResult::kBusy) throw ModelBusy("a request is running or queued");
                result = unload_result_name(r);
            } else {
                if (!svc.load_idle()) throw ModelBusy("a request is running or queued");
                result = "loaded";
            }
            json out = {{"status", result}};
            const json st = svc.v1_status();
            for (auto it = st.begin(); it != st.end(); ++it) out[it.key()] = it.value();
            x.reply(200, out);
            x.finish();
            return;
        }
        if (path == "/v1/chat/completions" || path == "/v1/messages" || path == "/v1/responses" || path == "/v1/choose")
            x.record = svc.begin_request(path, body);
        if (path == "/v1/responses") post_responses(xp, std::move(body));
        else if (path == "/v1/chat/completions") post_openai(xp, std::move(body));
        else if (path == "/v1/messages") post_anthropic(xp, std::move(body));
        else if (path == "/v1/messages/count_tokens") post_count_tokens(x, std::move(body));
        else if (path == "/tokenize") post_tokenize(x, body);
        else if (path == "/detokenize") post_detokenize(x, body);
        else if (path == "/apply-template") post_apply_template(x, std::move(body));
        else if (path == "/v1/choose") post_choose(x, body);
        else if (path == "/v1/images/generations") post_images(x, body);
        else x.reply(404, error_json("not found"));
    } catch (...) {
        const Failure f = current_failure();
        if (f.kind == Failure::Kind::kOther || (f.kind == Failure::Kind::kMalformed && x.streaming)) throw;
        x.fail(server_error_answer(f, path));
    }
    if (!x.streaming) x.finish();
}

}   // namespace lamina
