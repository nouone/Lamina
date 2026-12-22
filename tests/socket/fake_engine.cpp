// tests/socket/fake_engine.cpp - an engine for the socket's test (socket_test.cpp): it computes nothing and keeps to
// lamina/engine_socket.h. What it holds of a conversation is its token ids, so what it reuses shows what reached it.
#include "lamina/engine_socket.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define FAKE_EXPORT extern "C" __declspec(dllexport)
#else
#define FAKE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

struct lamina_engine {
    lamina_engine_host host{};
    std::vector<int32_t> held;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> faulted{false};
};

namespace {

// a prompt's last token says what the engine does with it; any other: it answers with max_new tokens
constexpr int32_t kStop = 2, kPicture = 90, kEndless = 97, kFail = 98, kFault = 99, kVocab = 100;
constexpr int32_t kStops[] = {kStop};
constexpr uint32_t kBlock = 0x454b4146;

int32_t say(char* err, size_t size, const char* text) {
    std::snprintf(err, size, "%s", text);
    return 1;
}

int32_t load(const lamina_engine_host* host, const lamina_engine_config* config, lamina_engine** out, char* err,
             size_t err_size) {
    for (int32_t i = 0; i < config->argc; ++i)
        if (std::strcmp(config->argv[i], "--refuse") == 0) return say(err, err_size, "it was asked to refuse");
    *out = new lamina_engine;
    (*out)->host = *host;
    host->log(host->user, LAMINA_LOG_INFO, "the fake engine is loaded");
    return 0;
}
void unload(lamina_engine* e) { delete e; }

int32_t info(lamina_engine*, lamina_engine_info* out) {
    out->context = 4096;
    out->vocab = kVocab;
    out->stop_ids = kStops;
    out->n_stop_ids = 1;
    out->picture_id = kPicture;
    return 0;
}

int32_t generate(lamina_engine* e, const lamina_engine_request* r, lamina_engine_result* out, char* err,
                 size_t err_size) {
    e->cancelled = false;
    const int32_t last = r->ids[r->n_ids - 1];
    if (last == kFail) return say(err, err_size, "it was asked to fail");
    if (last == kFault) {   // on a thread of the engine's, which stays there
        std::thread([e] {
            e->host.fault(e->host.user, "a fault\nit was asked for");
            e->faulted = true;
            for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
        }).detach();
        while (!e->faulted) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return say(err, err_size, "the engine had a fault");
    }
    int64_t same = 0;
    while (same < int64_t(e->held.size()) && same < r->n_ids - 1 && e->held[size_t(same)] == r->ids[same]) ++same;
    r->on_prompt(r->user, same, same, r->n_ids, 0.0);
    r->on_prompt(r->user, same, r->n_ids, r->n_ids, 1.0);
    e->held.assign(r->ids, r->ids + r->n_ids);
    out->finish = LAMINA_FINISH_LENGTH;
    out->prompt = r->n_ids;
    out->reused = same;
    out->prompt_ms = out->decode_ms = 1.0;
    // a picture: its place, its size and its first and last bytes are the answer, each 10 up (past the stop token)
    std::vector<int32_t> answer;
    for (int32_t i = 0; i < r->n_pictures; ++i) {
        const lamina_engine_picture& p = r->pictures[i];
        for (const int64_t v : {p.at, p.n, int64_t(p.width), int64_t(p.height), int64_t(p.rgb[0]),
                                int64_t(p.rgb[size_t(p.width) * size_t(p.height) * 3 - 1])})
            answer.push_back(int32_t(v + 10));
    }
    if (!answer.empty()) answer.push_back(kStop);
    for (int64_t i = 0; last == kEndless || i < r->max_new; ++i) {
        if (e->cancelled) {
            out->finish = LAMINA_FINISH_CANCEL;
            break;
        }
        const int32_t id = i < int64_t(answer.size()) ? answer[size_t(i)] : int32_t(10 + i % 50);
        ++out->generated;
        const bool on = r->on_token(r->user, id) != 0;
        if (id == kStop) {
            out->finish = LAMINA_FINISH_STOP;
            break;
        }
        e->held.push_back(id);
        if (!on) {
            out->finish = LAMINA_FINISH_CANCEL;
            break;
        }
        if (last == kEndless) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return 0;
}
void cancel(lamina_engine* e) { e->cancelled = true; }

int32_t kv_size(lamina_engine* e, uint64_t* bytes, int64_t* tokens, char*, size_t) {
    *bytes = sizeof kBlock + e->held.size() * sizeof(int32_t);
    if (tokens != nullptr) *tokens = int64_t(e->held.size());
    return 0;
}
int32_t kv_get(lamina_engine* e, void* data, uint64_t size, uint64_t* written, char* err, size_t err_size) {
    *written = sizeof kBlock + e->held.size() * sizeof(int32_t);
    if (size < *written) return say(err, err_size, "too little room");
    std::memcpy(data, &kBlock, sizeof kBlock);
    std::memcpy(static_cast<char*>(data) + sizeof kBlock, e->held.data(), e->held.size() * sizeof(int32_t));
    return 0;
}
int32_t kv_set(lamina_engine* e, const void* data, uint64_t size, char* err, size_t err_size) {
    uint32_t head = 0;
    e->held.clear();
    if (size >= sizeof head) std::memcpy(&head, data, sizeof head);
    if (head != kBlock) return say(err, err_size, "not a block of this engine's");
    e->held.resize(size_t(size - sizeof head) / sizeof(int32_t));
    std::memcpy(e->held.data(), static_cast<const char*>(data) + sizeof head, e->held.size() * sizeof(int32_t));
    return 0;
}
void kv_clear(lamina_engine* e) { e->held.clear(); }

int32_t picture_places(lamina_engine*, int32_t width, int32_t height, int64_t* places, char*, size_t) {
    *places = int64_t(width) * height;
    return 0;
}

const lamina_engine_api kApi = {sizeof(lamina_engine_api),
                                LAMINA_ENGINE_ABI,
                                "fake",
                                "1",
                                load,
                                unload,
                                info,
                                generate,
                                cancel,
                                kv_size,
                                kv_get,
                                kv_set,
                                kv_clear,
                                picture_places};

}   // namespace

FAKE_EXPORT const lamina_engine_api* lamina_engine_entry(uint32_t abi) {
    return abi == LAMINA_ENGINE_ABI ? &kApi : nullptr;
}
