// engines/glimmer-turbo/probe.cpp - drives an engine DLL through the socket without Lamina: the first checks of a new
// engine or a new turbo version. socket-probe <dll> <gpu> <ids file> <steps> [engine options...]; steps, by commas:
// gen (the ids, 400 tokens), short (the same, 64), more (the ids and the last answer, and 'more' again), save, drop,
// load, reload, cancel, mem.
#include "lamina/engine_socket.h"

#include <windows.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Run {
    std::vector<int32_t> out;
    Clock::time_point t0, first;
    int stop_after = 0;
};

static void on_log(void*, int32_t level, const char* t) { std::printf("  log %d: %s\n", level, t); }
static void on_fault(void*, const char* t) {
    std::printf("FAULT %s\n", t);
    std::fflush(stdout);
}

static void mem(const char* gpu) {
    std::fflush(stdout);
    const std::string c = std::string("nvidia-smi --query-gpu=memory.used --format=csv,noheader -i ") + gpu;
    std::system(c.c_str());
}

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    SetEnvironmentVariableA("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    HMODULE dll = LoadLibraryExA(argv[1], nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!dll) return std::printf("no DLL: %lu\n", GetLastError()), 1;
    auto entry = reinterpret_cast<lamina_engine_entry_fn>(GetProcAddress(dll, LAMINA_ENGINE_ENTRY));
    const lamina_engine_api* api = entry ? entry(LAMINA_ENGINE_ABI) : nullptr;
    if (!api) return std::printf("no entry\n"), 1;
    std::printf("%s %s\n", api->name, api->version);

    std::vector<int32_t> ids;
    std::ifstream f(argv[3]);
    for (int32_t id; f >> id;) ids.push_back(id);
    std::vector<int32_t> chat = ids;
    std::vector<uint8_t> block;

    lamina_engine_host host{sizeof host, nullptr, on_log, on_fault, nullptr};
    std::vector<const char*> args(argv + 5, argv + argc);
    lamina_engine_config cfg{sizeof cfg, int32_t(args.size()), args.data(), 0, nullptr, std::atoi(argv[2])};
    lamina_engine* e = nullptr;
    char err[1024] = "";
    const auto load = [&] {
        const auto t = Clock::now();
        if (api->load(&host, &cfg, &e, err, sizeof err)) return std::printf("load failed: %s\n", err), false;
        lamina_engine_info i{sizeof i};
        api->info(e, &i);
        std::printf("loaded in %.1f s, context %lld, %d stop ids, GPU ", ms(t) / 1000, (long long) i.context,
                    i.n_stop_ids);
        mem(argv[2]);
        return true;
    };
    const auto gen = [&](const std::vector<int32_t>& in, int n, int stop_after) {
        Run run;
        run.t0 = Clock::now();
        run.stop_after = stop_after;
        lamina_engine_request r{};
        r.size = sizeof r;
        r.ids = in.data(), r.n_ids = int64_t(in.size()), r.max_new = n;
        r.temperature = 1.0f, r.top_p = 0.95f, r.top_k = 64, r.repeat_penalty = 1.0f;
        r.has_seed = 1, r.seed = 7, r.user = &run;
        r.on_token = [](void* u, int32_t id) -> int32_t {
            auto& x = *static_cast<Run*>(u);
            if (x.out.empty()) x.first = Clock::now();
            x.out.push_back(id);
            return !x.stop_after || int(x.out.size()) < x.stop_after;
        };
        lamina_engine_result res{sizeof res};
        if (api->generate(e, &r, &res, err, sizeof err)) return std::printf("gen failed: %s\n", err), run.out;
        std::printf("prompt %lld (reused %lld) %.0f ms, first token %.0f ms; %lld tokens (%zu got) %.0f ms = %.1f tok/s, "
                    "drafts %lld/%lld, finish %d\n  ids:", (long long) res.prompt, (long long) res.reused, res.prompt_ms,
                    std::chrono::duration<double, std::milli>(run.first - run.t0).count(), (long long) res.generated,
                    run.out.size(), res.decode_ms, res.decode_ms > 0 ? res.generated * 1000.0 / res.decode_ms : 0,
                    (long long) res.drafts_accepted, (long long) res.drafts_offered, res.finish);
        for (size_t i = 0; i < run.out.size() && i < 12; ++i) std::printf(" %d", run.out[i]);
        std::printf("\n");
        return run.out;
    };
    if (!load()) return 1;
    std::stringstream steps(argv[4]);
    for (std::string s; std::getline(steps, s, ',');) {
        std::printf("== %s\n", s.c_str());
        const auto t = Clock::now();
        uint64_t bytes = 0;
        if (s == "gen" || s == "short") {
            chat = ids;
            const auto o = gen(ids, s == "gen" ? 400 : 64, 0);
            chat.insert(chat.end(), o.begin(), o.end());
        } else if (s == "more") {
            const auto o = gen(chat, 200, 0);
        } else if (s == "cancel") {
            gen(ids, 400, 20);
        } else if (s == "save") {
            if (api->kv_size(e, &bytes, nullptr, err, sizeof err)) std::printf("size failed: %s\n", err);
            block.resize(bytes);
            const double sized = ms(t);
            if (api->kv_get(e, block.data(), block.size(), &bytes, err, sizeof err))
                std::printf("get failed: %s\n", err);
            std::printf("got %.1f MiB in %.0f ms (its size: %.0f ms)\n", bytes / 1048576.0, ms(t) - sized, sized);
        } else if (s == "load") {
            if (api->kv_set(e, block.data(), block.size(), err, sizeof err)) std::printf("set failed: %s\n", err);
            std::printf("set in %.0f ms\n", ms(t));
        } else if (s == "drop") {
            api->kv_clear(e);
        } else if (s == "mem") {
            mem(argv[2]);
        } else if (s == "reload") {
            api->unload(e);
            std::printf("unloaded in %.0f ms, GPU ", ms(t));
            mem(argv[2]);
            if (!load()) return 1;
        }
        std::fflush(stdout);
    }
    api->unload(e);
    std::printf("unloaded, GPU ");
    mem(argv[2]);
    return 0;
}
