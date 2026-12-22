// tests/server/model_router_test.cpp - the one-loaded-model router (src/server/model_router.hpp): a request for
// another model swaps when the loaded model's requests end; a batch is granted at once; a failed load answers its
// waiters and the next request retries; the queue's limits; a waiting request never unloads anything (CPU only,
// no engine: the load hook is a lambda).
#include "check.hpp"
#include "config.hpp"
#include "model_router.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace lamina;

namespace {

std::vector<ModelSpec> two() { return {{"alpha", {"a2"}}, {"beta", {}}}; }

/// the load hook: records what it built and ended, in order; may fail one model
struct Loader {
    std::vector<std::string> log;
    int fail_for = -1;
    int calls = 0;
    std::shared_ptr<ModelHandle> operator()(int i) {
        ++calls;
        log.push_back("load " + std::to_string(i));
        if (i == fail_for) throw std::runtime_error("weights missing");
        auto h = std::make_shared<ModelHandle>();
        h->unload = [this, i] { log.push_back("unload " + std::to_string(i)); };
        return h;
    }
};

}   // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    {   // a master config's "args": every model's, under its profile's own; an entry's "args" over both
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "lamina-model-router-test-args";
        fs::create_directories(dir);
        const fs::path prof = dir / "nano.json";
        {
            std::ofstream f(prof, std::ios::binary | std::ios::trunc);
            f << R"({"engine": "mock", "model_name": "nano", "args": {"max-context": 262144, "kv": "fp8"}})";
        }
        auto opt = [](const json& args, const std::string& flag) -> std::string {
            for (size_t i = 0; i + 1 < args.size(); ++i)
                if (args[i] == flag) return args[i + 1].get<std::string>();
            return "";
        };
        const json master = {{"args", json::array({"--kv", "bf16", "--drafts-per-step", "1"})},
                             {"models", json::array({prof.string(),
                                                     {{"config", prof.string()},
                                                      {"name", "nano-700k"},
                                                      {"args", {{"max-context", 700000}}},
                                                      {"log", "700k.log"}},
                                                     {{"name", "inline"},
                                                      {"config", {{"engine", "mock"}, {"args", {{"kv", "q8_0"}}}}}}})}};
        const std::vector<ModelEntry> es = read_models(master);
        CHECK(es.size() == 3);
        CHECK(opt(es[0].cfg["args"], "--max-context") == "262144");   // the profile's own
        CHECK(opt(es[0].cfg["args"], "--kv") == "fp8");               // the profile over the shared
        CHECK(opt(es[0].cfg["args"], "--drafts-per-step") == "1");    // the shared, where the profile is silent
        CHECK(es[1].spec.id == "nano-700k");
        CHECK(opt(es[1].cfg["args"], "--max-context") == "700000");   // the entry over the profile
        CHECK(es[1].spec.context == 700000);                          // what the model list shows
        CHECK(opt(es[1].cfg["args"], "--kv") == "fp8");
        CHECK(es[1].cfg["log"] == "700k.log");   // the entry's other settings over the profile's
        CHECK(es[1].spec.name.empty());          // a variant goes by its own name, not the profile's model_name
        CHECK(es[0].spec.name == "nano");
        CHECK(es[2].spec.id == "inline");   // a profile written in the entry, named
        CHECK(opt(es[2].cfg["args"], "--kv") == "q8_0");
        CHECK(opt(es[2].cfg["args"], "--drafts-per-step") == "1");
        bool refused = false;
        try {
            read_models({{"models", json::array({{{"config", {{"engine", "mock"}}}}})}});
        } catch (const ConfigError&) {
            refused = true;   // a profile in the entry without a name
        }
        CHECK(refused);
        fs::remove_all(dir);
    }

    {   // the load times: none before a model's first load; each load is remembered, kept in the file, read back
        namespace fs = std::filesystem;
        const fs::path file = fs::temp_directory_path() / "lamina-model-router-test-load-times.tsv";
        {
            std::ofstream seed(file, std::ios::binary | std::ios::trunc);
            seed << "beta\t2.0,4.0\nbad line\n\tno-id\n";
        }
        Loader l;
        ModelRouter r(two(), {[&l](int i) {
                          std::this_thread::sleep_for(std::chrono::milliseconds(120));
                          return l(i);
                      }});
        r.remember_load_times(file.string());
        CHECK(r.usual_load_s(0) == 0.0);   // never loaded
        CHECK(r.usual_load_s(1) == 3.0);   // the file's two loads
        CHECK(r.usual_load_s(7) == 0.0);
        CHECK(r.loading_elapsed_s() == 0.0);
        auto j = r.join(0);
        CHECK(j.outcome == JoinOutcome::kGranted);
        CHECK(r.usual_load_s(0) >= 0.1 && r.usual_load_s(0) < 5.0);
        CHECK(r.loading_elapsed_s() == 0.0);   // no swap runs now
        CHECK(r.expected_swap_s() == 0.0);
        j.lease.release();
        auto jb = r.join(1);   // a swap: alpha's stop is kept too, beta's start joins the file's two
        CHECK(jb.outcome == JoinOutcome::kGranted);
        CHECK(r.usual_load_s(1) > 2.0 && r.usual_load_s(1) < 3.0);
        jb.lease.release();
        std::string text;   // (the swap's thread writes the file just after it grants: a moment later)
        for (int tries = 0; tries < 100 && text.find("beta\t2.0,4.0,0.") == std::string::npos; ++tries) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            std::ifstream back(file, std::ios::binary);
            text.assign(std::istreambuf_iterator<char>(back), std::istreambuf_iterator<char>());
        }
        CHECK(text.find("alpha\t0.1\t0.0\n") == 0 || text.find("alpha\t0.2\t0.0\n") == 0);   // a load, a stop
        CHECK(text.find("beta\t2.0,4.0,0.1\t\n") != std::string::npos ||
              text.find("beta\t2.0,4.0,0.2\t\n") != std::string::npos);
        CHECK(text.find("bad") == std::string::npos);
        ModelRouter again(two(), {[&l](int i) { return l(i); }});
        again.remember_load_times(file.string());
        CHECK(again.usual_load_s(0) > 0.0);
        std::error_code ec;
        fs::remove(file, ec);
    }

    {   // one configured model: the only one a request can mean, its alias too; nothing is loaded until joined
        Loader l;
        ModelRouter r({{"only", {"alias"}}}, {[&l](int i) { return l(i); }});
        CHECK(r.resolve("only") == 0);
        CHECK(r.resolve("alias") == 0);
        CHECK(r.resolve("") == 0);   // a request that names none goes to the only one configured
        CHECK(r.resolve("nope") == -1);
        auto j = r.join(r.resolve(""));
        CHECK(j.outcome == JoinOutcome::kGranted && j.lease.valid());
        CHECK(j.lease.index() == 0);
        CHECK(r.current() == 0);
        CHECK(l.calls == 1);
        j.lease.release();
    }

    {   // two configured: nothing is loaded until asked; a request for another model swaps after the holder ends
        Loader l;
        ModelRouter r(two(), {[&l](int i) { return l(i); }});
        CHECK(r.current() == -1);
        CHECK(r.resolve("") == -1);   // several configured and none named: the caller's answer
        CHECK(r.resolve("a2") == 0);
        auto j0 = r.join(0);
        CHECK(j0.outcome == JoinOutcome::kGranted);
        CHECK(j0.lease.index() == 0);
        CHECK(r.current() == 0);
        {
            std::atomic<bool> done{false};
            JoinResult j1;
            std::thread t([&] {
                j1 = r.join(1);
                done = true;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            CHECK(!done.load());   // not swapped while model 0's request runs
            CHECK(r.current() == 0);
            CHECK(r.waiting() == 1);
            j0.lease.release();
            t.join();
            CHECK(done.load());
            CHECK(j1.outcome == JoinOutcome::kGranted);
            CHECK(j1.lease.index() == 1);
            CHECK(r.current() == 1);
            CHECK(r.swaps() == 2);
            CHECK(l.calls == 2);
            // the swap ends the old model before it starts the new one
            bool unload_first = false;
            for (size_t i = 0; i + 1 < l.log.size(); ++i)
                if (l.log[i] == "unload 0" && l.log[i + 1] == "load 1") unload_first = true;
            CHECK(unload_first);
            // a lease released twice costs nothing; a join for the loaded model is granted at once
            j1.lease.release();
            j1.lease.release();
            auto j1b = r.join(1);
            CHECK(j1b.outcome == JoinOutcome::kGranted);
            CHECK(j1b.waited_s == 0);
            j1b.lease.release();
        }
    }

    {   // a failed load answers its waiter with the reason and leaves nothing loaded; the next request retries
        Loader l;
        l.fail_for = 1;
        ModelRouter r(two(), {[&l](int i) { return l(i); }});
        auto j0 = r.join(0);
        CHECK(j0.outcome == JoinOutcome::kGranted);
        j0.lease.release();
        auto j1 = r.join(1);
        CHECK(j1.outcome == JoinOutcome::kLoadFailed);
        CHECK(j1.error.find("weights missing") != std::string::npos);
        CHECK(r.error(1).find("weights missing") != std::string::npos);
        CHECK(r.current() == -1);   // model 0 was ended to make room, and 1 did not start
        l.fail_for = -1;
        auto j1b = r.join(1);
        CHECK(j1b.outcome == JoinOutcome::kGranted);
        CHECK(r.error(1).empty());
        CHECK(r.current() == 1);
        j1b.lease.release();
    }

    {   // queue_timeout: a waiter whose swap cannot start gives up; the loaded model is untouched
        Loader l;
        ModelRouter r(two(), {[&l](int i) { return l(i); }}, std::nullopt, 0.3);
        auto j0 = r.join(0);
        CHECK(j0.outcome == JoinOutcome::kGranted);
        const double t0 = mono();
        auto j1 = r.join(1);   // model 0 is held: the swap cannot start, the wait gives up
        const double waited = mono() - t0;
        CHECK(j1.outcome == JoinOutcome::kTimeout);
        CHECK(waited >= 0.25 && waited < 2.0);
        CHECK(r.refused_timeout() == 1);
        CHECK(r.current() == 0);   // nothing was unloaded for a request that gave up
        CHECK(l.log.size() == 1);
        j0.lease.release();
    }

    {   // max_queue: a waiter over the limit is refused at once
        Loader l;
        ModelRouter r(two(), {[&l](int i) { return l(i); }}, 1);
        auto j0 = r.join(0);
        CHECK(j0.outcome == JoinOutcome::kGranted);
        JoinResult a, b;
        std::thread t1([&] { a = r.join(1); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(r.waiting() == 1);
        b = r.join(1);   // one waiter already: max_queue 1 refuses this one
        CHECK(b.outcome == JoinOutcome::kQueueFull);
        CHECK(r.refused_full() == 1);
        j0.lease.release();
        t1.join();
        CHECK(a.outcome == JoinOutcome::kGranted);
        a.lease.release();
    }

    if (fails) return 1;
    std::printf("model_router_test: ok\n");
    return 0;
}
