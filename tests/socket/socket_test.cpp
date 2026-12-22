// tests/socket/socket_test.cpp - the engine socket's path (src/socket) with an engine that computes nothing
// (fake_engine.cpp): its lines, a conversation put aside and brought back from RAM and from disk, pictures, a STOP, an
// engine's refusal, failure and fault.
#include "../server/check.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/socket/engine.hpp"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;

/// The path on a thread of its own, its lines through this
class Engine {
public:
    explicit Engine(std::vector<std::string> args) : args_(std::move(args)) {
        lamina::program::ServeIo io;
        io.in_process = true;
        io.read_line = [this](std::string& l) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return ended_ || !in_.empty(); });
            if (in_.empty()) return false;
            l = std::move(in_.front());
            in_.pop_front();
            return true;
        };
        io.end_input = [this] {
            const std::lock_guard<std::mutex> lk(mu_);
            ended_ = true;
            cv_.notify_all();
        };
        io.write = [this](std::string_view text) {
            const std::lock_guard<std::mutex> lk(mu_);
            for (const char c : text) {
                if (c != '\n') {
                    part_ += c;
                    continue;
                }
                out_.push_back(std::move(part_));
                part_.clear();
            }
            cv_.notify_all();
        };
        lamina::program::set_serve_io(io);
        thread_ = std::thread([this] {
            std::vector<char*> argv;
            for (std::string& a : args_) argv.push_back(a.data());
            const int rc = lamina::socket::run(int(argv.size()), argv.data(), "fake", "the test's model");
            const std::lock_guard<std::mutex> lk(mu_);
            rc_ = rc;
            done_ = true;
            cv_.notify_all();
        });
    }
    ~Engine() { end(); }

    void send(const std::string& line) {
        const std::lock_guard<std::mutex> lk(mu_);
        in_.push_back(line);
        cv_.notify_all();
    }
    /// The next line that starts with `word`, the ones before it dropped; "" when none came
    std::string until(const std::string& word) {
        std::unique_lock<std::mutex> lk(mu_);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        for (;;) {
            while (!out_.empty()) {
                std::string l = std::move(out_.front());
                out_.pop_front();
                if (l.rfind("T ", 0) == 0) tokens.push_back(std::stoi(l.substr(2)));
                if (l.rfind("RESUME ", 0) == 0) resumed = std::stoll(l.substr(7));
                if (l.rfind(word, 0) == 0) return l;
            }
            if (done_ || cv_.wait_until(lk, deadline) == std::cv_status::timeout) return "";
        }
    }
    /// A request to its DONE (or ERR); `tokens` and `resumed` are its own
    std::string ask(const std::string& line, const std::string& word = "DONE") {
        tokens.clear();
        resumed = 0;
        send(line);
        return until(word);
    }
    int end() {
        if (thread_.joinable()) {
            send("QUIT");
            thread_.join();
        }
        return rc_;
    }
    std::vector<int> tokens;
    long long resumed = 0;

private:
    std::vector<std::string> args_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::string> in_, out_;
    std::string part_;
    bool ended_ = false, done_ = false;
    int rc_ = -1;
    std::thread thread_;
};

/// `n` ids from `first` on, and `last`
std::string ids(int n, int first, int last) {
    std::string s;
    for (int i = 0; i < n; ++i) s += std::to_string(10 + (first + i) % 60) + ",";
    return s + std::to_string(last);
}

void picture(const fs::path& file, int w, int h, int places, uint8_t first, uint8_t last) {
    const int32_t head[4] = {0x31505653, w, h, places};
    std::vector<uint8_t> px(size_t(w * h * 3), 0);
    px.front() = first;
    px.back() = last;
    std::ofstream f(file, std::ios::binary);
    f.write(reinterpret_cast<const char*>(head), sizeof head);
    f.write(reinterpret_cast<const char*>(px.data()), std::streamsize(px.size()));
}

}   // namespace

int main() {
    const fs::path dir =
        fs::temp_directory_path() /
        ("lamina-socket-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const std::string model = (dir / "model.gguf").string();
    std::ofstream(model, std::ios::binary) << std::string(4096, 'm');
    std::vector<std::string> args = {"lamina-socket",
                                     "--serve",
                                     "--engine-library",
                                     LAMINA_FAKE_ENGINE,
                                     "--native",
                                     model,
                                     "--vision",
                                     "--conversation-cache-mib",
                                     "64",
                                     "--conversation-cache-min-tokens",
                                     "100",
                                     "--conversation-spill-mib",
                                     "64",
                                     "--conversation-spill-dir",
                                     (dir / "saved").string()};
    const std::string a = "chat=0123abcd ", b = "chat=4567cdef ";
    {
        Engine e(args);
        CHECK(e.until("INFO") == "INFO engine=fake engine_version=1");
        CHECK(e.until("READY") == "READY 4096 stop eos=2");

        // an answer, and the conversation going on in the engine
        CHECK(!e.ask("GEN 5 " + a + ids(300, 0, 20)).empty());
        CHECK((e.tokens == std::vector<int>{10, 11, 12, 13, 14}) && e.resumed == 0);
        CHECK(!e.ask("GEN 5 " + a + ids(300, 0, 20) + ",10,11,12,13,14,30").empty());
        CHECK(e.resumed == 306);
        // another one takes its place; the first comes back whole from RAM
        CHECK(!e.ask("GEN 3 " + b + ids(200, 7, 21)).empty());
        CHECK(e.resumed == 0);
        CHECK(!e.ask("GEN 3 " + a + ids(300, 0, 20) + ",10,11,12,13,14,30,10,11,12,13,14,31").empty());
        CHECK(e.resumed == 312);
        // a title's request leaves nothing behind and takes nothing away
        CHECK(!e.ask("GEN 2 utility=1 " + ids(50, 3, 22)).empty());
        CHECK(!e.ask("GEN 3 " + b + ids(200, 7, 21) + ",10,11,12,32").empty());
        CHECK(e.resumed == 204);

        // pictures: their places, and their pixels at them
        CHECK(e.ask("PICTURE 3 2", "PLACES") == "PLACES 6");
        CHECK(e.ask("PICTURE 0 2", "ERR").rfind("ERR expected PICTURE", 0) == 0);
        const fs::path one = dir / "one.sve", two = dir / "two.sve", list = dir / "list.txt";
        picture(one, 3, 2, 6, 41, 42);
        picture(two, 1, 4, 4, 43, 44);
        std::ofstream(list, std::ios::binary) << "SVL1\n" << one.string() << "\n" << two.string() << "\n";
        const std::string pads = "90,90,90,90,90,90,", more = "90,90,90,90,";
        CHECK(!e.ask("GENI 9 img_keys=a1 " + one.string() + " 11,12," + pads + "13").empty());
        CHECK((e.tokens == std::vector<int>{12, 16, 13, 12, 51, 52, 2}));
        CHECK(!e.ask("GENI 20 img_keys=a1,b2 " + list.string() + " 11,12," + pads + "13," + more + "14").empty());
        CHECK((e.tokens == std::vector<int>{12, 16, 13, 12, 51, 52, 19, 14, 11, 14, 53, 54, 2}));
        CHECK(e.ask("GENI 9 img_keys=a1 " + one.string() + " 11," + more + "13", "ERR").find("do not match") !=
              std::string::npos);
        CHECK(e.ask("GENI 9 img_keys=a1,b2 " + list.string() + " 11," + pads + "13", "ERR").find("do not match") !=
              std::string::npos);

        // what it does not do, a wrong line, the engine's own failure: said, and the next request runs
        CHECK(e.ask("LEND 0 1000", "ERR").rfind("ERR no loan: ", 0) == 0);
        CHECK(e.ask("UNLEND", "UNLENT") == "UNLENT");
        CHECK(!e.ask("HELLO", "ERR").empty());
        CHECK(!e.ask("GEN 5 11,12,1000", "ERR").empty());
        CHECK(e.ask("GEN 5 11,12,98", "ERR") == "ERR it was asked to fail");
        CHECK(!e.ask("GEN 5 11,12,13").empty() && e.tokens.size() == 5);

        // STOP ends an answer
        e.send("GEN 1000 11,12,97");
        CHECK(!e.until("T ").empty());
        e.send("STOP");
        CHECK(e.until("DONE").find("cancel") != std::string::npos);
        CHECK(e.end() == 0);
    }
    {   // a new start: the conversation comes from the disk
        Engine e(args);
        CHECK(!e.until("READY").empty());
        CHECK(!e.ask("GEN 3 " + a + ids(300, 0, 20) + ",10,11,12,13,14,33").empty());
        CHECK(e.resumed == 306);
        // a fault ends the path with its own exit code, at once
        CHECK(e.ask("GEN 5 11,12,99", "FAULT") == "FAULT a fault it was asked for");
        CHECK(e.end() > 0);
    }
    {   // a refusal to load, and a missing engine
        std::vector<std::string> no = args;
        no.push_back("--refuse");
        CHECK(Engine(no).end() == 1);
        args[3] = (dir / "none.dll").string();
        CHECK(Engine(args).end() == 1);
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("socket_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
