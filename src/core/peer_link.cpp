// src/core/peer_link.cpp - peer access between the engine's GPUs (peer_link.hpp): --p2p's rules, the checks of the
// cards' copies (in a child process, kept per boot), the setting of each pair a path copies between.
#include "lamina/core/peer_link.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <utility>

#include "lamina/core/boot_cache.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/spawn.hpp"
#include "lamina/platform/text.hpp"

namespace lamina::core {
namespace {

using Clock = std::chrono::steady_clock;

constexpr PeerAccess kSettings[4] = {PeerAccess::none, PeerAccess::first, PeerAccess::second, PeerAccess::both};
// the check's process: a context on each of its cards and their copies (~1-2 s), with room for a slow start
constexpr double kProbeSeconds = 60.0;
// the check's copies: the links' wake before them (probe_gpus'), a small copy's best of 20 and a large one's of 3, in
// rounds of 3 while a round is 5% faster, 8 at most
constexpr double kWakeSeconds = 0.4;
constexpr int kSmallReps = 20, kLargeReps = 3, kMaxRounds = 8;
constexpr double kFaster = 1.05;

std::atomic<bool> g_answered{false};

// whether setting `s` gives the first card's context (side 0) or the second's (side 1) the other card's memory
bool gives(PeerAccess s, int side) {
    return s == PeerAccess::both || s == (side == 0 ? PeerAccess::first : PeerAccess::second);
}

using platform::lower;
using platform::trim;

// "0000:02:00.0" from the spellings CUDA and nvidia-smi give a bus id ("00000000:02:00.0", "02:00.0")
std::string bus_key(const std::string& id) {
    const std::string s = lower(trim(id));
    const size_t c1 = s.find(':');
    if (c1 == std::string::npos) return s;
    const size_t c2 = s.find(':', c1 + 1);
    std::string domain = "0000", rest = s;
    if (c2 != std::string::npos) {
        domain = s.substr(0, c1);
        rest = s.substr(c1 + 1);
    }
    while (domain.size() > 4 && domain[0] == '0') domain.erase(0, 1);
    while (domain.size() < 4) domain.insert(domain.begin(), '0');
    return domain + ":" + rest;
}

std::string bus_of(int dev) {
    char b[64] = {};
    if (cudaDeviceGetPCIBusId(b, (int) sizeof b, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    return bus_key(b);
}

std::string gpu_name(int dev) { return "GPU " + std::to_string(dev); }

// x's context to y's memory on or off (one already so is fine)
cudaError_t access(int x, int y, bool on) {
    cudaError_t e = cudaSetDevice(x);
    if (e != cudaSuccess) return e;
    e = on ? cudaDeviceEnablePeerAccess(y, 0) : cudaDeviceDisablePeerAccess(y);
    if (e == cudaErrorPeerAccessAlreadyEnabled || e == cudaErrorPeerAccessNotEnabled) {
        (void) cudaGetLastError();
        e = cudaSuccess;
    }
    if (e == cudaSuccess) vmm_peer(y, x, on);   // (y's virtual memory ranges too: theirs is cuMemSetAccess's)
    return e;
}

cudaError_t apply(int first, int second, PeerAccess s) {
    cudaError_t e = access(first, second, gives(s, 0));
    if (e == cudaSuccess) e = access(second, first, gives(s, 1));
    return e;
}

// ---- the check: a card's buffers, a copy's time, a copy checked

struct Side {
    int dev = -1;   // -1: none made
    DeviceBuffer src, dst;
    Stream st;
};

// seconds from the call to the copy's end, the best of `reps` (one before them not counted); with `rounds`, rounds of
// `reps` while a round beats the best by 5%, as a link can report its full rate before it copies at it
double best_time(const Side& from, const Side& to, size_t bytes, int reps, bool rounds, cudaError_t& err) {
    double best = 1e30;
    for (int round = 0; round < (rounds ? kMaxRounds : 1) && err == cudaSuccess; ++round) {
        double r_best = 1e30;
        for (int r = round == 0 ? -1 : 0; r < reps && err == cudaSuccess; ++r) {
            const auto t0 = Clock::now();
            err = cudaSetDevice(from.dev);
            if (err == cudaSuccess) err = cudaMemcpyPeerAsync(to.dst, to.dev, from.src, from.dev, bytes, from.st);
            if (err == cudaSuccess) err = cudaStreamSynchronize(from.st);
            if (r >= 0) r_best = std::min(r_best, std::chrono::duration<double>(Clock::now() - t0).count());
        }
        const bool faster = r_best < best / kFaster;
        best = std::min(best, r_best);
        if (!faster) break;
    }
    return best;
}

// a copy of kPeerLarge bytes from -> to checked word for word against what was written (`salt`: each check's own)
bool copy_right(const Side& from, const Side& to, std::vector<uint32_t>& out, std::vector<uint32_t>& back,
                uint32_t salt, cudaError_t& err) {
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t x = (uint32_t) i * 2654435761u ^ salt;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        out[i] = x;
    }
    err = cudaSetDevice(from.dev);
    if (err == cudaSuccess) err = cudaMemcpy(from.src, out.data(), kPeerLarge, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaSetDevice(to.dev);
    if (err == cudaSuccess) err = cudaMemset(to.dst, 0, kPeerLarge);
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaSetDevice(from.dev);
    if (err == cudaSuccess) err = cudaMemcpyPeerAsync(to.dst, to.dev, from.src, from.dev, kPeerLarge, from.st);
    if (err == cudaSuccess) err = cudaStreamSynchronize(from.st);
    if (err == cudaSuccess) err = cudaSetDevice(to.dev);
    if (err == cudaSuccess) err = cudaMemcpy(back.data(), to.dst, kPeerLarge, cudaMemcpyDeviceToHost);
    return err == cudaSuccess && std::memcmp(out.data(), back.data(), kPeerLarge) == 0;
}

// whether CUDA offers `x`'s context `y`'s memory
bool can_access(int x, int y) {
    int yes = 0;
    if (cudaDeviceCanAccessPeer(&yes, x, y) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return yes != 0;
}

// card `dev`'s side of the check, made on it: "" or why it has none (what was made of it given back)
std::string make_side(int dev, Side& s) {
    if (dev < 0) return "not found by its bus id";
    cudaError_t e = cudaSetDevice(dev);
    if (e == cudaSuccess && !s.src.alloc(kPeerLarge)) e = s.src.refusal();
    if (e == cudaSuccess && !s.dst.alloc(kPeerLarge)) e = s.dst.refusal();
    if (e == cudaSuccess && !s.st.create(cudaStreamNonBlocking)) e = s.st.refusal();
    if (e == cudaSuccess) {
        s.dev = dev;
        return {};
    }
    s = Side{};
    (void) cudaGetLastError();
    return std::string("CUDA: ") + cudaGetErrorString(e);
}

// Two cards by their places in a list of cards
using Places = std::pair<size_t, size_t>;

// the links of `pairs` woken: an idle card's link runs at PCIe 1.0 or 2.0 rates until a fraction of a second of
// copies raises its P-state (probe_gpus)
void wake_links(const std::vector<Side>& side, const std::vector<Places>& pairs) {
    cudaError_t wake = cudaSuccess;
    const auto w0 = Clock::now();
    while (wake == cudaSuccess && std::chrono::duration<double>(Clock::now() - w0).count() < kWakeSeconds) {
        bool any = false;
        for (const auto& [i, j] : pairs)
            if (wake == cudaSuccess && side[i].dev >= 0 && side[j].dev >= 0) {
                any = true;
                (void) best_time(side[i], side[j], kPeerLarge, 0, false, wake);
            }
        if (!any) break;
    }
    (void) cudaGetLastError();
}

// setting `s` applied to cards `a` and `b`, its copies checked both ways and timed into `c` (`out` and `back`: the
// large copy's words)
void check_setting(const Side& a, const Side& b, int s, PeerCheck& c, std::vector<uint32_t>& out,
                   std::vector<uint32_t>& back, cudaError_t& err) {
    err = apply(a.dev, b.dev, kSettings[s]);
    const uint32_t salt = 0x9E3779B9u * (uint32_t) (s + 1);
    const bool there = err == cudaSuccess && copy_right(a, b, out, back, salt, err);
    const bool back_too = err == cudaSuccess && copy_right(b, a, out, back, ~salt, err);
    c.right[s] = there && back_too;
    for (int k = 0; k < 2 && err == cudaSuccess; ++k) {
        const Side& from = k == 0 ? a : b;
        const Side& to = k == 0 ? b : a;
        c.t[s][k][0] = best_time(from, to, kPeerSmall, kSmallReps, false, err);
        c.t[s][k][1] = best_time(from, to, kPeerLarge, kLargeReps, true, err);
    }
}

// the check of cards `a` and `b`: each setting they offer applied in turn and checked, then none
PeerCheck check_pair(const Side& a, const Side& b, std::vector<uint32_t>& out, std::vector<uint32_t>& back) {
    PeerCheck c;
    c.offered[1] = can_access(a.dev, b.dev);
    c.offered[2] = can_access(b.dev, a.dev);
    c.offered[3] = c.offered[1] && c.offered[2];
    cudaError_t err = cudaSuccess;
    for (int s = 0; s < 4 && err == cudaSuccess; ++s)
        if (c.offered[s]) check_setting(a, b, s, c, out, back, err);
    const cudaError_t off = apply(a.dev, b.dev, PeerAccess::none);
    const cudaError_t e = err != cudaSuccess ? err : off;
    c.done = e == cudaSuccess;
    c.retry = e == cudaErrorMemoryAllocation;
    if (!c.done) c.why = std::string("CUDA: ") + cudaGetErrorString(e);
    (void) cudaGetLastError();
    return c;
}

// The pairs `pairs` of `devs` (-1: a card the process cannot find) checked, in their order (check_pair); a pair with
// a card that has no side is not tried, its check run again at the next start
std::vector<PeerCheck> check_cards(const std::vector<int>& devs, const std::vector<Places>& pairs) {
    std::vector<PeerCheck> checks;
    {
        std::vector<Side> side(devs.size());
        std::vector<std::string> lost(devs.size());
        for (size_t i = 0; i < devs.size(); ++i) lost[i] = make_side(devs[i], side[i]);
        wake_links(side, pairs);
        std::vector<uint32_t> out(kPeerLarge / 4), back(kPeerLarge / 4);
        for (const auto& [i, j] : pairs) {
            if (side[i].dev >= 0 && side[j].dev >= 0) {
                checks.push_back(check_pair(side[i], side[j], out, back));
                continue;
            }
            PeerCheck c;
            c.why = side[i].dev < 0 ? lost[i] : lost[j];
            c.retry = true;
            checks.push_back(c);
        }
    }
    (void) cudaGetLastError();   // (the sides given back)
    return checks;
}

// ---- this boot's checks (boot_cache.hpp): a pair's lines "A B SETTING..." (check_line's) or "A B fail WHY"

std::filesystem::path cache_file() { return boot_cache_file("peer-links.txt", "LAMINA_PEER_CACHE"); }

using BusPair = std::pair<std::string, std::string>;   // (first, second): the lower bus id first

// the cache's checks of this boot
std::map<BusPair, PeerCheck> read_cache(const std::string& key) {
    std::map<BusPair, PeerCheck> out;
    for (const std::string& line : boot_cache_read(cache_file(), key)) {
        std::istringstream in(line);
        std::string a, b;
        if (!(in >> a >> b)) continue;
        std::string rest;
        std::getline(in, rest);
        rest = std::string(trim(rest));
        PeerCheck& c = out[{a, b}];
        if (rest.rfind(kPeerFail, 0) == 0) {
            c.done = false;
            c.why = trim(rest.substr(std::strlen(kPeerFail)));
            continue;
        }
        int i = 0, j = 0;
        if (!parse_check_line(rest, i, j, c)) out.erase({a, b});
    }
    return out;
}

// `checks` into the cache: this boot's other lines kept (a pair's too where its check is to run again: retry)
void write_cache(const std::string& key, const std::map<BusPair, PeerCheck>& checks) {
    if (std::all_of(checks.begin(), checks.end(), [](const auto& pc) { return pc.second.retry; })) return;
    std::vector<std::string> lines;
    for (const auto& [pair, c] : checks) {
        if (c.retry) continue;
        const std::string ab = pair.first + " " + pair.second + " ";
        if (!c.done) {
            lines.push_back(ab + kPeerFail + " " + c.why);
            continue;
        }
        for (int s = 0; s < 4; ++s) lines.push_back(ab + check_line(0, 1, c, s));
    }
    auto keep = [&](const std::string& line) {
        std::istringstream in(line);
        std::string a, b;
        if (!(in >> a >> b)) return false;
        const auto it = checks.find({a, b});
        return it == checks.end() || it->second.retry;
    };
    boot_cache_write(cache_file(), key, keep, lines);
}

// The cards of `pairs` (their bus ids, sorted, distinct), each pair's places among them into `at`
std::vector<std::string> cards_of(const std::vector<BusPair>& pairs, std::vector<Places>& at) {
    std::vector<std::string> buses;
    for (const BusPair& p : pairs) buses.push_back(p.first), buses.push_back(p.second);
    std::sort(buses.begin(), buses.end());
    buses.erase(std::unique(buses.begin(), buses.end()), buses.end());
    auto place = [&](const std::string& b) {
        return (size_t) (std::lower_bound(buses.begin(), buses.end(), b) - buses.begin());
    };
    at.clear();
    for (const BusPair& p : pairs) at.push_back({place(p.first), place(p.second)});
    return buses;
}

// The CUDA ordinals of the cards at `buses` (-1: one the process cannot find)
std::vector<int> devices_at(const std::vector<std::string>& buses) {
    std::vector<int> devs;
    for (const std::string& b : buses) {
        int d = -1;
        if (cudaDeviceGetByPCIBusId(&d, b.c_str()) != cudaSuccess) d = -1;
        devs.push_back(d);
    }
    (void) cudaGetLastError();
    return devs;
}

// The checks of `pairs` (each the lower bus id first) in this process, the current device kept
std::map<BusPair, PeerCheck> check_here(const std::vector<BusPair>& pairs) {
    const OnDevice keep(-1);
    std::vector<Places> at;
    const std::vector<PeerCheck> c = check_cards(devices_at(cards_of(pairs, at)), at);
    std::map<BusPair, PeerCheck> out;
    for (size_t k = 0; k < pairs.size(); ++k) out[pairs[k]] = c[k];
    return out;
}

// The same by the check process `self` (this program's --peer-probe): a pair it did not answer for, where it failed
// or ended early, carries that failure
std::map<BusPair, PeerCheck> check_by(const std::string& self, const std::vector<BusPair>& pairs) {
    // the process's line: each pair's bus ids, its lines naming a pair by their places on it (2k, 2k + 1)
    std::vector<std::string> buses;
    for (const BusPair& p : pairs) buses.push_back(p.first), buses.push_back(p.second);
    std::vector<std::string> args{"--peer-probe"};
    args.insert(args.end(), buses.begin(), buses.end());
    std::string text, why;
    const int rc = platform::run_capture(self, args, kProbeSeconds, text, why);
    std::map<BusPair, PeerCheck> got;
    auto pair = [&](int i, int j) -> PeerCheck* {
        const bool known = i >= 0 && j >= 0 && (size_t) i < buses.size() && (size_t) j < buses.size();
        return known ? &got[{buses[(size_t) i], buses[(size_t) j]}] : nullptr;
    };
    std::istringstream in(text);
    bool done = false;
    for (std::string line; std::getline(in, line);)
        if (!read_probe_line(line, pair)) done = done || trim(line) == kProbeDone;
    const std::string failed =
        rc != 0 || !done ? (!why.empty() ? why : "its process ended (" + std::to_string(rc) + ") before its end")
                         : std::string();
    std::map<BusPair, PeerCheck> out;
    for (const BusPair& p : pairs) {
        PeerCheck c = got.count(p) ? got[p] : PeerCheck{};
        if (!failed.empty() && c.why.empty()) {
            c.done = false;
            c.why = "the check's process: " + failed;
        }
        out[p] = c;
    }
    return out;
}

// The checks of `pairs`, those alone: by a child process where the program answers --peer-probe, else here
std::map<BusPair, PeerCheck> run_checks(const std::vector<BusPair>& pairs) {
    const std::string self = g_answered.load() ? platform::self_program() : std::string();
    return self.empty() ? check_here(pairs) : check_by(self, pairs);
}

// " (first > second 64 KiB 14.0 us against 19.3, 32 MiB 7.10 GB/s against 5.51; ...)": setting `s` against the
// staging in each direction made
std::string times_text(const PeerCheck& c, int s, const bool made[2], const std::string& first,
                       const std::string& second) {
    std::string out;
    for (int k = 0; k < 2; ++k) {
        if (!made[k]) continue;
        char line[240];
        std::snprintf(line, sizeof line, "%s%s > %s %u KiB %.1f us against %.1f, %u MiB %.2f GB/s against %.2f",
                      out.empty() ? "" : "; ", (k == 0 ? first : second).c_str(), (k == 0 ? second : first).c_str(),
                      (unsigned) (kPeerSmall >> 10), c.t[s][k][0] * 1e6, c.t[0][k][0] * 1e6,
                      (unsigned) (kPeerLarge >> 20), (double) kPeerLarge / c.t[s][k][1] / 1e9,
                      (double) kPeerLarge / c.t[0][k][1] / 1e9);
        out += line;
    }
    return out;
}

std::string setting_text(int s, const std::string& first, const std::string& second) {
    switch (s) {
        case 1: return "peer copies made by " + first + " (its context given " + second + "'s memory)";
        case 2: return "peer copies made by " + second + " (its context given " + first + "'s memory)";
        case 3: return "peer copies made by each sender (both contexts given the other's memory)";
        default: return "through host memory";
    }
}

// setup's line of a pair after the cards' names `nf` and `ns` for decision `d`, its notices given; `what` names the
// crossings
std::string setup_line(const PeerDecision& d, const PeerCheck* c, const bool made[2], const std::string& nf,
                       const std::string& ns, const std::string& what) {
    using Why = PeerDecision::Why;
    const std::string host = ": " + what + " go through host memory";
    std::string line;
    switch (d.why) {
        case Why::off: line = "through host memory (--p2p off)"; break;
        case Why::no_access:
            line = "through host memory (the cards have no peer access)";
            platform::notice(nf + " and " + ns + " have no peer access (CUDA's cudaDeviceCanAccessPeer)" + host +
                             ", a copy out and a copy in (NVLink gives cards peer access, and drivers that offer it "
                             "over PCIe: under Linux, for GeForce cards, a P2P-enabled open kernel module with the "
                             "IOMMU in passthrough)");
            break;
        case Why::unchecked: {
            const std::string why = c == nullptr ? std::string("not run") : c->why;
            line = "through host memory (the check of their copies failed: " + why + ")";
            platform::notice("the check of " + nf + "'s and " + ns + "'s peer copies failed (" + why + ")" + host +
                             "; \"p2p\": \"off\" skips the check");
            break;
        }
        case Why::automatic:
            line = setting_text(d.pick, nf, ns) + "; auto: " +
                   (d.pick != 0    ? times_text(*c, d.pick, made, nf, ns)
                    : d.shown != 0 ? "peer copies no faster (" + times_text(*c, d.shown, made, nf, ns) + ")"
                                   : std::string("no setting of peer access came back right"));
            break;
        case Why::rule: line = setting_text(d.pick, nf, ns) + "; --p2p: " + times_text(*c, d.pick, made, nf, ns); break;
        case Why::refused: {
            const std::string asked = setting_text(d.shown, nf, ns);
            const std::string why = c->offered[d.shown] ? "its copies came back wrong" : "the cards do not offer it";
            line = "through host memory (--p2p asks for " + asked + ": " + why + ")";
            platform::notice("--p2p asks " + nf + " and " + ns + " for " + asked + ", but " + why + host);
            break;
        }
    }
    if (d.wrong)
        platform::notice("peer copies between " + nf + " and " + ns +
                         " came back wrong in a setting of their access (" +
                         (d.pick != 0 ? "another kept" : "none kept") +
                         "): an IOMMU translating the cards' copies is the usual cause (Linux: iommu=pt)");
    return line;
}

// whether CUDA offers peer access between `a` and `b` either way
bool cuda_offers(int a, int b) { return can_access(a, b) || can_access(b, a); }

// A pair setup is asked for: its cards (first the lower bus id) and the directions made (first > second, second >
// first)
struct Wanted {
    int first = -1, second = -1;
    bool made[2] = {false, false};
};

// each pair of `crossings` once, by (lower ordinal, higher)
std::map<std::pair<int, int>, Wanted> wanted_pairs(const std::vector<std::pair<int, int>>& crossings) {
    std::map<std::pair<int, int>, Wanted> out;
    for (const auto& [from, to] : crossings) {
        if (from == to || from < 0 || to < 0) continue;
        const bool from_first = bus_of(from) <= bus_of(to);
        Wanted& w = out[{std::min(from, to), std::max(from, to)}];
        w.first = from_first ? from : to;
        w.second = from_first ? to : from;
        w.made[from_first ? 0 : 1] = true;
    }
    return out;
}

// a rule's card: "*" any, else the ordinal find_gpu reads it as (-1: none it names)
int rule_card(const std::string& spec, const std::vector<GpuInfo>& gpus) {
    if (spec == "*") return -2;
    std::string why;
    return find_gpu(gpus, spec, why);
}

}   // namespace

// ---- the registry

struct PeerLinks::State {
    std::mutex mu;
    std::vector<PeerRule> rules;
    std::map<BusPair, PeerCheck> checks;
    struct Pair {
        int first = -1, second = -1;   // ordinals: first the lower bus id
        PeerAccess access = PeerAccess::none;
    };
    std::map<std::pair<int, int>, Pair> pairs;   // by (lower ordinal, higher)
    bool cards_said = false;                     // the rules' cards no GPU is: said at this start's first setup
    // the pair of `x` and `y` as setup left it (access none where it set up none)
    Pair pair(int x, int y) {
        const std::lock_guard<std::mutex> lk(mu);
        const auto it = pairs.find({std::min(x, y), std::max(x, y)});
        return it == pairs.end() ? Pair{} : it->second;
    }
};

PeerLinks& PeerLinks::get() {
    static PeerLinks links;
    return links;
}

PeerLinks::State& PeerLinks::state() const {
    static State s;
    return s;
}

bool PeerLinks::configure(const std::string& text, std::string& err) {
    std::vector<PeerRule> rules;
    if (!parse_peer_rules(text, rules, err)) return false;
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    s.rules = std::move(rules);
    s.pairs.clear();   // (the checks stay: the boot's)
    s.cards_said = false;
    return true;
}

namespace {

// A pair's rule: its mode, and in a card's mode the GPU that makes the copies
struct PairRule {
    PeerMode mode = PeerMode::automatic;
    int maker = -1;
};

// the cards of `rules` that name no GPU of `gpus` (or several), each said once: its rules are passed over
void say_unknown_cards(const std::vector<PeerRule>& rules, const std::vector<GpuInfo>& gpus) {
    std::set<std::string> said;
    for (const PeerRule& r : rules)
        for (const std::string* card : {&r.a, &r.b, &r.card}) {
            std::string why;
            if (card->empty() || *card == "*" || find_gpu(gpus, *card, why) >= 0 || !said.insert(*card).second)
                continue;
            std::fprintf(stderr, "lamina: --p2p: %s: the rules naming it are left out\n", why.c_str());
        }
}

// the rule of the first that names the pair (a, b), auto where none does; a rule whose card names no GPU (said by
// say_unknown_cards), or whose mode is a card outside the pair, is passed over (the latter said when `say`: the
// pair's setup, not the checks before it)
PairRule rule_for(const std::vector<PeerRule>& rules, int a, int b, const std::vector<GpuInfo>& gpus, bool say) {
    for (const PeerRule& r : rules) {
        const int x = rule_card(r.a, gpus), y = rule_card(r.b, gpus);
        auto is = [](int card, int d) { return card == -2 || card == d; };
        if (!((is(x, a) && is(y, b)) || (is(x, b) && is(y, a)))) continue;
        if (r.mode != PeerMode::card) return {r.mode, -1};
        if (const int m = rule_card(r.card, gpus); m == a || m == b) return {PeerMode::card, m};
        if (say)
            std::fprintf(stderr, "lamina: --p2p %s+%s=%s: %s is not one of the pair (GPU %d, GPU %d): left out\n",
                         r.a.c_str(), r.b.c_str(), r.card.c_str(), r.card.c_str(), a, b);
    }
    return {};
}

}   // namespace

void PeerLinks::check(const std::vector<int>& devices, bool again) {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    const std::vector<GpuInfo> gpus = list_gpus();
    std::vector<BusPair> missing;
    for (size_t i = 0; i < devices.size(); ++i)
        for (size_t j = i + 1; j < devices.size(); ++j) {
            const int a = devices[i], b = devices[j];
            if (a == b || a < 0 || b < 0) continue;
            if (rule_for(s.rules, a, b, gpus, false).mode == PeerMode::off) continue;
            if (!cuda_offers(a, b)) continue;   // nothing to check: setup says so
            std::string x = bus_of(a), y = bus_of(b);
            if (x.empty() || y.empty()) continue;
            if (y < x) std::swap(x, y);
            if (const auto it = s.checks.find({x, y}); it != s.checks.end() && !(again && it->second.retry)) continue;
            missing.push_back({x, y});
        }
    if (missing.empty()) return;
    const std::string key = boot_key();
    const std::map<BusPair, PeerCheck> cached = read_cache(key);
    std::vector<BusPair> probe;   // (the pairs the cache lacks, no other pair of their cards)
    for (const BusPair& p : missing) {
        if (const auto it = cached.find(p); it != cached.end()) s.checks[p] = it->second;
        else probe.push_back(p);
    }
    if (probe.empty()) return;
    const auto t0 = Clock::now();
    const std::map<BusPair, PeerCheck> fresh = run_checks(probe);
    std::fprintf(stderr, "lamina: peer access of %zu pair%s of GPUs checked in %.2f s%s\n", probe.size(),
                 probe.size() == 1 ? "" : "s", std::chrono::duration<double>(Clock::now() - t0).count(),
                 g_answered.load() ? " (a process of its own)" : "");
    for (const auto& [p, c] : fresh) s.checks[p] = c;
    write_cache(key, fresh);
}

void PeerLinks::setup(const std::vector<std::pair<int, int>>& crossings, const std::string& what) {
    std::vector<int> devs;
    for (const auto& [from, to] : crossings) devs.push_back(from), devs.push_back(to);
    std::sort(devs.begin(), devs.end());
    devs.erase(std::unique(devs.begin(), devs.end()), devs.end());
    check(devs, false);   // what the early check left (it locks on its own)
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    const std::vector<GpuInfo> gpus = list_gpus();
    if (!std::exchange(s.cards_said, true)) say_unknown_cards(s.rules, gpus);
    const OnDevice keep(-1);
    for (const auto& [key, w] : wanted_pairs(crossings)) {
        State::Pair p;
        p.first = w.first;
        p.second = w.second;
        const std::string nf = gpu_name(p.first), ns = gpu_name(p.second);
        const PairRule rule = rule_for(s.rules, p.first, p.second, gpus, true);
        const auto it = s.checks.find({bus_of(p.first), bus_of(p.second)});
        const PeerCheck* c = it == s.checks.end() ? nullptr : &it->second;
        const PeerDecision d = decide_peer(rule.mode, rule.maker == p.first ? 1 : 2,
                                           rule.mode != PeerMode::off && cuda_offers(p.first, p.second), c, w.made);
        std::string line = setup_line(d, c, w.made, nf, ns, what);
        int pick = d.pick;
        const cudaError_t e = apply(p.first, p.second, kSettings[pick]);
        if (e != cudaSuccess) {
            line = std::string("through host memory (its peer access failed: ") + cudaGetErrorString(e) + ")";
            (void) apply(p.first, p.second, PeerAccess::none);
            (void) cudaGetLastError();
            pick = 0;
        }
        p.access = kSettings[pick];
        s.pairs[key] = p;
        std::fprintf(stderr, "lamina: %s and %s: %s\n", nf.c_str(), ns.c_str(), line.c_str());
    }
}

int PeerLinks::maker(int from, int to) const {
    const State::Pair p = state().pair(from, to);
    switch (p.access) {
        case PeerAccess::both: return from;
        case PeerAccess::first: return p.first;
        case PeerAccess::second: return p.second;
        default: return -1;
    }
}

bool PeerLinks::reaches(int x, int y) const {
    const State::Pair p = state().pair(x, y);
    return gives(p.access, x == p.first ? 0 : 1);
}

std::vector<std::string> PeerLinks::describe(const std::vector<std::string>& bus_ids,
                                             const std::vector<std::string>& names) {
    std::vector<std::pair<std::string, std::string>> cards;   // (bus, name), in bus order
    for (size_t i = 0; i < bus_ids.size(); ++i)
        cards.push_back({bus_key(bus_ids[i]), i < names.size() ? names[i] : bus_ids[i]});
    std::sort(cards.begin(), cards.end());
    std::vector<std::string> buses;
    for (const auto& c : cards) buses.push_back(c.first);
    std::vector<std::string> out;
    if (buses.size() < 2) return out;
    std::vector<BusPair> pairs;   // (every two of them)
    for (size_t i = 0; i < buses.size(); ++i)
        for (size_t j = i + 1; j < buses.size(); ++j) pairs.push_back({buses[i], buses[j]});
    const std::map<BusPair, PeerCheck> fresh = run_checks(pairs);
    write_cache(boot_key(), fresh);
    const bool made[2] = {true, true};
    for (size_t i = 0; i < cards.size(); ++i)
        for (size_t j = i + 1; j < cards.size(); ++j) {
            const PeerCheck& c = fresh.at({buses[i], buses[j]});
            const std::string& nf = cards[i].second;
            const std::string& ns = cards[j].second;
            std::string line = nf + " and " + ns + ": ";
            // (a check that did not run knows nothing of the offer: its failure is the line)
            const PeerDecision d =
                decide_peer(PeerMode::automatic, 0, !c.done || c.offered[1] || c.offered[2], &c, made);
            if (d.why == PeerDecision::Why::unchecked) {
                out.push_back(line + "not checked (" + c.why + ")");
                continue;
            }
            if (d.why == PeerDecision::Why::no_access) {
                out.push_back(line + "no peer access (CUDA's cudaDeviceCanAccessPeer)");
                continue;
            }
            line += "auto keeps " + setting_text(d.pick, nf, ns);
            if (d.shown != 0) line += " - " + times_text(c, d.shown, made, nf, ns);
            if (d.wrong) line += " (copies came back wrong in a setting: the IOMMU?)";
            out.push_back(line);
        }
    return out;
}

void peer_probe_answered(bool yes) { g_answered.store(yes); }

int peer_probe_main(int argc, char** argv) {
    // every kernel of this program loaded only if a launch asks for it: the check launches none
    platform::set_env("CUDA_MODULE_LOADING", "LAZY");
    if (argc < 4 || (argc - 2) % 2 != 0) {
        std::fprintf(stderr, "lamina: --peer-probe A B [A B ...]: pairs of cards, by their bus ids\n");
        return 1;
    }
    std::vector<BusPair> pairs;
    for (int i = 2; i + 1 < argc; i += 2) pairs.push_back({bus_key(argv[i]), bus_key(argv[i + 1])});
    std::vector<Places> at;
    const std::vector<PeerCheck> checks = check_cards(devices_at(cards_of(pairs, at)), at);
    for (size_t k = 0; k < pairs.size(); ++k)   // (a pair's places on the line: 2k, 2k + 1)
        for (const std::string& line : probe_lines((int) (2 * k), (int) (2 * k + 1), checks[k]))
            std::printf("%s\n", line.c_str());
    std::printf("%s\n", kProbeDone);
    std::fflush(stdout);
    return 0;
}

}   // namespace lamina::core
