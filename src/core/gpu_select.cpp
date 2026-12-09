// src/core/gpu_select.cpp - see include/lamina/core/gpu_select.hpp.
#include "lamina/core/gpu_select.hpp"

#include "lamina/core/boot_cache.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/nvml.hpp"
#include "lamina/platform/text.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

namespace lamina::core {
namespace {

using platform::lower;

/// What a GPU's name is trimmed of: white space, a line's end, a config's quotes
constexpr std::string_view kSpaceAndQuotes = " \t\n\v\f\r\"'";

GpuInfo info_of(int ordinal) {
    GpuInfo g;
    g.ordinal = ordinal;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
        (void) cudaGetLastError();
        return g;
    }
    g.name = p.name;
    g.sms = p.multiProcessorCount;
    g.cc = p.major * 10 + p.minor;
    g.memory = (uint64_t) p.totalGlobalMem;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%04x:%02x:%02x.0", (unsigned) p.pciDomainID, (unsigned) p.pciBusID,
                  (unsigned) p.pciDeviceID);
    g.bus_id = buf;
    const auto* u = (const unsigned char*) p.uuid.bytes;
    std::snprintf(buf, sizeof buf, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0],
                  u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    g.uuid = buf;
    return g;
}

// NVML's entry points (platform/nvml.hpp), at the first use: whether a display is active on a GPU and
// how many processes hold graphics contexts there, its PCIe link's generation now and at most (the lower of the
// card's and its root port's), and its clock locks (null where the library has none).  Without NVML every handle is
// null.
struct Nvml {
    using ByBus = int (*)(const char*, void**);
    using Get = int (*)(void*, int*);
    using GetU = int (*)(void*, unsigned*);
    using Procs = int (*)(void*, unsigned*, void*);
    using Lock = int (*)(void*, unsigned, unsigned);
    using Reset = int (*)(void*);
    using ErrorString = const char* (*)(int);
    ByBus by_bus = nullptr;
    Get display = nullptr;
    GetU gen = nullptr, max_gen = nullptr;
    Procs graphics = nullptr;
    Lock lock_graphics = nullptr, lock_memory = nullptr;
    Reset reset_graphics = nullptr, reset_memory = nullptr;
    ErrorString error = nullptr;
    bool ok = false;
    Nvml() {
        auto sym = [](const char* n) { return platform::nvml_symbol(n); };
        by_bus = (ByBus) sym("nvmlDeviceGetHandleByPciBusId_v2");
        display = (Get) sym("nvmlDeviceGetDisplayActive");
        gen = (GetU) sym("nvmlDeviceGetCurrPcieLinkGeneration");
        max_gen = (GetU) sym("nvmlDeviceGetMaxPcieLinkGeneration");
        graphics = (Procs) sym("nvmlDeviceGetGraphicsRunningProcesses_v3");
        lock_graphics = (Lock) sym("nvmlDeviceSetGpuLockedClocks");
        lock_memory = (Lock) sym("nvmlDeviceSetMemoryLockedClocks");
        reset_graphics = (Reset) sym("nvmlDeviceResetGpuLockedClocks");
        reset_memory = (Reset) sym("nvmlDeviceResetMemoryLockedClocks");
        error = (ErrorString) sym("nvmlErrorString");
        ok = by_bus != nullptr && display != nullptr && gen != nullptr && max_gen != nullptr && graphics != nullptr &&
             platform::nvml_ready();
    }
    static Nvml& get() {
        static Nvml n;
        return n;
    }
    void* handle(const std::string& bus_id) const {
        void* d = nullptr;
        return ok && !bus_id.empty() && by_bus(bus_id.c_str(), &d) == 0 ? d : nullptr;
    }
};

// NVML's handle of the card at `bus_id` where it reads the card's link generation, else null (WSL2, a GPU on no PCIe
// link: the wake then waits as without NVML, its fixed time)
void* link_handle(const std::string& bus_id) {
    void* h = Nvml::get().handle(bus_id);
    unsigned g = 0;
    return h != nullptr && Nvml::get().gen(h, &g) == 0 && Nvml::get().max_gen(h, &g) == 0 ? h : nullptr;
}

// a link at its full generation: one the copies woke (idle, PCIe 1.0 or 2.0)
bool awake(void* h) {
    unsigned now = 0, most = 0;
    return h != nullptr && Nvml::get().gen(h, &now) == 0 && Nvml::get().max_gen(h, &most) == 0 && now >= most;
}

#if !defined(_WIN32)
// Linux's DRM, where the kernel lists the card's connectors (nvidia-drm with modeset, as Wayland needs): 1 when a
// monitor is connected to one (its status "connected", a sleeping monitor too), 0 when none is, -1 when the kernel
// lists none of that card's.  `bus_id` as CUDA or nvidia-smi write it ("0000:01:00.0", "00000000:01:00.0").
int drm_display(const std::string& bus_id) {
    namespace fs = std::filesystem;
    const std::optional<PciBus> want = parse_pci_bus(bus_id);
    if (!want) return -1;
    std::error_code ec;
    int found = -1;
    for (const fs::directory_entry& card : fs::directory_iterator("/sys/class/drm", ec)) {
        const std::string name = card.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
        const std::string pci = fs::canonical(card.path() / "device", ec).filename().string();
        if (ec || parse_pci_bus(pci) != want) continue;
        for (const fs::directory_entry& conn : fs::directory_iterator(card.path(), ec)) {
            const std::string cn = conn.path().filename().string();
            if (cn.rfind(name + "-", 0) != 0) continue;
            std::ifstream f(conn.path() / "status");
            std::string status;
            if (!(f >> status)) continue;
            if (status == "connected") return 1;
            found = 0;
        }
    }
    return found;
}
#endif

// The desktop's GPU, or another's in graphics use: a display active there or a process's graphics context (dwm.exe and
// the desktop's apps on Windows).  The display flag alone was off for a few minutes while the PC sat unattended.  Under
// Linux the kernel's connectors decide where it lists them: a Wayland compositor (KDE's kwin_wayland) holds a graphics
// context on every NVIDIA card, one without a monitor too.  False with `known` false when neither can say.
bool desktop(void* h, const std::string& bus_id, bool& known) {
#if !defined(_WIN32)
    if (const int drm = drm_display(bus_id); drm >= 0) {
        known = true;
        return drm == 1;
    }
#else
    (void) bus_id;
#endif
    int active = 0;
    unsigned procs = 0;
    const int r = h != nullptr ? Nvml::get().graphics(h, &procs, nullptr) : -1;
    // 7: NVML_ERROR_INSUFFICIENT_SIZE, processes to list
    known = h != nullptr && Nvml::get().display(h, &active) == 0 && (r == 0 || r == 7);
    return known && (active != 0 || r == 7 || procs > 0);
}

}   // namespace

bool gpu_in_desktop_use(const std::string& bus_id) {
    bool known = false;
    return desktop(Nvml::get().handle(bus_id), bus_id, known);
}

bool gpu_in_desktop_use(const std::string& bus_id, bool& known) {
    known = false;
    return desktop(Nvml::get().handle(bus_id), bus_id, known);
}

bool gpu_shares_memory(int device) {
    static const bool emulate = [] {
        const char* v = std::getenv("LAMINA_EMULATE_UMA");
        return v != nullptr && std::atoi(v) != 0;
    }();
    int v = 0;
    return emulate || (cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, device) == cudaSuccess && v != 0);
}

bool gpu_wddm(int device) {
#if defined(_WIN32)
    int tcc = 0;
    return !(cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device) == cudaSuccess && tcc != 0);
#else
    (void) device;
    static const bool dxg = [] {
        std::error_code ec;
        return std::filesystem::exists("/dev/dxg", ec);
    }();
    return dxg;
#endif
}

uint64_t gpu_default_reserve(int device) {
    bool known = false;
    const bool in_use = gpu_in_desktop_use(info_of(device).bus_id, known);
    return known && !in_use ? kReserveHeadless : kReserveDesktop;
}

namespace {
std::atomic<int> g_engine_gpus{-1};
}   // namespace

void engine_gpu_count(int n) { g_engine_gpus = n; }

std::vector<GpuInfo> list_gpus(bool all) {
    std::vector<GpuInfo> out;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void) cudaGetLastError();
        return out;
    }
    if (const int engine = g_engine_gpus.load(); !all && engine >= 0) n = std::min(n, engine);
    for (int i = 0; i < n; ++i) out.push_back(info_of(i));
    return out;
}

int pick_main_card(const std::vector<MainCard>& cards) {
    constexpr int kMinCc = 80;   // compute capability 8.0
    int best = -1;
    for (size_t i = 0; i < cards.size(); ++i) {
        const MainCard& g = cards[i];
        if (!g.allowed || (g.cc != 0 && g.cc < kMinCc)) continue;
        if (best >= 0) {
            const MainCard& b = cards[(size_t) best];
            if (g.display != b.display ? g.display : g.memory != b.memory ? g.memory < b.memory : g.number > b.number)
                continue;
        }
        best = (int) i;
    }
    return best;
}

int pick_main_gpu(const std::vector<GpuInfo>& gpus) {
    std::vector<MainCard> cards;
    for (const GpuInfo& g : gpus) cards.push_back({g.ordinal, g.cc, gpu_in_desktop_use(g.bus_id), (int64_t) g.memory});
    const int i = pick_main_card(cards);
    return i < 0 ? -1 : gpus[(size_t) i].ordinal;
}

std::optional<PciBus> parse_pci_bus(std::string_view id) {
    const auto hex = [](std::string_view t, uint64_t& out) {
        const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), out, 16);
        return !t.empty() && ec == std::errc() && end == t.data() + t.size();
    };
    uint64_t function = 0;
    if (const size_t dot = id.find('.'); dot != std::string_view::npos) {
        if (!hex(id.substr(dot + 1), function)) return std::nullopt;
        id = id.substr(0, dot);
    }
    PciBus b;
    const size_t last = id.rfind(':');
    if (last == std::string_view::npos || !hex(id.substr(last + 1), b.device)) return std::nullopt;
    const std::string_view head = id.substr(0, last);
    const size_t first = head.rfind(':');
    const bool read = first == std::string_view::npos
                          ? hex(head, b.bus)
                          : hex(head.substr(first + 1), b.bus) && hex(head.substr(0, first), b.domain);
    return read ? std::optional<PciBus>(b) : std::nullopt;
}

std::optional<int> card_number(std::string_view spec) {
    int n = 0;
    const auto [end, ec] = std::from_chars(spec.data(), spec.data() + spec.size(), n, 10);
    if (spec.empty() || spec[0] < '0' || spec[0] > '9' || ec != std::errc() || end != spec.data() + spec.size())
        return std::nullopt;
    return n;
}

std::vector<size_t> find_cards(const std::vector<CardName>& cards, std::string_view spec) {
    if (const std::optional<int> k = card_number(spec))   // a number, else a word of a name ("3090")
        for (size_t i = 0; i < cards.size(); ++i)
            if (cards[i].number == *k) return {i};
    const std::string ls = lower(spec);
    std::vector<size_t> hits;
    if (ls.rfind("gpu-", 0) == 0) {   // a UUID, or its start
        for (size_t i = 0; i < cards.size(); ++i)
            if (!cards[i].uuid.empty() && lower(cards[i].uuid).rfind(ls, 0) == 0) hits.push_back(i);
        return hits;
    }
    if (const std::optional<PciBus> b = parse_pci_bus(spec)) {
        for (size_t i = 0; i < cards.size(); ++i)
            if (parse_pci_bus(cards[i].bus_id) == b) hits.push_back(i);
        return hits;
    }
    // a name: a whole one first, then a part of one (digits only as a word of it: "3090", not "7")
    const bool digits =
        !spec.empty() && std::all_of(spec.begin(), spec.end(), [](char c) { return c >= '0' && c <= '9'; });
    auto part = [&](const std::string& name) {
        for (size_t at = name.find(ls); at != std::string::npos; at = name.find(ls, at + 1)) {
            const size_t end = at + ls.size();
            if (!digits || ((at == 0 || !std::isalnum((unsigned char) name[at - 1])) &&
                            (end == name.size() || !std::isalnum((unsigned char) name[end]))))
                return true;
        }
        return false;
    };
    for (size_t i = 0; i < cards.size(); ++i)
        if (lower(cards[i].name) == ls) hits.push_back(i);
    if (hits.empty())
        for (size_t i = 0; i < cards.size(); ++i)
            if (part(lower(cards[i].name))) hits.push_back(i);
    return hits;
}

int find_gpu(const std::vector<GpuInfo>& gpus, const std::string& spec_in, std::string& why) {
    const std::string spec(platform::trim(spec_in, kSpaceAndQuotes));
    if (spec.empty()) {
        why = "no GPU named";
        return -1;
    }
    if (gpus.empty()) {   // CUDA's reason: no driver, one too old for this build's CUDA runtime, none visible
        int n = 0;
        const cudaError_t e = cudaGetDeviceCount(&n);
        (void) cudaGetLastError();
        why = "no CUDA device is visible";
        if (e != cudaSuccess) why += std::string(" (") + cuda_error_text(e) + ")";
        if (e == cudaErrorInsufficientDriver)
            why += ": install an NVIDIA driver for CUDA " + std::to_string(CUDART_VERSION / 1000) + " or newer";
        return -1;
    }
    std::vector<CardName> cards;
    for (const GpuInfo& g : gpus) cards.push_back({g.ordinal, g.name, g.bus_id, g.uuid});
    const std::vector<size_t> hits = find_cards(cards, spec);
    if (hits.size() == 1) return gpus[hits[0]].ordinal;
    const bool digits = std::all_of(spec.begin(), spec.end(), [](char c) { return c >= '0' && c <= '9'; });
    if (hits.empty() && digits) {
        why = "no visible CUDA device " + spec + " (" + std::to_string(gpus.size()) + " visible) or GPU named so";
    } else if (hits.empty()) {
        why = "no visible GPU is " + spec;
    } else {
        why = "several GPUs match " + spec + " (name one by its UUID):";
        for (const size_t i : hits)
            why += " " + std::to_string(gpus[i].ordinal) + " " + gpus[i].name + " " + gpus[i].uuid + ";";
        why.pop_back();
    }
    return -1;
}

namespace {
std::mutex g_keep_mu;
std::vector<int> g_keep;   // a device's keeps, by its ordinal
}   // namespace

void gpu_keep(int device, bool keep) {
    if (device < 0) return;
    const std::lock_guard<std::mutex> lk(g_keep_mu);
    if (g_keep.size() <= (size_t) device) g_keep.resize((size_t) device + 1, 0);
    g_keep[(size_t) device] = std::max(0, g_keep[(size_t) device] + (keep ? 1 : -1));
}

void gpu_reset_unused(int device) {
    // the keeps asked and the reset under one lock: a keep taken meanwhile waits until the context is gone
    const std::lock_guard<std::mutex> lk(g_keep_mu);
    if ((size_t) device < g_keep.size() && g_keep[(size_t) device] > 0) return;
    (void) cudaSetDevice(device);
    (void) cudaDeviceReset();
    (void) cudaGetLastError();
}

namespace {
std::vector<uint64_t> g_loan;   // a device's asked loan, by its ordinal (g_keep_mu)
}   // namespace

void gpu_loan_ask(int device, uint64_t bytes) {
    if (device < 0) return;
    const std::lock_guard<std::mutex> lk(g_keep_mu);
    if (g_loan.size() <= (size_t) device) g_loan.resize((size_t) device + 1, 0);
    g_loan[(size_t) device] = bytes;
}

uint64_t gpu_loan_asked(int device) {
    const std::lock_guard<std::mutex> lk(g_keep_mu);
    return device >= 0 && (size_t) device < g_loan.size() ? g_loan[(size_t) device] : 0;
}

namespace {

// this boot's link rates (boot_cache.hpp): a line a card, "BUS UUID MB/S" (an integer: no locale's decimal point)
constexpr const char* kLinkCache = "gpu-links.txt";
constexpr const char* kLinkCacheEnv = "LAMINA_LINK_CACHE";

std::string link_id(const GpuInfo& g) { return lower(g.bus_id) + " " + lower(g.uuid); }

// measure_links' copies of 64 MiB: the wake until every link is at its full generation, 1 s at most (0.6 s where one's
// cannot be read), polled every 2 ms; then each link's best of 5 copies, 5 more while 5% faster, 40 rounds at most
constexpr size_t kLinkBytes = 64ull << 20;
constexpr double kWakeMs = 1000.0, kWakeBlindMs = 600.0;
constexpr int kWakePollMs = 2, kLinkReps = 5, kLinkRounds = 40;
constexpr double kLinkFaster = 1.05;

// A card whose link is measured: its buffer, stream and events, made on it
struct LinkCard {
    int dev = -1;
    DeviceBuffer buf;
    Stream s;
    Event a, b;      // timing
    Event done[2];   // the copies in flight, in turn
    long queued = 0;
    void* nvml = nullptr;   // NVML's handle where it reads the link's generation
    bool ok = false, up = false;
};

// card `dev`'s objects made on it (ok: all of them)
void make_link_card(int dev, LinkCard& x) {
    x.dev = dev;
    x.nvml = link_handle(info_of(dev).bus_id);
    x.ok = cudaSetDevice(dev) == cudaSuccess && x.buf.alloc(kLinkBytes) && x.s.create(cudaStreamNonBlocking) &&
           x.a.create(cudaEventDefault) && x.b.create(cudaEventDefault) && x.done[0].create(cudaEventDisableTiming) &&
           x.done[1].create(cudaEventDisableTiming);
}

// two copies from `host` in flight on x's link, a new one as soon as one is done: false where one cannot be queued
bool keep_two_copies(LinkCard& x, const void* host) {
    if (cudaSetDevice(x.dev) != cudaSuccess) return false;
    while (x.queued < 2 || cudaEventQuery(x.done[x.queued % 2]) == cudaSuccess) {
        if (cudaMemcpyAsync(x.buf, host, kLinkBytes, cudaMemcpyHostToDevice, x.s) != cudaSuccess ||
            cudaEventRecord(x.done[x.queued % 2], x.s) != cudaSuccess)
            return false;
        ++x.queued;
    }
    return true;
}

// The links woken, all at once: an idle one runs at PCIe 1.0 or 2.0 rates until 0.2-0.5 s of copies raise its
// P-state (P8, or a display's P5), and its link with it.  Two copies in flight on each: with the link idle between
// pairs of copies, for no more than the 2 ms between the polls, the 5070 Ti stayed in P5.  Until each link is at its
// full generation (`all_known`: every card's readable), else for the fixed time.  (Waiting for a P-state of P2 or
// faster ran into the 1 s limit on cold starts, the 5070 Ti's link at PCIe 5.0 by then.)  A card whose copies fail is
// left out (ok false).
void wake_links(std::vector<LinkCard>& cards, const void* host, bool all_known) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        bool up = true;
        for (LinkCard& x : cards) {
            if (!x.ok) continue;
            x.ok = keep_two_copies(x, host);
            x.up = x.up || awake(x.nvml);
            up = up && x.up;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if ((all_known && up) || ms >= (all_known ? kWakeMs : kWakeBlindMs)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(kWakePollMs));
    }
    for (LinkCard& x : cards)
        if (x.ok) x.ok = cudaSetDevice(x.dev) == cudaSuccess && cudaStreamSynchronize(x.s) == cudaSuccess;
}

// one timed copy from `host` into x: GB/s, 0 where it failed
double one_copy(LinkCard& x, const void* host) {
    float ms = 0;
    const bool done = cudaSetDevice(x.dev) == cudaSuccess && cudaEventRecord(x.a, x.s) == cudaSuccess &&
                      cudaMemcpyAsync(x.buf, host, kLinkBytes, cudaMemcpyHostToDevice, x.s) == cudaSuccess &&
                      cudaEventRecord(x.b, x.s) == cudaSuccess && cudaEventSynchronize(x.b) == cudaSuccess &&
                      cudaEventElapsedTime(&ms, x.a, x.b) == cudaSuccess;
    return done && ms > 0 ? (double) kLinkBytes / (double) ms / 1e6 : 0.0;
}

// x's link alone, GB/s: the best of five copies, and of five more while those were still faster.  A link can report its
// full generation before it copies at it: about one start in fifty the 5070 Ti's first five read 7.3 GB/s here (54 in
// the others), which left its prefetch off and, with "auto", would put it behind a 3090.
double time_link(LinkCard& x, const void* host) {
    double rate = 0;
    for (int round = 0; x.ok && round < kLinkRounds; ++round) {
        double best = 0;
        for (int r = 0; r < kLinkReps; ++r) best = std::max(best, one_copy(x, host));
        const bool faster = best > kLinkFaster * rate;
        rate = std::max(rate, best);
        if (!faster) break;
    }
    return rate;
}

// The links of `devices` measured: their pinned host-to-device rates (GB/s, 0 where a card's copies could not be
// made), and in `sure` whether NVML saw each link at its full generation before its copies were timed.
std::vector<double> measure_links(const std::vector<int>& devices, std::vector<char>& sure) {
    const size_t n = devices.size();
    std::vector<double> out(n, 0.0);
    sure.assign(n, 0);
    {
        HostAlloc host;
        std::vector<LinkCard> cards(n);
        const bool pinned = host.alloc(kLinkBytes, cudaHostAllocPortable);
        bool all_known = true;   // every GPU's link generation readable
        for (size_t i = 0; i < n && pinned; ++i) {
            make_link_card(devices[i], cards[i]);
            all_known = all_known && (!cards[i].ok || cards[i].nvml != nullptr);
        }
        wake_links(cards, host, all_known);
        for (size_t i = 0; i < n; ++i) {
            out[i] = time_link(cards[i], host);
            sure[i] = cards[i].ok && cards[i].up;
        }
    }
    (void) cudaGetLastError();   // (the cards' objects given back)
    return out;
}

}   // namespace

std::vector<GpuProbe> probe_gpus(const std::vector<int>& devices, int main_device) {
    const size_t n = devices.size();
    std::vector<GpuProbe> out(n);
    const std::filesystem::path file = boot_cache_file(kLinkCache, kLinkCacheEnv);
    const std::string key = boot_key();
    std::map<std::string, double> kept;   // this boot's rates, by link_id
    for (const std::string& line : boot_cache_read(file, key)) {
        std::istringstream in(line);
        std::string bus, uuid;
        long long mbps = 0;
        if (in >> bus >> uuid >> mbps && mbps > 0) kept[bus + " " + uuid] = (double) mbps / 1000.0;
    }
    std::vector<int> fresh;   // the devices this boot has no rate of, and their places in `out`
    std::vector<size_t> at;
    std::vector<std::string> ids(n);
    for (size_t i = 0; i < n; ++i) {
        const GpuInfo g = info_of(devices[i]);
        out[i].display = desktop(Nvml::get().handle(g.bus_id), g.bus_id, out[i].display_known) || !out[i].display_known;
        ids[i] = link_id(g);
        if (const auto it = kept.find(ids[i]); it != kept.end()) {
            out[i].h2d_gbps = it->second;
            continue;
        }
        fresh.push_back(devices[i]);
        at.push_back(i);
    }
    if (!fresh.empty()) {
        std::vector<char> sure;
        const std::vector<double> rate = measure_links(fresh, sure);
        std::vector<std::string> lines;
        std::set<std::string> now;
        for (size_t k = 0; k < fresh.size(); ++k) {
            out[at[k]].h2d_gbps = rate[k];
            if (rate[k] <= 0 || !sure[k]) continue;   // a link not seen at its full generation is measured again
            lines.push_back(ids[at[k]] + " " + std::to_string(std::llround(rate[k] * 1000.0)));
            now.insert(ids[at[k]]);
        }
        auto keep = [&](const std::string& line) {
            std::istringstream in(line);
            std::string bus, uuid;
            return in >> bus >> uuid && now.count(bus + " " + uuid) == 0;
        };
        if (!lines.empty()) boot_cache_write(file, key, keep, lines);
    }
    cudaSetDevice(main_device);
    return out;
}

struct GpuClocks::State {
    std::mutex mu;
    std::condition_variable cv;
    std::thread thread;
    std::atomic<bool> want{false}, off{false};   // generation nears or runs; a lock was refused
    std::atomic<bool> released{false};           // release_now() came (set under g_nvml_mu): nothing is set after
    bool quit = false;
    uint64_t wishes = 0;                           // counts the calls that change what the locks should be
    std::chrono::steady_clock::time_point due{};   // a release's time
    // per GPU of gpus_: its tier sleeps; its lock is set, and since when
    std::vector<char> asleep, locked;
    std::vector<std::chrono::steady_clock::time_point> since;
};

namespace {
// The one that has held locks (an engine at a time), for release_now.  g_nvml_mu guards it and orders the locking
// thread's calls to NVML with release_now's: a release waits for a lock in flight, and no lock is set after it.
std::mutex g_nvml_mu;
GpuClocks* g_clocks = nullptr;
}   // namespace

void GpuClocks::release_now() {
    const std::lock_guard<std::mutex> lk(g_nvml_mu);
    if (g_clocks == nullptr) return;
    g_clocks->st_->released = true;
    g_clocks->set(false);
}

GpuClocks::~GpuClocks() {
    if (st_ == nullptr) return;
    {
        const std::lock_guard<std::mutex> lk(g_nvml_mu);
        if (g_clocks == this) g_clocks = nullptr;
    }
    {
        const std::lock_guard<std::mutex> lk(st_->mu);
        st_->quit = true;
    }
    st_->cv.notify_all();
    st_->thread.join();
    delete st_;
}

bool GpuClocks::add(int device, const std::string& spec, std::string& why) {
    Gpu g;
    g.device = device;
    char rest = 0;
    if (std::sscanf(spec.c_str(), "%u-%u/%u%c", &g.gr_min, &g.gr_max, &g.mem, &rest) != 3 || g.gr_min == 0 ||
        g.gr_max < g.gr_min) {
        why = "a GPU's clocks are <graphics min>-<graphics max>/<memory> in MHz (1395-2100/9751), not " + spec;
        return false;
    }
    g.nvml = Nvml::get().handle(info_of(device).bus_id);
    // Tried once here, at the start: a card whose lock the driver refuses (the rights it needs, a card without one)
    // runs at the driver's clocks from the start, said on the console, and is left out of the locks.
    std::string refused;
    if (!nvml_lock(g, true, &refused) || !nvml_lock(g, false, &refused)) {
        platform::notice("GPU " + std::to_string(device) + " (" + info_of(device).name +
                         "): its clocks are not locked (" + refused + "): it runs at the driver's clocks");
        return true;
    }
    gpus_.push_back(g);
    return true;
}

bool GpuClocks::locks(int device) const {
    return std::any_of(gpus_.begin(), gpus_.end(), [device](const Gpu& g) { return g.device == device; });
}

// One GPU's locks set or released by NVML; false when refused, with `why`: the clock, NVML's reason and what it needs
// (then nothing of it stays locked).
bool GpuClocks::nvml_lock(const Gpu& g, bool lock, std::string* why) {
    const Nvml& n = Nvml::get();
    int r = -1;
    const char* clock = "graphics";   // the one a refusal is about
    const bool nvml = g.nvml != nullptr && n.lock_graphics != nullptr && n.lock_memory != nullptr &&
                      n.reset_graphics != nullptr && n.reset_memory != nullptr;
    if (nvml) {
        if (lock) {
            r = n.lock_graphics(g.nvml, g.gr_min, g.gr_max);
            if (r == 0 && g.mem > 0) {
                clock = "memory";
                r = n.lock_memory(g.nvml, g.mem, g.mem);
                if (r != 0) n.reset_graphics(g.nvml);
            }
        } else {
            r = n.reset_graphics(g.nvml);
            const int rm = g.mem > 0 ? n.reset_memory(g.nvml) : 0;
            if (r == 0) r = rm;
        }
    }
    if (r == 0) return true;
    // 4: NVML_ERROR_NO_PERMISSION.  NVML documents the graphics clock's lock from Volta on (the RTX 20 series) and the
    // memory clock's from Ampere on (the RTX 30 series), "Not Supported" for a card without one.
    if (why != nullptr)
        *why = std::string(lock ? "its " : "the release of its ") + clock + " clock's lock: " +
               (!nvml || r < 0       ? "no NVML (the NVIDIA driver's nvidia-ml library)"
                : n.error != nullptr ? n.error(r)
                                     : "NVML refused") +
               (r == 4 ? ": the lock needs administrator rights, root on Linux" : "");
    return false;
}

// One GPU's locks set or released; false when refused (said once: `off`), and then nothing of it stays locked.
bool GpuClocks::set_one(const Gpu& g, bool lock) {
    std::string why;
    if (nvml_lock(g, lock, &why)) return true;
    if (lock && !st_->off.exchange(true))
        std::fprintf(stderr, "lamina: GPU %d: %s: it runs at the driver's clocks\n", g.device, why.c_str());
    return false;
}

// Every GPU's locks set or released, whatever its tier does; false when one was refused.
bool GpuClocks::set(bool lock) {
    bool all = true;
    for (const Gpu& g : gpus_) all = set_one(g, lock) && all;
    return all;
}

// One GPU's lock set or released by the locking thread, after a release_now() in flight; false, nothing asked of NVML,
// once release_now() has come.
bool GpuClocks::set_from_thread(const Gpu& g, bool lock) {
    const std::lock_guard<std::mutex> lk(g_nvml_mu);
    return !st_->released && set_one(g, lock);
}

void GpuClocks::run() {
    using clock = std::chrono::steady_clock;
    State& s = *st_;
    std::unique_lock<std::mutex> lk(s.mu);
    const size_t n = gpus_.size();
    while (!s.quit && !s.off.load() && !s.released.load()) {
        // the locks as they should stand: each GPU's whose tier is awake, while generation nears or runs and until
        // a release that is still to come; one call to the driver, then the wishes are read again
        const bool held = s.want.load() || clock::now() < s.due;
        size_t todo = n;
        for (size_t i = 0; i < n && todo == n; ++i)
            if ((held && !s.asleep[i]) != (s.locked[i] != 0)) todo = i;
        if (todo < n) {
            const bool lock = !s.locked[todo];
            lk.unlock();
            const bool ok = set_from_thread(gpus_[todo], lock);
            lk.lock();
            if (lock && !ok) break;   // refused (`off`): none stays locked alone
            s.locked[todo] = lock ? 1 : 0;
            s.since[todo] = clock::now();
            continue;
        }
        const uint64_t seen = s.wishes;
        const auto changed = [&] { return s.quit || s.wishes != seen; };
        bool any = false;
        for (const char c : s.locked) any = any || c != 0;
        if (!s.want.load() && any) s.cv.wait_until(lk, s.due, changed);   // a release is to come
        else s.cv.wait(lk, changed);
    }
    for (size_t i = 0; i < n; ++i) {
        if (!s.locked[i]) continue;
        lk.unlock();
        set_from_thread(gpus_[i], false);   // (released already where release_now came)
        lk.lock();
        s.locked[i] = 0;
    }
}

void GpuClocks::start() {
    if (st_ != nullptr) return;
    st_ = new State;
    st_->asleep.assign(gpus_.size(), 0);
    st_->locked.assign(gpus_.size(), 0);
    st_->since.assign(gpus_.size(), std::chrono::steady_clock::time_point{});
    {   // (before its thread: a release_now from here on reaches it)
        const std::lock_guard<std::mutex> lk(g_nvml_mu);
        g_clocks = this;
    }
    st_->thread = std::thread([this] { run(); });
    set_cuda_fault_release(&GpuClocks::release_now);   // a CUDA fault releases them before it is handed on
    static const int at_exit = std::atexit([] { GpuClocks::release_now(); });   // an exit that skips destructors
    (void) at_exit;
}

void GpuClocks::hold() {
    if (gpus_.empty()) return;
    start();
    if (st_->want.load(std::memory_order_relaxed) || st_->off.load(std::memory_order_relaxed)) return;
    {
        const std::lock_guard<std::mutex> lk(st_->mu);
        st_->want.store(true);
        ++st_->wishes;
    }
    st_->cv.notify_one();
}

void GpuClocks::release_after(double seconds) {
    if (st_ == nullptr || !st_->want.load(std::memory_order_relaxed)) return;
    {
        const std::lock_guard<std::mutex> lk(st_->mu);
        st_->due = std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                          std::chrono::duration<double>(seconds));
        st_->want.store(false);
        ++st_->wishes;
    }
    st_->cv.notify_one();
}

void GpuClocks::sleep(int device, bool asleep) {
    for (size_t i = 0; i < gpus_.size(); ++i) {
        if (gpus_[i].device != device) continue;
        start();
        {
            const std::lock_guard<std::mutex> lk(st_->mu);
            if ((st_->asleep[i] != 0) == asleep) return;
            st_->asleep[i] = asleep ? 1 : 0;
            ++st_->wishes;
        }
        st_->cv.notify_one();
        return;
    }
}

bool GpuClocks::at_speed(int device) const {
    for (size_t i = 0; i < gpus_.size(); ++i) {
        if (gpus_[i].device != device) continue;
        if (st_ == nullptr) return false;   // its lock was never asked for
        if (st_->off.load(std::memory_order_relaxed)) return true;
        const std::lock_guard<std::mutex> lk(st_->mu);
        return st_->locked[i] != 0 &&
               std::chrono::duration<double>(std::chrono::steady_clock::now() - st_->since[i]).count() >=
                   kAtSpeedSeconds;
    }
    return true;
}

}   // namespace lamina::core
