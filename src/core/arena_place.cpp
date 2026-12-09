// src/core/arena_place.cpp - --arena-place: the expert arena's blobs placed by the RAM's measured read rate.
//
// Where the pinned blocks land in physical memory is the OS's choice, made from its free lists at the start.  On RAM
// with a slower region (unpaired DIMMs: two 32 GB and two 48 GB modules leave 32 GB read from one channel, ~37 GB/s
// against ~58 with 8 cores) that choice varies with what ran before: 2-25 GiB of UD-Q4_K_XL's 72 GiB arena in
// back-to-back starts, whole layers' blocks at a time.  The CPU reads only the experts no GPU holds; the ones that stay
// on a GPU (the caller's: below the slots its prompt path borrows) take the slow places.  Blocks of the same blob size
// take each other's experts, so a layer whose whole block is slow keeps its CPU experts elsewhere.  The GPU tiers
// still move experts as a conversation goes (on fixed text 8-17% of the CPU's expert reads were from slow places
// afterwards, 18-30% without the moves): between requests the swaps follow them (replan, replace_some).
#include "lamina/core/expert_source.hpp"

#include "lamina/core/arena_place.hpp"

#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/units.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <thread>
#include <vector>

namespace lamina::core {

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<uint64_t> g_sink{0};   // the reads' results, so that they happen

// One thread on each physical core (the caller's on the last), all running the same task on a spin barrier: the
// arena's places are timed one at a time with every core reading a share, as the CPU pool reads experts.
class Crew {
public:
    Crew() {
        for (const auto& core : lamina::kernels::cpu::physical_cores())
            if (!core.empty()) cpus_.push_back(core.front());
        if (cpus_.empty()) cpus_.push_back(-1);
        std::rotate(cpus_.begin(), cpus_.end() - 1, cpus_.end());
        n_ = (int) cpus_.size();
        prev_ = lamina::kernels::cpu::pin_current_thread(cpus_[0]);
        for (int t = 1; t < n_; ++t)
            th_.emplace_back([this, t] {
                (void) lamina::kernels::cpu::pin_current_thread(cpus_[(size_t) t]);
                uint64_t seen = 0;
                for (;;) {
                    const uint64_t g = go_.load(std::memory_order_acquire);
                    if (g == seen) {
                        lamina::platform::cpu_relax();
                        continue;
                    }
                    seen = g;
                    if (quit_.load()) return;
                    (*task_)(t);
                    done_.fetch_add(1, std::memory_order_acq_rel);
                }
            });
    }
    ~Crew() {
        quit_.store(true);
        go_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& t : th_) t.join();
        lamina::kernels::cpu::restore_thread_affinity(prev_);
    }
    int size() const { return n_; }
    void run(const std::function<void(int)>& task) {
        task_ = &task;
        done_.store(0, std::memory_order_relaxed);
        go_.fetch_add(1, std::memory_order_acq_rel);
        task(0);
        while (done_.load(std::memory_order_acquire) < n_ - 1) lamina::platform::cpu_relax();
    }

private:
    std::vector<int> cpus_;
    int n_ = 1;
    lamina::kernels::cpu::ThreadAffinity prev_;
    std::vector<std::thread> th_;
    const std::function<void(int)>* task_ = nullptr;
    std::atomic<uint64_t> go_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> quit_{false};
};

void read_words(const uint8_t* p, uint64_t bytes) {
    const uint64_t* w = (const uint64_t*) p;
    const uint64_t n = bytes / 8;
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, i = 0;
    for (; i + 4 <= n; i += 4) {
        a0 ^= w[i];
        a1 ^= w[i + 1];
        a2 ^= w[i + 2];
        a3 ^= w[i + 3];
    }
    for (; i < n; ++i) a0 ^= w[i];
    g_sink.fetch_xor(a0 ^ a1 ^ a2 ^ a3, std::memory_order_relaxed);
}

}   // namespace

PlaceRates time_places(size_t n, const std::function<const uint8_t*(size_t)>& addr,
                       const std::function<uint64_t(size_t)>& bytes) {
    PlaceRates r;
    r.gbs.assign(n, 0.0f);
    if (n == 0) return r;
    Crew crew;
    const int T = crew.size();
    r.cores = T;
    const uint8_t* p = nullptr;
    uint64_t b = 0;
    const std::function<void(int)> read = [&](int t) {
        const uint64_t per = b / (uint64_t) T / 64 * 64, from = per * (uint64_t) t;
        read_words(p + from, t == T - 1 ? b - from : per);
    };
    auto time_one = [&](size_t q) {
        p = addr(q);
        b = bytes(q);
        const auto s = Clock::now();
        crew.run(read);
        const double sec = std::chrono::duration<double>(Clock::now() - s).count();
        r.gbs[q] = std::max(r.gbs[q], (float) ((double) b / sec / 1e9));
    };
    for (size_t q = 0; q < n; ++q) time_one(q);
    std::vector<float> sorted = r.gbs;
    std::sort(sorted.begin(), sorted.end());
    r.fast = sorted[n * 9 / 10];
    r.median = sorted[n / 2];
    r.p10 = sorted[n / 10];
    r.cut = 0.85f * r.fast;
    for (size_t q = 0; q < n; ++q)
        if (r.gbs[q] < r.cut) time_one(q);
    return r;
}

int64_t ArenaExpertSource::place_block(size_t q) const {
    return (int64_t) (std::upper_bound(place_off_.begin(), place_off_.end(), (int64_t) q) - place_off_.begin()) - 1;
}

uint8_t* ArenaExpertSource::place_addr(size_t q) const {
    const int64_t b = place_block(q);
    return layer_base_[(size_t) b] + (uint64_t) ((int64_t) q - place_off_[(size_t) b]) * lay_->blob_bytes(b);
}

void ArenaExpertSource::note_swap(size_t q1, size_t q2) {
    const int64_t b1 = place_block(q1), b2 = place_block(q2);
    const int32_t i1 = place_occ_[q1], i2 = place_occ_[q2];
    idx_[(size_t) i1] = (int32_t) ((int64_t) q2 - place_off_[(size_t) b2]);
    blk_[(size_t) i1] = (int32_t) b2;
    idx_[(size_t) i2] = (int32_t) ((int64_t) q1 - place_off_[(size_t) b1]);
    blk_[(size_t) i2] = (int32_t) b1;
    place_occ_[q1] = i2;
    place_occ_[q2] = i1;
}

std::vector<std::pair<size_t, size_t>> ArenaExpertSource::plan_swaps(const std::vector<int32_t>& rank,
                                                                     const std::vector<uint8_t>& on_gpu) const {
    // in each class of blocks with equal blobs, the fast places for the experts that deserve them: the CPU's hottest,
    // its coldest, then the GPUs' coldest; the swaps move the others' out of the slow places
    const auto& lay = *lay_;
    const int64_t L = (int64_t) layer_base_.size(), E = n_expert_;
    std::map<uint64_t, std::vector<int64_t>> classes;
    for (int64_t b = 0; b < L; ++b)
        if (place_off_[(size_t) b + 1] > place_off_[(size_t) b]) classes[lay.blob_bytes(b)].push_back(b);
    auto key = [&](int32_t i) {
        const int64_t r = rank[(size_t) i] >= 0 ? rank[(size_t) i] : L * E + i;
        return on_gpu[(size_t) i] != 0 ? 4 * L * E - r : r;
    };
    std::vector<int64_t> class_of(place_occ_.size(), 0);   // a place's class: its block's blob size
    for (const auto& [bb, blocks] : classes)
        for (const int64_t b : blocks)
            for (int64_t q = place_off_[(size_t) b]; q < place_off_[(size_t) b + 1]; ++q)
                class_of[(size_t) q] = (int64_t) bb;
    std::vector<std::pair<size_t, size_t>> swaps = plan_place_swaps(   // (slow place, fast place)
        place_occ_.size(), [&](size_t q) { return class_of[q]; }, [&](size_t q) { return key(place_occ_[q]); },
        [&](size_t q) { return place_slow_[q] != 0; });
    // the CPU's hottest expert's first, over all classes (replace_some makes them in this order)
    std::stable_sort(swaps.begin(), swaps.end(),
                     [&](const auto& a, const auto& b) { return key(place_occ_[a.first]) < key(place_occ_[b.first]); });
    return swaps;
}

// the places: the mapped blocks' blobs, each block's first and the (layer, expert) in each; how many (0: none)
size_t ArenaExpertSource::index_places() {
    const int64_t L = (int64_t) layer_base_.size(), E = n_expert_;
    if (idx_.empty()) {   // each blob at its expert index
        idx_.resize((size_t) (L * E));
        for (int64_t i = 0; i < L * E; ++i) idx_[(size_t) i] = (int32_t) (i % E);
    }
    if (blk_.empty()) {
        blk_.resize((size_t) (L * E));
        for (int64_t i = 0; i < L * E; ++i) blk_[(size_t) i] = (int32_t) (i / E);
    }
    place_off_.assign((size_t) L + 1, 0);
    auto placed = [&](int64_t i) { return idx_[(size_t) i] >= 0 && layer_mapped(blk_[(size_t) i]); };
    for (int64_t i = 0; i < L * E; ++i)
        if (placed(i)) ++place_off_[(size_t) blk_[(size_t) i] + 1];
    for (int64_t b = 0; b < L; ++b) place_off_[(size_t) b + 1] += place_off_[(size_t) b];
    const size_t n = (size_t) place_off_[(size_t) L];
    if (n == 0) {
        place_off_.clear();
        return 0;
    }
    place_occ_.assign(n, -1);
    for (int64_t i = 0; i < L * E; ++i)
        if (placed(i)) place_occ_[(size_t) (place_off_[(size_t) blk_[(size_t) i]] + idx_[(size_t) i])] = (int32_t) i;
    return n;
}

// the places whose experts are on no GPU (the slow ones alone with `slow_only`)
int64_t ArenaExpertSource::cpu_places(const std::vector<uint8_t>& on_gpu, bool slow_only) const {
    int64_t k = 0;
    for (size_t q = 0; q < place_occ_.size(); ++q)
        k += (!slow_only || place_slow_[q]) && on_gpu[(size_t) place_occ_[q]] == 0;
    return k;
}

void ArenaExpertSource::swap_places(size_t q1, size_t q2, uint8_t* tmp) {
    swap_blobs(place_addr(q1), place_addr(q2), (size_t) lay_->blob_bytes(place_block(q1)), tmp);
}

// the swaps at once, every core taking the next one through a buffer of its own; the bytes moved
uint64_t ArenaExpertSource::swap_now(const std::vector<std::pair<size_t, size_t>>& swaps) {
    Crew crew;
    std::atomic<size_t> next{0};
    std::vector<std::vector<uint8_t>> tmp((size_t) crew.size(), std::vector<uint8_t>(lay_->max_blob));
    crew.run([&](int t) {
        for (size_t k; (k = next++) < swaps.size();)
            swap_places(swaps[k].first, swaps[k].second, tmp[(size_t) t].data());
    });
    uint64_t moved = 0;
    for (const auto& [q1, q2] : swaps) {
        note_swap(q1, q2);
        moved += 2 * lay_->blob_bytes(place_block(q1));
    }
    return moved;
}

// LAMINA_LOAD_VERIFY: the two blobs of a swap made (in `buf`, room for the largest) read again from the model and
// compared; false with the reason
bool ArenaExpertSource::swap_verified(size_t q1, size_t q2, uint8_t* buf, std::string& why) {
    for (const int32_t i : {place_occ_[q1], place_occ_[q2]}) {
        const int64_t l = i / n_expert_, e = i % n_expert_;
        if (!read_file_blob(l, e, buf, why)) return false;
        if (std::memcmp(buf, blob(l, e), (size_t) lay_->blob_bytes(l)) != 0) {
            why =
                "layer " + std::to_string(l) + " expert " + std::to_string(e) + " differs from the model after a move";
            return false;
        }
    }
    return true;
}

// LAMINA_LOAD_VERIFY: every blob place() moved checked, the outcome added to `line`
bool ArenaExpertSource::verify_swaps(const std::vector<std::pair<size_t, size_t>>& swaps, std::string& line) {
    std::vector<uint8_t> buf(lay_->max_blob);
    std::string why;
    for (const auto& [q1, q2] : swaps)
        if (!swap_verified(q1, q2, buf.data(), why)) {
            line += "; LAMINA_LOAD_VERIFY: " + why;
            return false;
        }
    line += "; LAMINA_LOAD_VERIFY: " + std::to_string(2 * swaps.size()) + " moved blobs equal to the model's";
    return true;
}

bool ArenaExpertSource::place(const std::vector<int32_t>& rank, const std::vector<uint8_t>& on_gpu, std::string& line) {
    const auto& lay = *lay_;
    const int64_t L = (int64_t) layer_base_.size(), E = n_expert_;
    if (L == 0 || rank.size() != (size_t) (L * E) || on_gpu.size() != (size_t) (L * E)) {
        line = "--arena-place: no arena, or a ranking for a different geometry";
        return true;
    }
    // LAMINA_ARENA_PLACE_DRY=1 (the A/B arm): times and reports, moves nothing, now or between requests
    const char* dry_env = std::getenv("LAMINA_ARENA_PLACE_DRY");
    place_dry_ = dry_env != nullptr && std::atoi(dry_env) != 0;
    const size_t n = index_places();
    if (n == 0) {
        line = "--arena-place: no pinned, mapped blocks";
        return true;
    }

    // ---- each place's read rate: every place once, then the slow ones again (the best of two)
    const auto t0 = Clock::now();
    const PlaceRates rates = time_places(
        n, [&](size_t q) -> const uint8_t* { return place_addr(q); },
        [&](size_t q) { return (uint64_t) lay.blob_bytes(place_block(q)); });
    place_slow_.assign(n, 0);
    std::vector<float> slow_gbs;
    uint64_t slow_bytes = 0;
    for (size_t q = 0; q < n; ++q)
        if (rates.gbs[q] < rates.cut) {
            place_slow_[q] = 1;
            slow_gbs.push_back(rates.gbs[q]);
            slow_bytes += lay.blob_bytes(place_block(q));
        }
    std::sort(slow_gbs.begin(), slow_gbs.end());
    const double t_time = std::chrono::duration<double>(Clock::now() - t0).count();
    const int64_t cpu_n = cpu_places(on_gpu, false), cpu_slow = cpu_places(on_gpu, true);
    const std::vector<std::pair<size_t, size_t>> swaps = plan_swaps(rank, on_gpu);

    // ---- the swaps
    const auto t1 = Clock::now();
    const uint64_t moved = place_dry_ ? 0 : swap_now(swaps);
    char buf[512];
    int len = std::snprintf(buf, sizeof buf,
                            "--arena-place: %zu places timed in %.1f s on %d cores, the fast ones ~%.1f "
                            "GB/s (the median %.1f, the 10th percentile %.1f); %zu slow",
                            n, t_time, rates.cores, (double) rates.fast, (double) rates.median, (double) rates.p10,
                            slow_gbs.size());
    if (!slow_gbs.empty())
        len += std::snprintf(buf + len, sizeof buf - (size_t) len, " (%.2f GiB, ~%.1f GB/s)",
                             (double) slow_bytes / kGiB, (double) slow_gbs[slow_gbs.size() / 2]);
    std::snprintf(buf + len, sizeof buf - (size_t) len,
                  "; of the %lld experts on no GPU, %lld were in them, %lld are; %zu pairs %s (%.2f GiB in %.1f s)",
                  (long long) cpu_n, (long long) cpu_slow, (long long) cpu_places(on_gpu, true), swaps.size(),
                  place_dry_ ? "to swap (LAMINA_ARENA_PLACE_DRY: none moved)" : "swapped", (double) moved / kGiB,
                  std::chrono::duration<double>(Clock::now() - t1).count());
    line = buf;
    return place_dry_ || !load_verify() || verify_swaps(swaps, line);
}

size_t ArenaExpertSource::replan(const std::vector<int32_t>& rank, const std::vector<uint8_t>& on_gpu) {
    pending_.clear();
    pending_at_ = 0;
    if (place_dry_ || place_occ_.empty() || rank.size() != idx_.size() || on_gpu.size() != idx_.size()) return 0;
    pending_ = plan_swaps(rank, on_gpu);
    return pending_.size();
}

size_t ArenaExpertSource::replace_some(size_t max) {
    if (swap_buf_.size() < lay_->max_blob) swap_buf_.resize(lay_->max_blob);
    for (size_t k = 0; k < max && pending_at_ < pending_.size(); ++k) {
        const auto [q1, q2] = pending_[pending_at_++];
        swap_places(q1, q2, swap_buf_.data());
        note_swap(q1, q2);
        std::string why;
        if (load_verify() && !swap_verified(q1, q2, swap_buf_.data(), why)) {
            std::fprintf(stderr, "ArenaExpertSource: LAMINA_LOAD_VERIFY: %s (a swap between requests)\n", why.c_str());
            std::abort();
        }
    }
    return pending_.size() - pending_at_;
}

}   // namespace lamina::core
