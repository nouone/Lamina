// src/core/adaptive_tier.cpp - see include/lamina/core/adaptive_tier.hpp.
#include "lamina/core/adaptive_tier.hpp"

#include "lamina/core/adaptive_policy.hpp"
#include "lamina/core/cuda_host.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace lamina::core {
namespace {

// the ranking: a candidate is routed kMinUse times at least (decayed counts); one a tier behind holds counts
// kLowerShare of its uses (moving it only shifts work between GPUs); a resident the tiers before it hold goes first
// (kUpperFirst); a swap's candidate is used kMargin more than its victim
constexpr float kMinUse = 2.0f, kLowerShare = 0.5f, kUpperFirst = -1.0f, kMargin = 1.5f;

// the copies: the measured rate a running average keeping 0.8 of its last value; a byte budget's pump sends 64 KiB at
// least, whole pages but a blob's end; a batch is timed from 256 KiB (by bytes) or 4 copies (paced), below which its
// start and end dominate
constexpr double kRateKeep = 0.8;
constexpr uint64_t kMinPumpBytes = 64u << 10, kTimedBytes = 256u << 10, kPage = 4096;
constexpr size_t kTimedCopies = 4;

// candidates the most used first, victims the least used first; ties by expert where the moves must be deterministic
struct ByUse {
    bool most_first, deterministic;
    bool operator()(const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) const {
        const float x = most_first ? a.first : b.first, y = most_first ? b.first : a.first;
        if (x > y) return true;
        if (y > x) return false;
        return deterministic && a.second < b.second;
    }
};

// `mask` marks the experts `res` holds too
void or_resident(std::vector<uint8_t>& mask, const std::vector<int32_t>& res) {
    for (size_t i = 0; i < mask.size(); ++i) mask[i] |= res[i] >= 0 ? 1 : 0;
}

}   // namespace

bool pageable_blobs(const ExpertSource& src, int64_t n_layers, int64_t n_expert) {
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t e = 0; e < n_expert; ++e)
            if (src.in_ram(l, e) && !src.pinned(l, e)) return true;
    return false;
}

AdaptiveTier::~AdaptiveTier() {
    const OnDevice on(dev_, dev_ >= 0);
    if (stream_ != nullptr) cudaStreamSynchronize(stream_);   // the copies in flight landed before their owners free
}

bool AdaptiveTier::init(ExpertCache& cache, ExpertSource& src, std::vector<int32_t>& host_res, int64_t n_layers,
                        int64_t n_expert, int max_moves, std::string& err, int device, bool deterministic_adapt) {
    cache_ = &cache;
    src_ = &src;
    res_ = &host_res;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    max_moves_ = max_moves;
    dev_ = device;
    deterministic_ = deterministic_adapt;
    free_.assign((size_t) n_layers, {});
    OnDevice on(dev_, dev_ >= 0);
    if (!on.ok) {
        res_ = nullptr;   // off
        err = "adaptive tier: " + device_refused(dev_);
        return false;
    }
    bool ok = stream_.create(cudaStreamNonBlocking) && t0_.create(cudaEventDefault) && t1_.create(cudaEventDefault);
    for (Event& e : evs_) ok = ok && e.create(cudaEventDisableTiming);
    batch_stage_.resize(kBatches);
    guard_ = pageable_blobs(src, n_layers, n_expert);
    if (guard_) make_staging();
    if (!ok) {
        res_ = nullptr;   // off
        err = "adaptive tier: cannot create the refill stream";
    }
    return ok;
}

// the pinned staging ring of the pageable sources' slices (guard_), its blocks all free; where it cannot be had, those
// sources are copied as they are
void AdaptiveTier::make_staging() {
    stage_free_.clear();
    if (!stage_arena_.alloc(kStageBlocks * kStageBlock, cudaHostAllocDefault)) {
        std::fprintf(stderr, "lamina: adaptive tier staging arena unavailable, copying pageable sources directly\n");
        std::fflush(stderr);
        return;
    }
    stage_free_.resize(kStageBlocks);
    std::iota(stage_free_.begin(), stage_free_.end(), size_t{0});
}

int64_t AdaptiveTier::free_slots() const {
    int64_t n = 0;
    for (const auto& f : free_) n += (int64_t) f.size();
    return n;
}

uint64_t AdaptiveTier::bytes_of(const Move& m) const { return src_->layout().blob_bytes(m.layer); }

void AdaptiveTier::evict(const Move& m) {
    if (m.out >= 0) (*res_)[(size_t) (m.layer * n_expert_ + m.out)] = kNotResident;   // a miss from now on
}

AdaptiveTier::Copied AdaptiveTier::copy(const Move& m, uint64_t off, uint64_t n, std::string& err) {
    const uint8_t* b = src_->blob(m.layer, m.in);
    if (b == nullptr) {
        err = kCopyFailed;
        return Copied::failed;
    }
    const void* src = b + off;
    if (stage_arena_ != nullptr && n <= kStageBlock && !src_->pinned(m.layer, m.in)) {
        if (stage_free_.empty()) return Copied::blocked;
        const size_t blk = stage_free_.back();
        stage_free_.pop_back();
        uint8_t* s = (uint8_t*) stage_arena_.get() + blk * kStageBlock;
        std::memcpy(s, b + off, (size_t) n);   // the slice goes whole into the block's start
        stage_used_.push_back(blk);
        src = s;
    }
    cp_dst_.push_back(cache_->device_slot(m.slot) + off);
    cp_src_.push_back(src);
    cp_bytes_.push_back((size_t) n);
    sent_bytes += n;
    return Copied::queued;
}

bool AdaptiveTier::send(std::string& err) {
    const bool ok = copy_blobs(cp_dst_.data(), cp_src_.data(), cp_bytes_.data(), cp_dst_.size(), stream_);
    cp_dst_.clear();
    cp_src_.clear();
    cp_bytes_.clear();
    if (!ok) err = kCopyFailed;
    return ok;
}

// Takes the last timed copies' rate once they have landed; then starts timing these when `worth` (long enough for
// their start and end not to dominate) and none are being timed.
bool AdaptiveTier::time_begin(bool worth) {
    float took = 0;
    if (timed_ > 0 && cudaEventQuery(t1_) == cudaSuccess && cudaEventElapsedTime(&took, t0_, t1_) == cudaSuccess &&
        took > 0) {
        const double r = (double) timed_ / (double) took;
        rate_ = rate_ > 0 ? kRateKeep * rate_ + (1.0 - kRateKeep) * r : r;
        timed_ = 0;
    }
    return worth && timed_ == 0 && cudaEventRecord(t0_, stream_) == cudaSuccess;
}

// After a batch of copies: its timing, and its event in the ring, with the moves sent so far (a full ring's newest
// event takes this batch too).
bool AdaptiveTier::end_batch(bool timed, uint64_t bytes, std::string& err) {
    if (timed) {
        if (cudaEventRecord(t1_, stream_) != cudaSuccess) {
            err = kCopyFailed;
            return false;
        }
        timed_ = bytes;
    }
    // (a guarded tier's kMaxFlying cap keeps the ring from filling)
    if (flying_ < kBatches) ++flying_;
    const int i = (first_ + flying_ - 1) % kBatches;
    batch_sent_[i] = sent_;
    batch_stage_[i] = std::move(stage_used_);   // the batch owns its staging blocks until it retires
    stage_used_.clear();
    if (cudaEventRecord(evs_[i], stream_) != cudaSuccess) {
        err = kCopyFailed;
        return false;
    }
    return true;
}

void AdaptiveTier::stage(uint64_t bytes) {
    uint64_t have = 0;
    for (size_t i = sent_; i < staged_; ++i) have += bytes_of(queued_[i]);
    have -= off_;
    for (; staged_ < queued_.size() && have < bytes; ++staged_) {
        evict(queued_[staged_]);
        have += bytes_of(queued_[staged_]);
    }
}

// A pump's start: false where it is to send nothing now - a guarded tier at its flight cap, as it never blocks the host
// thread that launches the second GPU's graphs (the windows' pumps go on)
bool AdaptiveTier::room_to_send() {
    if (!guard_) return true;
    retire();
    return flying_ < (int) kMaxFlying;
}

// A batch's start on the stream, its GPU current: after the work that may read its slots (set_after), timed when
// `worth` (time_begin); false with `err`
bool AdaptiveTier::begin_batch(bool worth, bool& timed, std::string& err) {
    if (after_ != nullptr && cudaStreamWaitEvent(stream_, after_, 0) != cudaSuccess) {
        err = kCopyFailed;
        return false;
    }
    timed = time_begin(worth);
    return true;
}

bool AdaptiveTier::pump_bytes(uint64_t bytes, std::string& err) {
    if (!room_to_send() || sent_ >= staged_ || bytes < kMinPumpBytes) return true;
    OnDevice on(dev_, dev_ >= 0);
    bool timed = false;
    if (!begin_batch(bytes >= kTimedBytes, timed, err)) return false;
    uint64_t done = 0;
    while (sent_ < staged_ && done < bytes) {
        const Move& m = queued_[sent_];
        const uint64_t blob = bytes_of(m);
        uint64_t n = std::min(bytes - done, blob - off_);
        if (off_ + n < blob) n &= ~(kPage - 1);   // whole pages, but the blob's end
        if (n == 0) break;
        const Copied c = copy(m, off_, n, err);
        if (c == Copied::failed) return false;
        if (c == Copied::blocked) break;   // nothing staged for this slice: it goes in a later batch
        done += n;
        off_ += n;
        if (off_ == blob) {
            off_ = 0;
            ++sent_;
        }
    }
    if (done == 0) return true;
    return send(err) && end_batch(timed, done, err);
}

bool AdaptiveTier::pump(uint64_t budget, uint64_t& sent, std::string& err) {
    sent = 0;
    if (refilling()) budget = refill_batch_;
    if (!room_to_send()) return true;
    size_t n = 0;
    for (uint64_t want = 0; sent_ + n < queued_.size(); ++n) {
        const uint64_t b = bytes_of(queued_[sent_ + n]);
        if (want + b > budget) break;
        want += b;
    }
    if (n == 0) return true;
    OnDevice on(dev_, dev_ >= 0);
    bool timed = false;
    if (!begin_batch(n >= kTimedCopies, timed, err)) return false;
    // the copies are only submitted by send() below, so evicting after queueing one keeps the resident out of the
    // table before its slot is written; a blocked copy leaves its move queued, its resident in place
    uint64_t sub = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t mb = bytes_of(queued_[sent_]);
        const Copied c = copy(queued_[sent_], 0, mb, err);
        if (c == Copied::failed) return false;
        if (c == Copied::blocked) break;
        evict(queued_[sent_]);
        ++sent_;
        sub += mb;
    }
    sent = sub;
    if (sub == 0) return true;
    staged_ = sent_;
    return send(err) && end_batch(timed, sent, err);
}

bool AdaptiveTier::refill(const std::vector<std::array<int32_t, 3>>& moves, uint64_t batch, bool by_window,
                          std::string& err) {
    if (moves.empty()) return true;
    for (const auto& m : moves) {
        queued_.push_back({m[0], m[1], -1, m[2]});
        pending_.emplace_back(m[0] * (int32_t) n_expert_ + m[1], m[2]);
        ++fills;
    }
    refill_batch_ = batch;
    refill_end_ = queued_.size();
    while (!by_window && refilling()) {
        const size_t s0 = sent_;
        const uint64_t o0 = off_;
        if (!pump_all(err)) return false;
        if (sent_ == s0 && off_ == o0) break;   // a guarded pump at its flight cap: the windows' pumps go on
    }
    return true;
}

bool AdaptiveTier::refill_step(std::string& err) {
    const OnDevice on(dev_, dev_ >= 0);
    const bool sent = pump_all(err);
    if (cudaStreamSynchronize(stream_) != cudaSuccess && sent) {
        err = kSyncFailed;
        return false;
    }
    apply_pending(false);
    return sent;
}

bool AdaptiveTier::adapt(std::vector<float>& usage, std::string& err, bool decay) {
    const auto t0 = std::chrono::steady_clock::now();
    if (latched(err)) return false;
    apply_pending(deterministic_);
    if (latched(err)) return false;
    if (wait_ && admitted_ < queued_.size()) return true;   // the last update's moves still under way
    if (asleep_ || !refilling()) {
        drop_unstaged();
        forget_admitted();
        if (!asleep_) rank(usage);   // no new move while its GPU sleeps (the unstaged ones went above)
    }
    if (decay)   // the counts decay as ever
        for (float& v : usage) v *= decay_;
    if (!asleep_ && deterministic_ && !submit_now(err)) return false;
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool AdaptiveTier::latched(std::string& err) const {
    if (failed_.empty()) return false;
    err = failed_;
    return true;
}

// the queued moves whose residents are still in place give way to this call's (ranked again if still worth it)
void AdaptiveTier::drop_unstaged() {
    for (size_t i = staged_; i < queued_.size(); ++i) {
        const Move& m = queued_[i];
        if (m.out >= 0) {
            --swaps;
        } else {
            free_[(size_t) m.layer].push_back(m.slot);
            --fills;
        }
    }
    dropped += (int64_t) (queued_.size() - staged_);
    queued_.resize(staged_);
    pending_.resize(staged_);
    refill_end_ = std::min(refill_end_, staged_);
}

// the admitted moves out of the queue, the ring's and the queue's indices rebased
void AdaptiveTier::forget_admitted() {
    queued_.erase(queued_.begin(), queued_.begin() + (ptrdiff_t) admitted_);
    pending_.erase(pending_.begin(), pending_.begin() + (ptrdiff_t) admitted_);
    for (int b = 0; b < flying_; ++b) batch_sent_[(first_ + b) % kBatches] -= admitted_;
    landed_ -= admitted_;   // apply_pending admitted every landed move before this, so landed_ == admitted_ here
    sent_ -= admitted_;
    staged_ -= admitted_;
    refill_end_ -= std::min(refill_end_, admitted_);
    admitted_ = 0;
}

// what the ranking leaves alone: the experts still under way here, those the tiers before it hold or stage, and those
// the tiers behind it hold, awake
void AdaptiveTier::mark_others() {
    blocked_.assign((size_t) (n_layers_ * n_expert_), 0);
    for (const auto& pr : pending_) blocked_[(size_t) pr.first] = 1;
    if (!uppers_.empty()) {
        upper_has_.assign((size_t) (n_layers_ * n_expert_), 0);
        for (const AdaptiveTier* up : uppers_) {
            or_resident(upper_has_, *up->res_);
            for (size_t i = 0; i < up->staged_; ++i) upper_has_[(size_t) up->pending_[i].first] = 1;
        }
    }
    if (!lowers_.empty()) {
        lower_has_.assign((size_t) (n_layers_ * n_expert_), 0);
        for (const AdaptiveTier* lo : lowers_)
            if (!lo->asleep_) or_resident(lower_has_, *lo->res_);   // (its experts are the CPU's while it sleeps)
    }
}

// this call's moves, the best first and at most max_moves_ of them, queued
void AdaptiveTier::rank(const std::vector<float>& usage) {
    mark_others();
    moves_.clear();
    for (int64_t l = 0; l < n_layers_; ++l) rank_layer(l, usage);
    std::sort(moves_.begin(), moves_.end(), [this](const AdaptiveMoveOrder& a, const AdaptiveMoveOrder& b) {
        return adaptive_move_less(a, b, deterministic_);
    });
    if ((int) moves_.size() > max_moves_) moves_.resize((size_t) max_moves_);
    queue();
}

// layer l's moves: its candidates the most used first into its free slots, the rest in place of the least used
// residents while clearly more used
void AdaptiveTier::rank_layer(int64_t l, const std::vector<float>& usage) {
    cand_.clear();
    vict_.clear();
    const float* u = usage.data() + l * n_expert_;
    const int32_t* r = res_->data() + l * n_expert_;
    const uint8_t* bl = blocked_.data() + l * n_expert_;
    const uint8_t* up = !uppers_.empty() ? upper_has_.data() + l * n_expert_ : nullptr;
    const uint8_t* lo = !lowers_.empty() ? lower_has_.data() + l * n_expert_ : nullptr;
    for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
        const float ue = lo != nullptr && lo[e] ? kLowerShare * u[e] : u[e];
        if (r[e] < 0) {
            if (ue >= kMinUse && !bl[e] && (up == nullptr || !up[e]) && src_->in_ram(l, e)) cand_.emplace_back(ue, e);
        } else if (r[e] >= frozen_) {
            vict_.emplace_back(up != nullptr && up[e] ? kUpperFirst : u[e], e);
        }
    }
    if (cand_.empty()) return;
    std::sort(cand_.begin(), cand_.end(), ByUse{true, deterministic_});
    const std::vector<int32_t>& fr = free_[(size_t) l];
    size_t c = 0;
    for (; c < cand_.size() && c < fr.size(); ++c)   // an empty slot: out < 0
        moves_.push_back({cand_[c].first, (int32_t) l, cand_[c].second, -1, fr[fr.size() - 1 - c]});
    const size_t nv = std::min(cand_.size() - c, vict_.size());
    std::partial_sort(vict_.begin(), vict_.begin() + (ptrdiff_t) nv, vict_.end(), ByUse{false, deterministic_});
    for (size_t i = 0; i < nv; ++i, ++c) {
        if (cand_[c].first < vict_[i].first + kMargin) break;   // not clearly more used
        moves_.push_back(
            {cand_[c].first - vict_[i].first, (int32_t) l, cand_[c].second, vict_[i].second, r[vict_[i].second]});
    }
}

// a move counts once queued; its resident leaves when it is staged (or sent, paced), its expert comes once landed
void AdaptiveTier::queue() {
    for (const AdaptiveMoveOrder& m : moves_) {
        if (m.out >= 0) {
            ++swaps;
        } else {
            std::vector<int32_t>& fr = free_[(size_t) m.layer];
            fr.erase(std::find(fr.begin(), fr.end(), m.slot));
            ++fills;
        }
        queued_.push_back({m.layer, m.in, m.out, m.slot});
        pending_.emplace_back((int32_t) (m.layer * n_expert_ + m.in), m.slot);
    }
}

// deterministic: the whole queue sent now, a failure latched for the next call
bool AdaptiveTier::submit_now(std::string& err) {
    if (pump_all(err)) return true;
    failed_ = err;
    return false;
}

bool AdaptiveTier::pump_all(std::string& err) {
    if (paced_) {
        uint64_t sent = 0;
        return pump(UINT64_MAX, sent, err);
    }
    const uint64_t bytes = refilling() ? refill_batch_ : UINT64_MAX;
    stage(bytes);
    return pump_bytes(bytes, err);
}

// Retires the batches whose events have landed: advances the ring, frees their staging blocks and raises `landed_` to
// the highest moves-sent index among them.  The pumps retire batches too (for their staging blocks and the kMaxFlying
// cap), so the index is kept in `landed_` for apply_pending whoever retired the batch: a landed move never admitted
// would leave its evicted resident's slot empty, and an update waiting for the last one's moves would never rank again.
void AdaptiveTier::retire() {
    for (; flying_ > 0 && cudaEventQuery(evs_[first_]) == cudaSuccess; first_ = (first_ + 1) % kBatches, --flying_) {
        for (const size_t blk : batch_stage_[first_]) stage_free_.push_back(blk);   // its copies have read the blocks
        batch_stage_[first_].clear();
        landed_ = std::max(landed_, batch_sent_[first_]);
    }
}

// Sends every queued move.  A guarded pump stops at the flight cap or with the staging ring empty: then the stream is
// waited for, which retires its batches and frees their blocks.
bool AdaptiveTier::send_rest(std::string& err) {
    while (sent_ < queued_.size()) {
        const size_t before = sent_;
        if (!pump_all(err)) return false;
        if (sent_ != before) continue;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {   // (nothing would retire: the pumps would spin)
            err = kSyncFailed;
            return false;
        }
        retire();
    }
    return true;
}

void AdaptiveTier::apply_pending(bool wait) {
    if (deterministic_ && !wait) return;
    if (wait && admitted_ < queued_.size()) {   // send the rest and wait for it
        OnDevice on(dev_, dev_ >= 0);
        std::string err;
        const bool sent = send_rest(err);
        // what went out lands before this returns, a copy failed or not: the callers lend slots next
        if (cudaStreamSynchronize(stream_) != cudaSuccess && sent) err = kSyncFailed;
        if (!err.empty()) {
            failed_ = err;
            return;
        }
    }
    retire();   // the batches landed, oldest first (or already retired by a pump: landed_ remembers them)
    if (landed_ <= admitted_) return;
    std::vector<int32_t>& res = *res_;
    for (; admitted_ < landed_; ++admitted_) res[(size_t) pending_[admitted_].first] = pending_[admitted_].second;
}

}   // namespace lamina::core
