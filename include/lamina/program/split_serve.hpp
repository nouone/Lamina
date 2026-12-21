// include/lamina/program/split_serve.hpp - what the engine paths that split their layers over GPUs (Gemma 4, NemoChonk)
// share beyond their forwards: the layer split's command line (SplitArgs), an answer's loop (answer), the conversation
// cache over the engine's state (SplitCache) and the engine protocol's loop (SplitServe). Header-only: templates over
// the path's Engine, which provides
//   kFamily, kWindow (a decode or verify window's rows), kRewind (cells its state goes back without a checkpoint),
//   kDrafts (it drafts: drafted() and Window), kPictures (it reads pictures: vision, img), kWholePictures (a
//   picture's rows in one forward: they see each other);
//   m (its Model: g.n_vocab, end_ids, image_pad), ctx, tmax, pos, seq, st, logits, drafts, logit_bias,
//   logits_held, held_logits, end_logits;
//   reset(), feed(), host_logits(), pick_next(), step(), state_bytes(), state_out(), state_in(), states_copy() (the
//   state's copy queued on the cards' streams, not waited for: the end of it), kv_bytes(), kv_range(), kv_pack().
#pragma once

#include "lamina/artifact/model_family.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/layer_split.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/state_copy.hpp"
#include "lamina/core/warm_up.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/serve_protocol.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lamina::program {

// ------------------------------------------------------------------------------------------------ the command line
/// A layer split's flags: the context, the GPUs (CUDA ordinals, the model's first: the family switch's --gpu cards;
/// none: the current one), the layers each takes (none: the fewest that hold the model, each its share), the VRAM each
/// leaves free (the first's --vram-reserve-mib, else its --stage-reserve-mib, else its default), the clocks each is
/// locked at while a request runs (--stage-clocks: its card's clocks=, none by default) and how long after it, and
/// the warm-up after a pause (--warm-ms)
struct SplitArgs {
    /// a lock's seconds past a request: a follow-up finds the cards' clocks up
    static constexpr double kClocksHold = 1.0;
    int64_t max_ctx = 0;   // (0: what the free VRAM holds, up to the trained context)
    std::optional<uint64_t> reserve;
    std::vector<int> stage_gpus, layer_split;
    std::vector<std::optional<uint64_t>> stage_reserve;
    std::vector<std::string> stage_clocks;   // ("": the driver's clocks)
    double clocks_hold = kClocksHold;
    int warm_ms = lamina::core::WarmUp::kDefaultMs;

    /// flag `a` read (its value by next()), or false for another
    template <class Next> bool parse(const std::string& a, Next next) {
        if (a == "--max-context") max_ctx = std::max<int64_t>(0, std::atoll(next()));
        else if (a == "--vram-reserve-mib") reserve = (uint64_t) std::max(0, std::atoi(next())) << 20;
        else if (a == "--stage-gpus") stage_gpus = number_list_flag(a, next());
        else if (a == "--layer-split") layer_split = number_list_flag(a, next());
        else if (a == "--stage-reserve-mib") stage_reserve = mib_list_flag(a, next());
        else if (a == "--stage-clocks") stage_clocks = clocks_list(next());
        else if (a == "--clocks-hold") clocks_hold = seconds_flag(a, next());
        else if (a == "--warm-ms") warm_ms = std::max(0, std::atoi(next()));
        else return false;
        return true;
    }
    /// The locks of the cards the plan took (`devs`, by stage) that --stage-clocks gives one, in `gc` (each tried
    /// once now: one the driver refuses leaves its card at the driver's clocks, said on the console).  A card that
    /// runs part of each token clocks down between its parts without one.
    void add_clocks(lamina::core::GpuClocks& gc, const std::vector<int>& devs) const {
        for (const int d : devs) {
            const auto at = std::find(stage_gpus.begin(), stage_gpus.end(), d);
            const size_t i = stage_gpus.empty() ? 0 : (size_t) (at - stage_gpus.begin());
            if (i >= stage_clocks.size() || stage_clocks[i].empty()) continue;
            std::string why;
            if (!gc.add(d, stage_clocks[i], why))
                std::fprintf(stderr, "lamina: --stage-clocks: %s: GPU %d keeps the driver's clocks\n", why.c_str(), d);
        }
    }
    /// The warm-up of the split's cards (`devs`) whose clocks `gc` leaves to the driver, in `w`: each card works a part
    /// of every token, too little to bring its clocks up after a pause (an RTX 3090 may stay at half its memory clock
    /// through a whole answer).  One card alone brings its own up by its work: none then.
    void add_warm_up(lamina::core::WarmUp& w, const std::vector<int>& devs, const lamina::core::GpuClocks& gc) const {
        if (devs.size() < 2) return;
        std::vector<int> free;
        for (const int d : devs)
            if (!gc.locks(d)) free.push_back(d);
        w.init(free, warm_ms);
    }
    /// where the layers go, the plan keeping room for prompt chunks of `chunk` rows
    lamina::core::Placement placement(int chunk) const {
        lamina::core::Placement where;
        where.devs = stage_gpus;
        if (where.devs.empty()) {
            int dev = 0;
            LAMINA_CK(cudaGetDevice(&dev));
            where.devs = {dev};
        }
        for (size_t i = 0; i < where.devs.size(); ++i) {
            const std::optional<uint64_t> r = i == 0 && reserve          ? reserve
                                              : i < stage_reserve.size() ? stage_reserve[i]
                                                                         : std::nullopt;
            where.reserve.push_back(r ? *r : lamina::core::gpu_default_reserve(where.devs[i]));
        }
        where.split = layer_split;
        where.ctx = max_ctx;
        where.chunk = chunk;
        return where;
    }
};

// ------------------------------------------------------------------------------------------------ an answer
struct Answered {
    long long windows = 0, offered = 0, kept = 0;
    bool nonfinite = false;
};
/// An answer's tokens from x, the token after the prompt (decided, not processed), up to max_new: each appended to
/// `hist` (the penalties' history, the drafts' tail) and passed to emit(t, row), its logits' row (false: the answer
/// ends after it).  With n_drafts > 0 (an engine that drafts) in drafted windows by the chain `sp`, else a forward a
/// token (forced[i] through the model in the i-th token's place where given), the next token pick(); a non-finite
/// pick ends it.
template <class E, class Emit, class Pick>
Answered answer(E& e, int32_t x, long long max_new, int n_drafts, const lamina::kernels::SamplerParams& sp,
                std::vector<int32_t>& hist, const std::vector<int32_t>& forced, Emit emit, Pick pick) {
    Answered a;
    long long emitted = 0;
    int row = 0;   // x's logits row
    for (;;) {
        if (x < 0) {
            a.nonfinite = true;
            return a;
        }
        hist.push_back(x);
        ++emitted;
        if (!emit(x, row)) return a;
        if constexpr (E::kDrafts) {
            if (n_drafts > 0) {
                const int n = (int) std::min<long long>(n_drafts, max_new - emitted);
                bool going = true;
                const auto w = e.drafted(x, n, sp, hist.data(), (int64_t) hist.size() - 1, [&](int32_t t, int k) {
                    hist.push_back(t);
                    ++emitted;
                    return going = emit(t, k);
                });
                ++a.windows;
                a.offered += (long long) w.drafts.size();
                a.kept += w.kept;
                if (!going) return a;
                x = w.next;
                row = w.kept;
                continue;
            }
        }
        const size_t i = (size_t) emitted - 1;
        e.step(i < forced.size() ? forced[i] : x);
        x = pick();
        row = 0;
    }
}

// ------------------------------------------------------------------------------------------------ serve
/// --serve's conversation cache (lamina/core/prompt_cache.hpp, the other paths' options): a request continues from the
/// longest start of its prompt the engine holds - the live conversation's end or up to E::kRewind cells before it, one
/// of its checkpoints (the state the cells do not hold), or a conversation another request replaced, parked in RAM or
/// on the disk tier with its cells.
template <class E> struct SplitCache final : lamina::core::SequenceCache {
    E& e;
    lamina::core::WarmUp* warm = nullptr;   // (null: none)
    SplitCache(E& engine, const lamina::core::CacheOptions& o) : SequenceCache(o, engine.state_bytes()), e(engine) {}

protected:
    void kv_settle() override {   // (the device's sync, the warm-up paused: it would wait for the warm-up's rest)
        const lamina::core::WarmUp::Pause wp(warm);
        SequenceCache::kv_settle();
    }
    bool state_save(int64_t, void* host, bool filled) override {
        return filled || e.state_out(static_cast<uint8_t*>(host));
    }
    bool state_load(int64_t pos, const void* host) override {
        if (!e.state_in(pos, static_cast<const uint8_t*>(host))) return false;
        e.seq.resize((size_t) pos);   // (the cache sets the tokens: begin() returns where the state continues)
        return true;
    }
    void state_zero() override { e.reset(); }
    bool state_rewind(int64_t pos) override {
        e.pos = pos;
        e.seq.resize((size_t) pos);
        return true;
    }
    uint64_t kv_bytes(int64_t cells) const override { return e.kv_bytes(cells); }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        return e.kv_range(0, cells, held, host, to_host);
    }
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        return e.kv_range(lo, hi, held, host, to_host);
    }
    uint64_t kv_range_bytes(int64_t lo, int64_t held) const override { return e.kv_bytes(held - lo); }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        e.kv_pack(lo, hi, copy, held, out);
    }
};

/// "" where each picture's rows fit a prompt chunk (they see each other in one forward), else why not
template <class E> std::string picture_fits(const E& e, const ImageCells& ir) {
    for (const auto& pc : ir.pictures)
        if (pc.n > e.tmax)
            return "a picture of " + std::to_string(pc.n) + " rows is more than a prompt chunk's " +
                   std::to_string(e.tmax) + ": --prefill " + std::to_string(pc.n) + " or more takes it";
    return {};
}

/// The pictures of `emb` (a file of the encoder's rows: serve_io.hpp's record) in the pad cells of `ids` into `ir`:
/// "" or why not (an engine of kWholePictures: a picture a prompt chunk does not hold)
template <class E>
std::string prompt_pictures(const E& e, const std::string& emb, std::vector<int32_t>& ids,
                            const std::vector<uint64_t>& keys, ImageCells& ir) {
    std::string bad = image_cells(emb, ids, {e.m->image_pad}, e.m->g.n_embd, keys, ir);
    if (bad.empty() && E::kWholePictures) bad = picture_fits(e, ir);
    return bad;
}

/// lamina's engine protocol, one request at a time: GEN <max_new> [key=value ...] <ids>, or with --vision GENI
/// <max_new> [keys] <file> <ids> -> RESUME (the tokens the state already held), PP lines while the prompt is read, a T
/// line a token, DONE; STOP ends a request at its next step, QUIT the loop.
template <class E> struct SplitServe {
    using Clock = std::chrono::steady_clock;
    E& e;
    ServeInput* in = nullptr;
    lamina::core::CacheOptions copt;
    std::unique_ptr<SplitCache<E>> cache;          // null: off
    lamina::core::GpuClocks* clocks = nullptr;     // the cards' locks, held while a request runs (null: none) ...
    double clocks_hold = SplitArgs::kClocksHold;   // ... and this long after
    lamina::core::WarmUp* warm = nullptr;          // the cards' warm-up after a pause (null: none)

    SplitServe(E& engine, const lamina::core::CacheOptions& co) : e(engine), copt(co) {
        if (copt.chain <= 0) {
            lamina::core::log_cache_off();
            return;
        }
        cache = std::make_unique<SplitCache<E>>(e, copt);
        cache->whole_prompt = true;   // (a prompt's end is a checkpoint with its logits)
        cache->free_rewind = E::kRewind;
        cache->open(copt, ", one at each " + std::to_string(copt.every) + " cells of a read",
                    lamina::core::kib_a_token((double) e.kv_bytes(1)));
    }
    void print_cache() {
        if (cache) serve_print("%s\n", cache->cache_line().c_str());
    }

    struct Request {
        bool geni = false;
        GenRequest rq;
        ImageCells ir;
        const float* bias = nullptr;
        size_t reuse = 0;
        std::vector<float> lg;
        int64_t fresh = 0, noted = 0;
        double prompt_ms = 0, decode_ms = 0;
        long long produced = 0, offered = 0, kept = 0;
        const char* finish = proto::kFinishLength;
    };

    void request(const std::string& line) {
        struct Held {   // the locks from the request's start to clocks_hold past its end; the next pause from its end
            lamina::core::GpuClocks* c;
            lamina::core::WarmUp* w;
            double after;
            ~Held() {
                if (c) c->release_after(after);
                if (w) w->end();
            }
        } held{clocks, warm, clocks_hold};
        if (clocks) clocks->hold();
        if (warm) warm->begin();   // a request after a pause: the cards brought up beside its first work
        Request r;
        if (!parse(line, r)) return;
        resume(r);
        if (!read(r)) return;
        decode(r);
        answer_done(r);
    }

    /// "" where the request's pictures go into the prompt, else why not
    std::string pictures(Request& r) {
        if constexpr (E::kPictures) {
            if (!e.vision) return "this engine was started without --vision";
            return prompt_pictures(e, r.rq.emb, r.rq.ids, r.rq.img_keys, r.ir);
        } else {
            return std::string(lamina::model_family_title(E::kFamily)) + "'s engine reads no pictures";
        }
    }

    bool parse(const std::string& line, Request& r) {
        const int64_t n_vocab = e.m->g.n_vocab;
        r.geni = proto::has_fields(line, proto::kGenI);
        std::string bad = parse_gen_line(line, r.geni, r.rq);
        if (bad.empty()) bad = gen_fits(r.rq, n_vocab, e.ctx - E::kWindow);
        if (bad.empty()) (void) e.logit_bias.set(r.rq.smp.bias, n_vocab, r.bias, bad);
        if (bad.empty() && r.geni) bad = pictures(r);
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        in->start_request();
        return true;
    }

    void resume(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        if (cache) {
            std::vector<lamina::core::ImgKey> keys;
            for (const auto& pc : r.ir.pictures) keys.push_back({pc.cell, lamina::core::picture_key(pc.key, pc.n)});
            const int64_t held = cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), keys);
            r.reuse = (size_t) std::max<int64_t>(0, held);
            if (r.reuse == ids.size() && !e.logits_held) {   // a whole prompt without its logits: read again
                cache->set(0, static_cast<const int32_t*>(nullptr), 0);
                e.reset();
                r.reuse = 0;
            }
        } else {
            r.reuse = held_extends(e.seq, ids);
            if (r.reuse == 0) e.reset();
        }
        e.pos = (int64_t) r.reuse;
        e.seq.assign(ids.begin(), ids.begin() + (ptrdiff_t) r.reuse);
        if (r.reuse == ids.size()) r.lg = e.held_logits;
        e.logits_held = false;
        if (r.reuse > 0) serve_print("RESUME %zu\n", r.reuse);
    }

    bool read(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        const auto t0 = Clock::now();
        r.fresh = (int64_t) (ids.size() - r.reuse);
        r.noted = (int64_t) r.reuse;
        auto note = [&](int64_t upto) {
            if (!cache || upto <= r.noted) return;
            cache->set(r.noted, ids.data() + r.noted, upto - r.noted);
            r.noted = upto;
        };
        ProgressLines pp(r.fresh, t0);
        if constexpr (E::kPictures) e.img = r.geni ? &r.ir : nullptr;
        const int64_t done = e.feed(ids.data() + r.reuse, r.fresh, [&](int64_t d) {
            pp.at(d);
            const int64_t at = (int64_t) r.reuse + d;
            if (cache && d < r.fresh && at % copt.every < e.tmax) {   // a checkpoint at each `every` cells of a read
                note(at);
                // its copies queued behind the chunk into a pinned buffer, which the read's end waits for: the cards
                // go on with the next chunks (none to give: copied now, every card's work done first)
                auto* buf = static_cast<uint8_t*>(cache->prepare());
                if (buf != nullptr) lamina::core::end_logits_out(e.states_copy(buf, true), nullptr, e.m->g.n_vocab);
                cache->checkpoint(at, buf);
            }
            return !in->stop.load();
        });
        if constexpr (E::kPictures) e.img = nullptr;
        note((int64_t) r.reuse + done);
        r.prompt_ms = lamina::core::ms_since(t0);
        if (done < r.fresh) {
            if (cache) cache->shed();
            print_cache();
            print_read_ended(ids.size(), r.reuse, r.prompt_ms, (long long) done);
            if (cache) cache->spare();
            return false;
        }
        if (r.fresh > 0) {
            e.host_logits(0, r.lg);
            if (cache && r.fresh > 1) {   // the prompt's end with its logits
                e.end_logits = &r.lg;
                cache->checkpoint((int64_t) ids.size(), nullptr, true);
                e.end_logits = nullptr;
            }
        } else {
            LAMINA_CK(
                cudaMemcpyAsync(e.logits, r.lg.data(), r.lg.size() * sizeof(float), cudaMemcpyHostToDevice, e.st));
        }
        return true;
    }

    void decode(Request& r) {
        const long long max_new = r.rq.max_new;
        std::vector<int32_t>& ids = r.rq.ids;
        lamina::kernels::SamplerParams sp = sampler_params(r.rq.smp);
        sp.logit_bias = r.bias;
        std::vector<int32_t> hist = penalty_history(ids);
        const auto d0 = Clock::now();
        if (!r.rq.score.empty())
            print_logprobs(r.rq.score, r.lg.empty() ? nullptr : r.lg.data(), (int64_t) r.lg.size());
        const std::vector<int32_t>& ends = e.m->end_ids;
        auto emit = [&](int32_t t, int) {
            serve_print("T %d\n", t);
            ++r.produced;
            const bool eos = std::find(ends.begin(), ends.end(), t) != ends.end();
            if (const char* f =
                    finish_of(eos, in->stop.load(), r.produced >= max_new || e.pos + 2 * E::kWindow >= e.ctx)) {
                r.finish = f;
                return false;
            }
            return true;
        };
        const Answered a = answer(e, e.pick_next(sp, 0, hist), max_new, e.drafts, sp, hist, {}, emit,
                                  [&] { return e.pick_next(sp, 0, hist); });
        r.offered = a.offered;
        r.kept = a.kept;
        if (a.nonfinite) {
            r.finish = proto::kFinishNonfinite;
            e.reset();
            if (cache) cache->poison(0);
            log_nonfinite();
        } else if (cache && e.pos > r.noted) {
            cache->set(r.noted, e.seq.data() + r.noted, e.pos - r.noted);   // the answer's
        }
        r.decode_ms = lamina::core::ms_since(d0);
    }

    void answer_done(Request& r) {
        if (cache) {
            cache->touch(0);
            cache->shed();
        }
        print_cache();
        print_done({r.produced, r.rq.ids.size(), r.prompt_ms, r.decode_ms, r.finish, r.kept, r.offered, r.reuse, 0, 0,
                    (long long) r.fresh, 0});
        print_request_line(r.rq.ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
                           drafts_tail(r.kept, r.offered));
        if constexpr (requires { e.answered(); }) e.answered();   // (the engine's own work between requests)
        if (cache) {
            cache->log_summary();
            cache->spare();
        }
    }

    int run() {
        if (cache) cache->warm = warm;
        serve_print("READY %lld stop\n", (long long) (e.ctx - E::kWindow));
        print_cache();
        ServeInput input(true);
        in = &input;
        const std::string no_loan = std::string(lamina::model_family_title(E::kFamily)) + "'s engine lends no VRAM";
        return serve_lines(input, {[this](const std::string& line, bool) { request(line); },
                                   [no_loan](const std::string&) { print_no_loan(no_loan); }, nullptr,
                                   [this] { return cache && cache->write_ahead(); }});
    }
};

}   // namespace lamina::program
