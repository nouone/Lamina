// src/inkling2/inkling2_lots.cpp - the Inkling 2 engine's parked conversations (inkling2_engine.hpp): the lots of the
// cells' addresses left on the cards, their windows and units, the copies between the cards and host buffers in
// RAM, each card's on a thread of its own.
#include "inkling2_engine.hpp"
#include "lamina/core/device_memory.hpp"

namespace lamina::inkling2 {

size_t Engine::img_there_bytes() const {
    if (!sat) return 0;
    const auto [r0, r1, c0, c1] = sat_span();
    return (r1 - r0) + (c1 - c0);
}

void Engine::image_keep(int l, const uint8_t* host) {
    LotImage& im = lot_img[l];
    im.pos = -1;
    if (!img_on || snap == nullptr || snap_dst == nullptr || snap_pos < 0) return;
    auto room = [&](int dev, size_t bytes) {   // (what is free past the card's reserve)
        const OnDevice dv(dev);
        size_t fr = 0, tot = 0;
        if (lamina::core::device_mem_info(&fr, &tot) != cudaSuccess) return false;
        return fr > bytes + (dev == main_dev || dev < 0 ? reserve : sat_keep) + (256ull << 20);
    };
    auto none = [&](const char* why) {
        if (stage_log) std::fprintf(stderr, "lamina: parked: no state image for lot %d (%s)\n", l, why);
    };
    if (im.here == nullptr) {
        if (!room(-1, img_here_bytes()) || cudaMalloc(&im.here, img_here_bytes()) != cudaSuccess) {
            (void) cudaGetLastError();
            im.here = nullptr;
            return none("this card's VRAM");
        }
    }
    if (sat && im.there == nullptr) {
        const OnDevice dv(sat->dev);
        if (!room(sat->dev, img_there_bytes()) || cudaMalloc(&im.there, img_there_bytes()) != cudaSuccess) {
            (void) cudaGetLastError();
            im.there = nullptr;
            return none("the split's card's VRAM");
        }
    }
    // (`snap`: this card's visits' rings and states, and in a split the other card's part in its own image)
    bool ok = soft(cudaMemcpyAsync(im.here, snap, img_here_bytes(), cudaMemcpyDeviceToDevice, st));
    if (sat) {
        const OnDevice dv(sat->dev);
        ok = ok && soft(cudaMemcpyAsync(im.there, sat->snap, img_there_bytes(), cudaMemcpyDeviceToDevice, sat->st)) &&
             soft(cudaStreamSynchronize(sat->st));
    }
    ok = soft(cudaStreamSynchronize(st)) && ok;
    if (!ok) return none("a copy");
    im.pos = snap_pos;
    im.ck = snap_dst;
    im.host = host;
    if (stage_log) std::fprintf(stderr, "lamina: parked: lot %d's state image at %lld\n", l, (long long) snap_pos);
}

bool Engine::image_load(int64_t pos, const uint8_t* host) {
    const int l = img_take;
    img_take = -1;
    if (l < 0) return false;
    LotImage& im = lot_img[l];
    const bool mine = im.pos == pos && im.ck == host && im.here != nullptr && (!sat || im.there != nullptr);
    im.pos = -1;
    if (!mine) return false;
    // (this card's: its visits' rings and states, where `snap`
    // had them - a split's other part in there stale, unread)
    bool ok = soft(cudaMemcpyAsync(rings, im.here, ring_bytes, cudaMemcpyDeviceToDevice, st)) &&
              soft(cudaMemcpyAsync(conv_all, im.here + ring_bytes, conv_bytes(), cudaMemcpyDeviceToDevice, st));
    if (sat) {
        const OnDevice dv(sat->dev);
        const auto [r0, r1, c0, c1] = sat_span();
        ok = ok && soft(cudaMemcpyAsync(sat->rings + r0, im.there, r1 - r0, cudaMemcpyDeviceToDevice, sat->st)) &&
             soft(cudaMemcpyAsync((uint8_t*) sat->conv_all + c0, im.there + (r1 - r0), c1 - c0,
                                  cudaMemcpyDeviceToDevice, sat->st)) &&
             soft(cudaStreamSynchronize(sat->st));
    }
    return logits_back(host, ok);
}

bool Engine::logits_back(const uint8_t* host, bool ok) {
    const size_t V4 = (size_t) m->g.n_vocab * 4, body = ring_bytes + conv_bytes();
    int32_t held = 0;
    std::memcpy(&held, host + body + V4, 4);
    if (held == 1)
        ok = ok && soft(cudaMemcpyAsync(D.logits, host + body, V4, cudaMemcpyHostToDevice, st)) &&
             soft(cudaMemsetAsync(D.bad, 0, 4, st));
    ok = soft(cudaStreamSynchronize(st)) && ok;
    logits_held = ok && held == 1;
    if (logits_held) lg_rows = &D;
    return ok;
}

bool Engine::image_give() {
    const lamina::core::WarmUp::Pause wp(warm);   // (cudaFree)
    bool any = false;
    for (LotImage& im : lot_img) {
        if (im.here != nullptr) {
            (void) cudaFree(im.here);
            im.here = nullptr;
            any = true;
        }
        if (im.there != nullptr) {
            const OnDevice dv(sat->dev);
            (void) cudaFree(im.there);
            im.there = nullptr;
            any = true;
        }
        im.pos = -1;
    }
    return any;
}

Engine::Parked* Engine::parked_of(const uint8_t* host) {
    for (Parked& r : parked)
        if (r.host == host) return &r;
    return nullptr;
}

uint64_t Engine::array_bytes(int64_t n, bool there) const {
    uint64_t arrays = 0;
    for (size_t vi = 0; vi < visits.size(); ++vi) arrays += !visits[vi].cells.ring && on_sat((int) vi) == there ? 2 : 0;
    return arrays * (uint64_t) n * (uint64_t) cell_bytes;
}

bool Engine::lot_idle(int l) const {
    if (l == lot) return false;
    for (const Parked& r : parked)
        if (r.lot == l) return false;
    return true;
}

int Engine::lot_free() const {
    for (int l = 0; l < lots; ++l)
        if (lot_idle(l)) return l;
    return -1;
}

int64_t Engine::card_held(const Card& c) const {
    int64_t n = c.cells;
    for (const Card::Park& q : c.park) n += q.cells;
    return n;
}

bool Engine::card_slots(Card& c, int64_t slots) {
    if (slots <= c.slots) return true;
    int64_t want = std::max<int64_t>(c.slots, kCardSlots);
    while (want < slots) want *= 2;
    want = std::max(slots, std::min(want, c.cap));
    const OnDevice dv(c.dev);
    const size_t nf = (size_t) m->g.n_full_visits();
    std::vector<std::unique_ptr<lamina::core::VmmRange>> nk, nv;
    for (size_t i = 0; i < 2 * nf; ++i) {
        auto r = std::make_unique<lamina::core::VmmRange>();
        if (!r->reserve((uint64_t) want * cell_bytes)) return false;
        (i < nf ? nk : nv).push_back(std::move(r));
    }
    CK(cudaStreamSynchronize(c.st));
    for (size_t i = 0; i < c.k_vm.size(); ++i)
        for (int side = 0; side < 2; ++side) {
            lamina::core::VmmRange &was = side ? *c.v_vm[i] : *c.k_vm[i], &now = side ? *nv[i] : *nk[i];
            for (int64_t j = 0; j < was.chunks(); ++j) {
                if (!was.mapped(j)) continue;
                const lamina::core::VmmChunk h = was.unmap(j);
                if (!now.map_range(j, j + 1, [&] { return h; })) {
                    std::fprintf(stderr, "lamina: a cell card's cells did not move to their larger range\n");
                    throw Fatal{1};
                }
            }
        }
    c.k_vm = std::move(nk);
    c.v_vm = std::move(nv);
    c.slots = want;
    return true;
}

void Engine::card_free(Card& c, std::vector<std::unique_ptr<lamina::core::VmmRange>>& k,
                       std::vector<std::unique_ptr<lamina::core::VmmRange>>& v, int64_t keep) {
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c0 = (int64_t) (((uint64_t) keep * cell_bytes + G - 1) / G);
    const OnDevice dv(c.dev);
    CK(cudaStreamSynchronize(c.st));
    for (size_t i = 0; i < k.size(); ++i)
        for (int64_t j = c0; j < k[i]->chunks(); ++j) {
            if (!k[i]->mapped(j)) continue;
            lamina::core::vmm_chunk_free(k[i]->unmap(j));
            lamina::core::vmm_chunk_free(v[i]->unmap(j));
        }
}

void Engine::lot_use(int l) {
    for (Card& c : cards) {
        if (l == lot) break;
        Card::Park& out = c.park[lot];
        Card::Park& in = c.park[l];
        out.k_vm = std::move(c.k_vm);
        out.v_vm = std::move(c.v_vm);
        out.slots = c.slots;
        out.cells = c.cells;
        c.k_vm = std::move(in.k_vm);
        c.v_vm = std::move(in.v_vm);
        c.slots = in.slots;
        c.cells = in.cells;
        in.k_vm.clear();
        in.v_vm.clear();
        in.slots = in.cells = 0;
        if (c.cells == 0) card_empty(c);
        card_lock(c);
    }
    lot = l;
    for (Visit& V : visits) {
        if (!V.k_lot[0]) continue;
        V.k_vm = V.k_lot[l].get();
        V.v_vm = V.v_lot[l].get();
        V.cells.k = V.k_vm->ptr();
        V.cells.v = V.v_vm->ptr();
    }
}

void Engine::drop_lot(int l) {
    for (auto it = graphs.begin(); it != graphs.end();) {
        if (it->first.lot != l) {
            ++it;
            continue;
        }
        graph_drop(it->second);
        it = graphs.erase(it);
    }
    for (auto it = seg_graphs.begin(); it != seg_graphs.end();) {
        if (it->first.lot != l) {
            ++it;
            continue;
        }
        for (const Seg& sg : it->second) graph_drop(sg.exec);
        it = seg_graphs.erase(it);
    }
}

void Engine::window_to(int64_t b) {
    homes_sync();
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        Visit& V = visits[vi];
        if (!V.k_vm) continue;
        const OnDevice dv(home_dev(vi));
        for (CellRange* r : {V.k_vm, V.v_vm}) {
            std::vector<std::pair<int64_t, lamina::core::VmmChunk>> held;   // (its place, its memory)
            for (int64_t i = r->base; i < r->chunks(); ++i)
                if (r->mapped(i)) held.push_back({i, r->unmap(i)});
            r->base = b;
            for (size_t j = 0; j < held.size();) {                         // (a run of neighbours a call:
                                                                           // its access is set once)
                if (held[j].first < b || held[j].first >= r->chunks()) {   // (no cell of the window's: no one's)
                    lamina::core::vmm_chunk_free(held[j++].second);
                    continue;
                }
                size_t e = j + 1;
                while (e < held.size() && held[e].first == held[e - 1].first + 1 && held[e].first < r->chunks()) ++e;
                size_t at = j;
                if (!r->map_range(held[j].first, held[e - 1].first + 1, [&] { return held[at++].second; })) {
                    std::fprintf(stderr, "lamina: the cells' memory did not move with their window\n");
                    throw Fatal{1};
                }
                j = e;
            }
        }
        V.cells.k = V.k_vm->ptr();
        V.cells.v = V.v_vm->ptr();
    }
    drop_lot(lot);
    if (stage_log)
        std::fprintf(stderr, "lamina: parked: lot %d's window from cell %lld\n", lot,
                     (long long) ((uint64_t) b * lamina::core::vmm_granularity() / cell_bytes));
}

bool Engine::window_for(int64_t a, int64_t b) {
    const CellRange* r = nullptr;
    for (const Visit& V : visits)
        if (V.k_vm) r = V.k_vm;
    if (r == nullptr || a >= b) return true;
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t ca = (int64_t) ((uint64_t) a * cell_bytes / G),
                  cb = (int64_t) (((uint64_t) b * cell_bytes + G - 1) / G);
    if (ca >= r->base && cb <= r->chunks()) return true;
    if (cb - ca > r->span()) return false;
    const int64_t first = std::max<int64_t>(0, a - lot_span / 4) / unit * unit;
    int64_t to = std::min((int64_t) ((uint64_t) first * cell_bytes / G), ca);
    if (cb > to + r->span()) to = cb - r->span();
    window_to(to);
    return true;
}

uint64_t Engine::lot_mapped(int l, bool there) const {
    uint64_t n = 0;
    for (size_t vi = 0; vi < visits.size(); ++vi)
        if (visits[vi].k_lot[0] && on_sat((int) vi) == there) n += 2 * (uint64_t) visits[vi].k_lot[l]->mapped_count();
    return n * lamina::core::vmm_granularity();
}

void Engine::lot_release(int l, int64_t a) {
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c0 = (int64_t) (((uint64_t) a * cell_bytes + G - 1) / G);
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        Visit& V = visits[vi];
        if (!V.k_lot[0]) continue;
        const OnDevice dv(home_dev(vi));
        CellRange &k = *V.k_lot[l], &v = *V.v_lot[l];
        for (int64_t i = std::max(c0, k.base); i < k.chunks(); ++i) {
            if (!k.mapped(i)) continue;
            lamina::core::vmm_chunk_free(k.unmap(i));
            lamina::core::vmm_chunk_free(v.unmap(i));
        }
    }
}

uint64_t Engine::room_bytes(bool there) const {
    uint64_t n = 0;
    for (int l = 0; l < lots; ++l)
        if (lot_idle(l)) n += lot_mapped(l, there);
    int64_t cells = 0;
    for (const Parked& r : parked)
        if (stale(r) || cards.empty())
            cells += std::max<int64_t>(0, r.upto - r.from);   // (the others: the cell cards first)
    return n + array_bytes(cells, there);
}

int64_t Engine::holes(int64_t c0, int64_t c1, bool there) const {
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        if (!visits[vi].k_vm || on_sat((int) vi) != there) continue;
        int64_t n = 0;
        for (int64_t i = c0; i < c1; ++i) n += !visits[vi].k_vm->mapped(i);   // (past the window: none either)
        return n;
    }
    return 0;
}

bool Engine::lot_copy(int l, int64_t at, int64_t n, uint8_t* host, int64_t held, bool in, int to) {
    if (n <= 0) return true;
    const size_t w = (size_t) n * cell_bytes, mine = (size_t) held * cell_bytes;
    bool ok = true;
    std::vector<Xfer> xfers;
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        const Visit& V = visits[vi];
        if (!V.k_lot[0]) continue;
        const OnDevice dv(home_dev(vi));
        for (int side = 0; side < 2; ++side) {
            uint8_t* const d = (side ? V.v_lot[l] : V.k_lot[l])->ptr() + (size_t) at * cell_bytes;
            if (to >= 0) {
                ok = ok && soft(cudaMemcpyAsync((side ? V.v_lot[to] : V.k_lot[to])->ptr() + (size_t) at * cell_bytes, d,
                                                w, cudaMemcpyDeviceToDevice, home_st(vi)));
            } else {   // (the copies to and from the buffer: every card's at once, below)
                xfers.push_back({home_dev(vi), home_st(vi), d,
                                 host + ((size_t) full_of[vi] * 2 + (size_t) side) * mine + (size_t) at * cell_bytes, w,
                                 !in});
            }
        }
        if (to >= 0) ok = soft(cudaStreamSynchronize(home_st(vi))) && ok;
    }
    return host_xfer(xfers) && ok;
}

bool Engine::host_xfer(const std::vector<Xfer>& xfers) {
    if (xfers.empty()) return true;
    if (xfer_mode == 0) {
        bool ok = true;
        for (const Xfer& j : xfers) {
            const OnDevice dv(j.dev);
            ok = ok &&
                 soft(j.to_host ? cudaMemcpyAsync(j.h, j.d, j.n, cudaMemcpyDeviceToHost, j.s)
                                : cudaMemcpyAsync(j.d, j.h, j.n, cudaMemcpyHostToDevice, j.s)) &&
                 soft(cudaStreamSynchronize(j.s));
        }
        return ok;
    }
    std::map<int, std::vector<const Xfer*>> by;
    for (const Xfer& j : xfers) by[j.dev].push_back(&j);
    if (xfer_mode == 2)
        for (const auto& [dev, list] : by)
            if (xfer_pin.count(dev) == 0) {
                void* p = nullptr;
                if (!soft(hmalloc(&p, 2 * kXferHalf, cudaHostAllocPortable))) p = nullptr;
                xfer_pin[dev] = static_cast<uint8_t*>(p);
            }
    std::atomic<bool> ok{true};
    auto work = [&](int dev, const std::vector<const Xfer*>& list, uint8_t* pin) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            ok = false;
            return;
        }
        cudaEvent_t ev[2] = {nullptr, nullptr};   // (a half's copy to the card: through
                                                  // before the host fills it again)
        if (pin != nullptr)
            for (cudaEvent_t& e : ev)
                if (!soft(cudaEventCreateWithFlags(&e, cudaEventDisableTiming))) pin = nullptr;
        for (const Xfer* j : list) {
            if (pin == nullptr) {   // (pageable: the copy holds this thread)
                if (!soft(j->to_host ? cudaMemcpyAsync(j->h, j->d, j->n, cudaMemcpyDeviceToHost, j->s)
                                     : cudaMemcpyAsync(j->d, j->h, j->n, cudaMemcpyHostToDevice, j->s)) ||
                    !soft(cudaStreamSynchronize(j->s)))
                    ok = false;
                continue;
            }
            // halves in turn: out, the card fills one while the host empties the other; in, the host fills one
            // while the card takes the other
            const size_t parts = (j->n + kXferHalf - 1) / kXferHalf;
            if (j->to_host) {
                auto dma = [&](size_t k) {
                    const size_t at = k * kXferHalf, n = std::min(kXferHalf, j->n - at);
                    return soft(cudaMemcpyAsync(pin + (k & 1) * kXferHalf, j->d + at, n, cudaMemcpyDeviceToHost, j->s));
                };
                bool good = dma(0);
                for (size_t k = 0; k < parts && good; ++k) {
                    good = soft(cudaStreamSynchronize(j->s));
                    if (good && k + 1 < parts) good = dma(k + 1);
                    const size_t at = k * kXferHalf, n = std::min(kXferHalf, j->n - at);
                    if (good) std::memcpy(j->h + at, pin + (k & 1) * kXferHalf, n);
                }
                if (!good || !soft(cudaStreamSynchronize(j->s))) ok = false;
            } else {
                bool good = true;
                for (size_t k = 0; k < parts && good; ++k) {
                    const size_t at = k * kXferHalf, n = std::min(kXferHalf, j->n - at);
                    if (k >= 2) good = soft(cudaEventSynchronize(ev[k & 1]));   // (the half's copy before is through)
                    if (!good) break;
                    std::memcpy(pin + (k & 1) * kXferHalf, j->h + at, n);
                    good =
                        soft(cudaMemcpyAsync(j->d + at, pin + (k & 1) * kXferHalf, n, cudaMemcpyHostToDevice, j->s)) &&
                        soft(cudaEventRecord(ev[k & 1], j->s));
                }
                if (!good || !soft(cudaStreamSynchronize(j->s))) ok = false;
            }
        }
        for (cudaEvent_t e : ev)
            if (e != nullptr) (void) cudaEventDestroy(e);
    };
    std::vector<std::thread> th;
    for (const auto& [dev, list] : by)
        th.emplace_back(work, dev, std::cref(list), xfer_mode == 2 ? xfer_pin[dev] : nullptr);
    for (std::thread& t : th) t.join();
    return ok.load();
}

[[noreturn]] void Engine::parked_lost() {
    std::fprintf(stderr, "lamina: a parked conversation's cells did not reach its buffer\n");
    throw Fatal{1};
}

void Engine::parked_top(Parked& r, int64_t a) {
    if (!lot_copy(r.lot, a, r.upto - a, const_cast<uint8_t*>(r.host), r.held, false)) parked_lost();
    if (stage_log)
        std::fprintf(stderr, "lamina: parked: %lld cells from a conversation's end to their buffer\n",
                     (long long) (r.upto - a));
    r.upto = a;
    lot_release(r.lot, a);
    r.top = std::min(r.top, a);
}

void Engine::units_out(Parked& r) {
    units_copy(r);
    if (stage_log && !r.units.empty())
        std::fprintf(stderr, "lamina: parked: %zu units of the cell cards to their buffer\n", r.units.size());
    for (Card& c : cards) {
        Card::Park& q = c.park[r.lot];
        card_free(c, q.k_vm, q.v_vm, 0);
        q.cells = 0;
    }
    r.units.clear();
    r.ncard = 0;
}

void Engine::units_copy(const Parked& r) {
    const size_t mine = (size_t) r.held * cell_bytes, bytes = (size_t) unit * cell_bytes;
    for (size_t u = 0; u < r.units.size(); ++u) {
        Card& c = cards[(size_t) r.units[u]];
        Card::Park& q = c.park[r.lot];
        int64_t slot = 0;
        for (size_t i = 0; i < u; ++i) slot += r.units[i] == r.units[u];
        for (size_t vi = 0; vi < visits.size(); ++vi)
            if (!visits[vi].cells.ring)
                for (int side = 0; side < 2; ++side)
                    card_copy(c, *(side ? q.v_vm : q.k_vm)[(size_t) full_of[vi]], slot * unit,
                              const_cast<uint8_t*>(r.host) + ((size_t) full_of[vi] * 2 + (size_t) side) * mine +
                                  u * bytes,
                              bytes, true);
    }
}

bool Engine::units_home(int64_t cells) {
    const int64_t lo_was = lo, back = std::min(cells, lo_was);
    if (!window_for(0, cells)) return false;
    lo = 0;
    if (!cells_map(0, back)) {
        lo = lo_was;
        return false;
    }
    // (an array's unit at a time through the two pinned halves: the cell card's copy into one beside the home
    // card's copy out of the other, each half's copy home through before the card fills it again)
    bool ok = true;
    int n = 0;
    cudaStream_t last[2] = {nullptr, nullptr};   // the stream each half's copy home is on
    int last_dev[2] = {-1, -1};
    auto half_free = [&](int h) {
        if (last[h] == nullptr) return true;
        const OnDevice dv(last_dev[h]);
        const bool good = soft(cudaStreamSynchronize(last[h]));
        last[h] = nullptr;
        return good;
    };
    for (size_t u = 0; ok && (int64_t) u * unit < back; ++u) {
        Card& c = cards[(size_t) unit_card[u]];
        const int64_t slot = unit_slot(u);
        const size_t bytes = (size_t) std::min<int64_t>(unit, back - (int64_t) u * unit) * cell_bytes;
        for (size_t vi = 0; vi < visits.size() && ok; ++vi) {
            const Visit& V = visits[vi];
            if (V.cells.ring) continue;
            for (int side = 0; side < 2 && ok; ++side, ++n) {
                const int h = n & 1;
                ok = half_free(h);
                if (!ok) break;
                card_copy(c, (size_t) full_of[vi], side, slot, stage_h[h], bytes, true);
                const OnDevice dv(home_dev(vi));
                ok = soft(cudaMemcpyAsync((side ? V.cells.v : V.cells.k) + u * (size_t) unit * cell_bytes, stage_h[h],
                                          bytes, cudaMemcpyHostToDevice, home_st(vi)));
                last[h] = home_st(vi);
                last_dev[h] = home_dev(vi);
            }
        }
    }
    ok = half_free(0) && half_free(1) && ok;
    if (!ok) {
        lo = lo_was;
        return false;
    }
    for (Card& c : cards) {
        c.cells = 0;
        card_free(c, c.k_vm, c.v_vm, 0);
        card_empty(c);
        card_lock(c);
    }
    unit_card.clear();
    if (cells <= lo_was) {   // (what the lot has past the cut is no sequence's)
        const uint64_t G = lamina::core::vmm_granularity();
        mapped = (int64_t) ((((uint64_t) back * cell_bytes + G - 1) / G) * G / cell_bytes);
        lot_release(lot, mapped);
    }
    if (stage_log)
        std::fprintf(stderr, "lamina: parked: %lld cells back from the cell cards' units%s\n", (long long) back,
                     cells < lo_was ? " (a cut before their end)" : "");
    return true;
}

bool Engine::units_give() {
    Parked* old = nullptr;
    for (Parked& r : parked)
        if (r.ncard > 0 && (old == nullptr || r.stamp < old->stamp)) old = &r;
    if (old == nullptr) return false;
    homes_sync();
    units_out(*old);
    parked_trim();
    return true;
}

void Engine::parked_all(Parked& r) {
    units_out(r);
    if (r.from < r.upto) parked_top(r, r.from);
    r.from = r.upto = r.held;
}

void Engine::parked_trim() {
    for (size_t i = 0; i < parked.size();)
        if (parked[i].ncard == 0 && parked[i].from >= parked[i].upto) {
            lot_release(parked[i].lot, 0);
            parked.erase(parked.begin() + (std::ptrdiff_t) i);
        } else {
            ++i;
        }
}

bool Engine::parked_room(bool fresh) {
    Parked* old = nullptr;
    for (Parked& r : parked)
        if (r.from < r.upto && (fresh || stale(r)) && (old == nullptr || r.stamp < old->stamp)) old = &r;
    if (old == nullptr) return false;
    homes_sync();
    parked_top(*old, std::max(old->from, (old->upto - 1) / unit * unit));
    parked_trim();
    return true;
}

void Engine::lots_say(const char* what, int64_t cells) {
    if (!stage_log) return;
    std::string t;
    for (int l = 0; l < lots; ++l) t += (l ? " " : "") + std::to_string(lot_mapped(l) >> 20) + (l == lot ? "*" : "");
    std::fprintf(stderr, "lamina: parked: %s, %lld cells; the lots' MiB: %s\n", what, (long long) cells, t.c_str());
}

bool Engine::lot_give() {
    for (int l = 0; l < lots; ++l)
        if (lot_idle(l) && lot_mapped(l) > 0) {
            homes_sync();
            lot_release(l, 0);
            return true;
        }
    return false;
}

void Engine::parked_drop(const uint8_t* host) {
    if (taking == host) taking = nullptr;   // (a conversation whose return did not come to its cells)
    for (LotImage& im : lot_img)
        if (im.host == host) im.pos = -1;   // (its image too: the buffer may be another's next)
    for (size_t i = 0; i < parked.size(); ++i)
        if (parked[i].host == host) {
            homes_sync();
            lot_release(parked[i].lot, 0);
            for (Card& c : cards) {
                Card::Park& q = c.park[parked[i].lot];
                card_free(c, q.k_vm, q.v_vm, 0);
                q.cells = 0;
            }
            parked.erase(parked.begin() + (std::ptrdiff_t) i);
            break;
        }
}

bool Engine::cells_map(int64_t a, int64_t b) {
    if (a >= b) return true;
    if (!window_for(std::min(a, lo), b)) return false;
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c0 = (int64_t) ((uint64_t) a * cell_bytes / G),
                  c1 = (int64_t) (((uint64_t) b * cell_bytes + G - 1) / G);
    int64_t ranges = 0, ranges_sat = 0;
    for (size_t v = 0; v < visits.size(); ++v)
        if (visits[v].k_vm) (on_sat((int) v) ? ranges_sat : ranges) += 2;
    for (;;) {
        const int64_t h = holes(c0, c1, false), hs = ranges_sat > 0 ? holes(c0, c1, true) : 0;
        if (h == 0 && hs == 0) return true;
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        const int64_t have = spare.room(fr, reserve);
        bool room = h * ranges <= have;
        if (room && hs > 0) {
            const OnDevice dv(sat->dev);
            size_t fs = 0, ts = 0;
            CK(lamina::core::device_mem_info(&fs, &ts));
            room = (uint64_t) (hs * ranges_sat) * G + sat_keep <= fs;
        }
        if (room) break;
        // (as ensure's: the lots' images, a grown chunk's buffers, an idle lot, the parked conversations' cells;
        // with experts in RAM, then the experts the ranking puts last)
        if (!(image_give() || chunk_give() || lot_give() || parked_room() || parked_room(true) ||
              (m->in_ram && h * ranges > have && give_way(h * ranges - have))))
            return false;
    }
    homes_sync();
    for (Visit& V : visits) {
        if (!V.k_vm) continue;
        const bool there = on_sat((int) (&V - visits.data()));
        const OnDevice dv(there ? sat->dev : -1);
        auto take = [&] { return there ? (lamina::core::VmmChunk) 0 : spare.take(); };   // (the spare chunks
                                                                                         // are this card's)
        if (!V.k_vm->map_range(c0, c1, take) || !V.v_vm->map_range(c0, c1, take)) return false;
    }
    return true;
}

}   // namespace lamina::inkling2
