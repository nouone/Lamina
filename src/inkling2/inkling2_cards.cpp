// src/inkling2/inkling2_cards.cpp - the Inkling 2 engine's cell cards (--cell-gpus; inkling2_engine.hpp): their room,
// the cells' copies to them and back, their scans, a forward's segments around them.
#include "inkling2_engine.hpp"
#include "lamina/core/device_memory.hpp"

namespace lamina::inkling2 {

void Engine::cards_add(int dev, size_t at, uint64_t per_pos, int64_t& on_cards, uint64_t budget) {
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "lamina: --cell-gpus: GPU %d cannot be used: left out\n", dev);
        return;
    }
    Card c;
    c.dev = dev;
    try {
        if (!card_make(c, at, per_pos, budget)) return;
    } catch (...) {   // (a CUDA call's Fatal part-way: what the card holds so far, freed)
        card_free(c);
        throw;
    }
    on_cards += c.cap;
    cards.push_back(std::move(c));
}

bool Engine::card_make(Card& c, size_t at, uint64_t per_pos, uint64_t budget) {
    const Geometry& g = m->g;
    const size_t D_ = (size_t) g.head_dim, rows = (size_t) kMaxT * (size_t) g.n_head;
    const int dev = c.dev;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) c.name = prop.name;
    const bool own = budget > 0;
    const uint64_t keep = own                                           ? 0
                          : at < cell_keep.size() && cell_keep[at] >= 0 ? (uint64_t) cell_keep[at] << 20
                                                                        : lamina::core::gpu_default_reserve(dev);
    CK(cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&c.arch, cudaDevAttrComputeCapabilityMajor, dev));
    c.seg_rows = seg_rows_of(c.sms, (int) g.n_head);   // (the segments a chunk of few rows scores its cells in)
    // (its own buffers: a decode forward's rows and stretches, a chunk's rows, their segments' sums and positions
    // - a staged run's driver a set of its own - and room to spare)
    uint64_t own_bytes = rows * (D_ + 1 + (size_t) stretches(1 << 20) * (D_ + 2) + (D_ + 2)) * 4 + (64ull << 20);
    if (prefill > 0) {
        const uint64_t prow = (uint64_t) chunk_most() * (uint64_t) g.n_head,
                       seg = (uint64_t) c.seg_rows * g.n_head * (D_ + 2) * 4;
        const uint64_t srow =
            chunk_sets() > 1 ? (uint64_t) std::min(chunk_most(), kStageRows) * (uint64_t) g.n_head : 0;
        own_bytes += prow * (2 * D_ + 3) * 4 + (uint64_t) chunk_most() * 4 + seg +
                     (srow > 0 ? srow * (2 * D_ + 3) * 4 + seg : 0);
    }
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    if (own) fr = (size_t) std::min<uint64_t>(fr, budget);
    c.cap = fr > keep + own_bytes ? (int64_t) ((fr - keep - own_bytes) / per_pos) / unit * unit : 0;
    if (c.cap < unit || !lamina::core::vmm_available()) {
        if (!own)
            std::fprintf(stderr, "lamina: --cell-gpus: GPU %d (%s) has no room for cells: left out\n", dev,
                         c.name.c_str());
        return false;
    }
    CK(cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&c.ev, cudaEventDisableTiming));
    if (!own && !cell_clocks.empty()) {
        const std::string& spec = cell_clocks[std::min(at, cell_clocks.size() - 1)];
        std::string why;
        if (spec != "0" && !clocks.add(dev, spec, why))
            std::fprintf(stderr, "lamina: --cell-gpu-clocks %s: %s: GPU %d keeps the driver's clocks\n", spec.c_str(),
                         why.c_str(), dev);
    }
    if (!card_slots(c, std::min<int64_t>(c.cap, kCardSlots))) {   // (the first lot's ranges:
                                                                  // they grow with its units)
        std::fprintf(stderr, "lamina: --cell-gpus: GPU %d: the cells' address range could not be reserved\n", dev);
        throw Fatal{1};
    }
    c.q = (float*) c.dev_buf(rows * D_ * 4);
    c.ns = (float*) c.dev_buf(rows * 4);
    c.n_part = stretches(c.cap);
    c.part = (float*) c.dev_buf(rows * (size_t) c.n_part * (D_ + 2) * 4);
    c.sum = (float*) c.dev_buf(rows * (D_ + 2) * 4);
    c.step = (int32_t*) c.dev_buf((kMaxT + 4) * 4);
    c.step_h = (int32_t*) c.host_buf((kMaxT + 4) * 4);
    c.sum_h = (float*) c.host_buf(rows * (D_ + 2) * 4);
    card_empty(c);
    c.empty_d = (float*) c.dev_buf(rows * (D_ + 2) * 4);
    CK(cudaMemcpy(c.empty_d, c.sum_h, rows * (D_ + 2) * 4, cudaMemcpyHostToDevice));
    return true;
}

void Engine::card_free(Card& c) {
    if (cudaSetDevice(c.dev) != cudaSuccess) return;
    if (c.st != nullptr) (void) cudaStreamSynchronize(c.st);
    c.k_vm.clear();
    c.v_vm.clear();
    for (Card::Park& q : c.park) {
        q.k_vm.clear();
        q.v_vm.clear();
    }
    for (void* d : c.dev_mem) cudaFree(d);
    for (void* h : c.host_mem) cudaFreeHost(h);
    c.dev_mem.clear();
    c.host_mem.clear();
    if (c.ev != nullptr) cudaEventDestroy(c.ev);
    if (c.ev2 != nullptr) cudaEventDestroy(c.ev2);
    if (c.st != nullptr) cudaStreamDestroy(c.st);
    c.ev = c.ev2 = nullptr;
    c.st = nullptr;
}

void Engine::card_empty(Card& c) {
    const size_t rows = (size_t) kMaxT * (size_t) m->g.n_head, w = (size_t) m->g.head_dim + 2;
    for (size_t r = 0; r < rows; ++r) {
        std::fill(c.sum_h + r * w, c.sum_h + (r + 1) * w, 0.f);
        c.sum_h[r * w] = -FLT_MAX;
    }
}

bool Engine::evict() {
    const Geometry& g = m->g;
    if (cards.empty() || lo + unit + std::max(g.rel_extent, g.n_swa) > pos()) return false;
    if (lo + unit + std::max(g.rel_extent, g.n_swa) > evict_end) {
        evict_held = true;
        return false;
    }
    int best = -1;
    for (size_t i = 0; i < cards.size(); ++i)
        if (card_held(cards[i]) + unit <= cards[i].cap && (best < 0 || cards[i].cells < cards[(size_t) best].cells))
            best = (int) i;
    if (best < 0) return units_give() && evict();   // (the cards are full: a parked conversation's units to its buffer)
    Card& c = cards[(size_t) best];
    const uint64_t G = lamina::core::vmm_granularity();
    const uint64_t bytes = (uint64_t) unit * cell_bytes;
    const int64_t c0 = (int64_t) ((uint64_t) c.cells * cell_bytes / G),
                  c1 = (int64_t) (((uint64_t) c.cells * cell_bytes + bytes) / G);
    const auto t_move = std::chrono::steady_clock::now();
    homes_sync();
    auto none = [] { return (lamina::core::VmmChunk) 0; };
    bool ok = card_slots(c, c.cells + unit);
    {
        const OnDevice dv(c.dev);
        for (size_t i = 0; i < c.k_vm.size() && ok; ++i)
            ok = c.k_vm[i]->map_range(c0, c1, none) && c.v_vm[i]->map_range(c0, c1, none);
    }
    if (!ok) {   // (its VRAM went elsewhere since the start: what this step mapped goes back, and it takes no more)
        card_free(c, c.k_vm, c.v_vm, c.cells);
        c.cap = card_held(c);
        return evict();
    }
    const int64_t m0 = (int64_t) ((uint64_t) lo * cell_bytes / G),
                  m1 = (int64_t) (((uint64_t) lo * cell_bytes + bytes) / G);
    // through pinned memory, two arrays under way at a time (a copy between cards' mapped ranges is refused);
    // a visit's cells from its own card
    int n = 0;
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        Visit& V = visits[vi];
        if (V.cells.ring) continue;
        const size_t fi = (size_t) full_of[vi];
        for (int side = 0; side < 2; ++side, ++n) {
            uint8_t* const via = stage_h[n & 1];
            if (n >= 2) {
                const OnDevice dv(c.dev);
                CK(cudaStreamSynchronize(c.st));
            }
            {
                const OnDevice dv(home_dev(vi));
                CK(cudaMemcpyAsync(via, (side ? V.cells.v : V.cells.k) + (size_t) lo * cell_bytes, bytes,
                                   cudaMemcpyDeviceToHost, home_st(vi)));
                CK(cudaStreamSynchronize(home_st(vi)));
            }
            const OnDevice dv(c.dev);
            CK(cudaMemcpyAsync((side ? c.v_vm[fi] : c.k_vm[fi])->base() + (size_t) c.cells * cell_bytes, via, bytes,
                               cudaMemcpyHostToDevice, c.st));
        }
    }
    {
        const OnDevice dv(c.dev);
        CK(cudaStreamSynchronize(c.st));
    }
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        Visit& V = visits[vi];
        if (V.cells.ring) continue;
        const OnDevice dv(home_dev(vi));
        for (int64_t i = m0; i < m1; ++i) {
            lamina::core::vmm_chunk_free(V.k_vm->unmap(i));
            lamina::core::vmm_chunk_free(V.v_vm->unmap(i));
        }
    }
    unit_card.push_back(best);
    c.cells += unit;
    lo += unit;
    ++moved_n;
    moved_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_move).count();
    card_lock(c);
    clocks.hold();   // (cells on cards: their clocks' locks, where they have some, until the request ends)
    return true;
}

int64_t Engine::unit_slot(size_t u) const {
    int64_t n = 0;
    for (size_t i = 0; i < u; ++i) n += unit_card[i] == unit_card[u];
    return n * unit;
}

void Engine::card_copy(Card& c, size_t fi, int side, int64_t cell, uint8_t* host, size_t bytes, bool to_host) {
    card_copy(c, *(side ? c.v_vm[fi] : c.k_vm[fi]), cell, host, bytes, to_host);
}

void Engine::card_copy(Card& c, lamina::core::VmmRange& range, int64_t cell, uint8_t* host, size_t bytes,
                       bool to_host) {
    uint8_t* const d = range.base() + (size_t) cell * cell_bytes;
    const OnDevice dv(c.dev);
    if (to_host) CK(cudaMemcpyAsync(host, d, bytes, cudaMemcpyDeviceToHost, c.st));
    else CK(cudaMemcpyAsync(d, host, bytes, cudaMemcpyHostToDevice, c.st));
    CK(cudaStreamSynchronize(c.st));
}

void Engine::cards_rewind(int64_t pos) {
    const int64_t reach = std::max(m->g.rel_extent, m->g.n_swa);
    if (lo == 0 || pos - reach >= lo) return;
    const int64_t u0 = std::max<int64_t>(0, pos - reach) / unit;   // the first unit the layers' cards hold after
    homes_sync();
    const uint64_t G = lamina::core::vmm_granularity();
    const size_t bytes = (size_t) unit * cell_bytes;
    // The layers' cards' own cells past `pos` are no sequence's: their memory goes back.  The ones before it stay
    // (a state restored within the bias table's reach above the first of them has cells on both sides of it).
    const int64_t keep = (int64_t) (((uint64_t) std::max(pos, lo) * cell_bytes + G - 1) / G);   // the first chunk
                                                                                                // past them
    const int64_t kept = pos > lo ? std::min(mapped, (int64_t) ((uint64_t) keep * G / cell_bytes)) : 0;   // their
                                                                                                          // end
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        Visit& V = visits[vi];
        if (V.cells.ring) continue;
        const OnDevice dv(home_dev(vi));
        for (int64_t i = keep; i < V.k_vm->chunks() && V.k_vm->mapped(i); ++i) {
            lamina::core::vmm_chunk_free(V.k_vm->unmap(i));
            lamina::core::vmm_chunk_free(V.v_vm->unmap(i));
        }
    }
    // the units that come back: up to `pos`, a unit's end (the cards drop the later ones)
    const int64_t top = std::min(lo, (pos + unit - 1) / unit * unit);
    lo = u0 * unit;
    mapped = lo;
    if (!window_for(lo, std::max(top, kept))) {
        std::fprintf(stderr, "lamina: no addresses for the cells a restored state brings back from the cards\n");
        throw Fatal{1};
    }
    if (!cells_map(lo, top)) {
        std::fprintf(stderr, "lamina: no VRAM for the cells a restored state brings back from the cards\n");
        throw Fatal{1};
    }
    mapped = std::max(top, kept);
    while ((int64_t) unit_card.size() > u0) {   // the cards' last units, the newest first
        const size_t u = unit_card.size() - 1;
        Card& c = cards[(size_t) unit_card[u]];
        c.cells -= unit;
        if ((int64_t) u * unit < pos)   // (cells the sequence keeps)
            for (size_t vi = 0; vi < visits.size(); ++vi) {
                Visit& V = visits[vi];
                if (V.cells.ring) continue;
                const size_t fi = (size_t) full_of[vi];
                for (int side = 0; side < 2; ++side) {
                    card_copy(c, fi, side, c.cells, stage_h[0], bytes, true);
                    const OnDevice dv(home_dev(vi));
                    CK(cudaMemcpyAsync((side ? V.cells.v : V.cells.k) + (size_t) u * bytes, stage_h[0], bytes,
                                       cudaMemcpyHostToDevice, home_st(vi)));
                    CK(cudaStreamSynchronize(home_st(vi)));
                }
            }
        card_free(c, c.k_vm, c.v_vm, c.cells);   // (the card's room is every lot's)
        if (c.cells == 0) card_empty(c);
        card_lock(c);
        unit_card.pop_back();
    }
}

void Engine::cards_clear() {
    if (lo == 0) return;
    homes_sync();
    const uint64_t G = lamina::core::vmm_granularity();
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        Visit& V = visits[vi];
        if (V.cells.ring) continue;
        const OnDevice dv(home_dev(vi));
        for (int64_t i = (int64_t) ((uint64_t) lo * cell_bytes / G); i < V.k_vm->chunks(); ++i) {
            if (!V.k_vm->mapped(i)) break;
            lamina::core::vmm_chunk_free(V.k_vm->unmap(i));
            lamina::core::vmm_chunk_free(V.v_vm->unmap(i));
        }
    }
    for (Card& c : cards) {
        c.cells = 0;
        card_free(c, c.k_vm, c.v_vm, 0);
        card_empty(c);
        card_lock(c);
    }
    unit_card.clear();
    lo = 0;
    mapped = 0;
    if (!ensure(std::min<int64_t>(ctx, kGrow))) {
        std::fprintf(stderr, "lamina: no VRAM for the first cells\n");
        throw Fatal{1};
    }
}

void Engine::cards_wait() {
    const bool mine = at_sat, two = second();
    {
        std::optional<HostTurn> turn;
        if (staging) turn.emplace(stage_mu);
        for (bool all = false; !all;) {
            all = true;
            for (Card& c : cards) {
                if (c.cells == 0 && (two || !cell_peer_now())) continue;   // (with cells_peer an empty card's push)
                CK(cudaSetDevice(c.dev));
                const cudaError_t q = cudaEventQuery(two ? c.ev2 : c.ev);
                if (q == cudaErrorNotReady) all = false;
                else CK(q);
            }
            if (!all) lamina::platform::cpu_relax();
        }
        (void) cudaGetLastError();   // (a query that was not ready leaves its code behind)
    }
    if (staging) use_card(mine);
    CK(cudaSetDevice(cur_dev()));
}

void Engine::seg_end(int fi, int T) {
    if (capturing) {
        Seg sg;
        sg.fi = fi;
        seg_cut(sg);
    }
    CK(cudaStreamSynchronize(st));
    cards_scan(fi, T);
}

void Engine::seg_begin() {
    cards_wait();
    if (capturing) capture_begin(st);
}

}   // namespace lamina::inkling2
