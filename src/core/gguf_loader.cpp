// src/core/gguf_loader.cpp - see include/lamina/core/gguf_loader.hpp.
#include "lamina/core/gguf_loader.hpp"

#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/workers.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <utility>

namespace lamina::core {

bool tensor_floats_reads(const lamina::TensorInfo& t) {
    return t.type == GgmlType::F32 || t.type == GgmlType::BF16 || t.type == GgmlType::F16 ||
           (t.type == GgmlType::Q8_0 && t.elements() % kQ8Values == 0);
}

bool tensor_floats(const lamina::TensorInfo& t, const uint8_t* src, std::vector<float>& h) {
    if (!tensor_floats_reads(t)) return false;
    h.resize((size_t) t.elements());
    if (!lamina::widen_floats(t.type, src, h.size(), h.data()))   // Q8_0: blocks of an fp16 scale and 32 int8
        for (size_t b = 0; b < h.size() / kQ8Values; ++b)
            lamina::dequantize_q8_0(src + b * kQ8_0Bytes, h.data() + b * kQ8Values);
    return true;
}

// Where the driver pins no more (an expert arena pinned as far as it allows: UD-Q4_K_XL's here) a thread's staging is
// pageable, each copy then waiting for itself; LAMINA_UPLOAD_PAGEABLE=1 (tests): every thread's.  The streams wait for
// the caller's work on the default stream (the zeros around its pieces: device_room's tails, a cleared allocation),
// which the threads' own ends then cover.
bool upload_pieces(size_t count, uint64_t stage_bytes, const UploadPiece& piece, const char* what, std::string& err) {
    if (count == 0) return true;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        err = std::string(what) + ": no device";
        return false;
    }
    Event entry;   // the caller's default-stream work so far
    if (!entry.create(cudaEventDisableTiming) || cudaEventRecord(entry, nullptr) != cudaSuccess) {
        err = std::string(what) + ": " + cudaGetErrorString(entry != nullptr ? cudaGetLastError() : entry.refusal());
        return false;
    }
    const char* force = std::getenv("LAMINA_UPLOAD_PAGEABLE");
    const bool pinned_ok = force == nullptr || std::atoi(force) == 0;
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    std::atomic<int> first_err{(int) cudaSuccess};   // a worker's error (the runtime's last error is per thread)
    std::mutex why_mu;
    std::string why_first;   // a piece's error, the first one's
    auto fail = [&](cudaError_t e) {
        int none = (int) cudaSuccess;
        first_err.compare_exchange_strong(none, (int) e);
        bad = true;
    };
    // piece i into `stage`: false with the first refusal kept (what it threw too)
    auto fill = [&](size_t i, uint8_t* stage, void*& dev, uint64_t& n) {
        std::string why;
        bool filled = false;
        try {
            filled = piece(i, stage, dev, n, why);
        } catch (const std::exception& x) {
            why = std::string(what) + ": " + x.what();
        }
        if (filled) return true;
        const std::lock_guard<std::mutex> lk(why_mu);
        if (why_first.empty()) why_first = why.empty() ? std::string(what) + ": a piece failed" : why;
        bad = true;
        return false;
    };
    auto worker = [&] {
        Stream s;
        HostAlloc pinned;
        std::unique_ptr<uint8_t[]> pageable;
        uint8_t* stage = nullptr;
        Event done[2];
        bool live[2] = {false, false};
        cudaError_t e = cudaSetDevice(device);
        if (e == cudaSuccess && !s.create(cudaStreamNonBlocking)) e = s.refusal();
        if (e == cudaSuccess) e = cudaStreamWaitEvent(s, entry, 0);
        if (e == cudaSuccess && pinned_ok && pinned.alloc(2 * stage_bytes, cudaHostAllocDefault)) {
            stage = pinned.as<uint8_t>();
        } else if (e == cudaSuccess) {
            pageable.reset(new (std::nothrow) uint8_t[(size_t) (2 * stage_bytes)]);
            stage = pageable.get();
            if (stage == nullptr) e = cudaErrorMemoryAllocation;
        }
        for (Event& ev : done)
            if (e == cudaSuccess && !ev.create(cudaEventDisableTiming)) e = ev.refusal();
        if (e != cudaSuccess) fail(e);
        for (int h = 0; !bad; h ^= 1) {
            const size_t i = next.fetch_add(1);
            if (i >= count) break;
            if (live[h] && (e = cudaEventSynchronize(done[h])) != cudaSuccess) {
                fail(e);
                break;
            }
            void* dev = nullptr;
            uint64_t n = 0;
            if (!fill(i, stage + h * stage_bytes, dev, n)) break;
            e = cudaMemcpyAsync(dev, stage + h * stage_bytes, (size_t) n, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess) e = cudaEventRecord(done[h], s);
            if (e != cudaSuccess) {
                fail(e);
                break;
            }
            live[h] = true;
        }
        if (s != nullptr && (e = cudaStreamSynchronize(s)) != cudaSuccess) fail(e);
    };
    lamina::platform::run_workers(std::min<size_t>(kUploadThreads, count), worker);
    if (!bad) return true;
    err =
        !why_first.empty() ? why_first : std::string(what) + ": " + cudaGetErrorString((cudaError_t) first_err.load());
    return false;
}

namespace {

constexpr uint64_t kUploadPiece = 8ull << 20;   // upload_parallel's and upload_files' pieces

/// The jobs' bytes through upload_pieces in pieces of kUploadPiece at most, `fill(job, offset, stage, n, why)`
/// writing each into the staging
template <class Job, class Fill>
bool upload_jobs(const std::vector<Job>& jobs, const Fill& fill, const char* what, std::string& err) {
    std::vector<std::pair<size_t, uint64_t>> pieces;   // (job, offset)
    for (size_t j = 0; j < jobs.size(); ++j)
        for (uint64_t o = 0; o < jobs[j].bytes; o += kUploadPiece) pieces.emplace_back(j, o);
    return upload_pieces(
        pieces.size(), kUploadPiece,
        [&](size_t i, uint8_t* stage, void*& dev, uint64_t& n, std::string& why) {
            const auto [j, o] = pieces[i];
            n = std::min(kUploadPiece, jobs[j].bytes - o);
            dev = (uint8_t*) jobs[j].dev + o;
            return fill(jobs[j], o, stage, n, why);
        },
        what, err);
}

}   // namespace

// (upstream PR #2673's form: one synchronous cudaMemcpy a matrix took the mapping's faults one at a time, UD-Q4_K_XL's
// 2,975 MiB of dense matrices in ~1.5-2 s with the file cached)
bool upload_parallel(const std::vector<Upload>& jobs, const char* what, std::string& err) {
    const auto copy = [](const Upload& u, uint64_t o, uint8_t* stage, uint64_t n, std::string&) {
        std::memcpy(stage, u.src + o, (size_t) n);
        return true;
    };
    return upload_jobs(jobs, copy, what, err);
}

bool upload_files(const std::vector<FileUpload>& jobs, const char* what, std::string& err) {
    const auto read = [](const FileUpload& u, uint64_t o, uint8_t* stage, uint64_t n, std::string& why) {
        return u.file->read(u.offset + o, stage, n, why);
    };
    return upload_jobs(jobs, read, what, err);
}

bool shard_readers(const lamina::GgufModel& model, std::vector<lamina::platform::FileAt>& files, std::string& err) {
    files = std::vector<lamina::platform::FileAt>(model.size());
    for (size_t s = 0; s < model.size(); ++s)
        if (!files[s].open(model.shard(s).path(), false, err)) return false;
    return true;
}

bool upload_filled(void* dev, size_t n, uint64_t bytes, const UploadFill& fill, const char* what, std::string& err) {
    return upload_pieces(
        n, bytes,
        [&](size_t i, uint8_t* stage, void*& at, uint64_t& b, std::string& why) {
            at = (uint8_t*) dev + i * bytes;
            b = bytes;
            return fill(i, stage, why);
        },
        what, err);
}

bool GgufLoader::read_ahead(const std::function<bool(const std::string&)>& want, int threads, bool uncached,
                            std::string& e) {
    drop_ahead();   // (a read-ahead before: its buffer goes, and its tensors are the mapping's unless read again)
    std::vector<lamina::platform::SliceRun> runs;
    std::vector<std::pair<const lamina::TensorInfo*, uint64_t>> at;
    uint64_t total = 0;
    for (size_t s = 0; s < gm.size(); ++s)
        for (const lamina::TensorInfo& t : gm.shard(s).tensors()) {
            const uint64_t n = lamina::tensor_payload_bytes(t);
            if (n == 0 || !gm.in_bounds(t, s) || !want(t.name)) continue;
            runs.push_back({gm.shard(s).path(), gm.shard(s).data_start() + t.offset, n, total, n, 1, 0});
            at.emplace_back(&t, total);
            total += (n + 63) / 64 * 64;
        }
    // read ahead where the RAM holds it (an allocation that succeeds proves nothing: Linux overcommits, and Windows
    // backs it with a page file that grows), else from the mapping, whose pages the OS can drop again
    if (uint64_t avail = 0; lamina::platform::available_ram(avail) && total > avail) return true;
    pre_buf_.reset(new (std::nothrow) uint8_t[std::max<uint64_t>(total, 64)]);
    if (!pre_buf_) return true;
    uint8_t* b = pre_buf_.get();
    const uint64_t piece = uncached ? lamina::platform::kUncachedPiece : lamina::platform::kCachedPiece;
    if (!lamina::platform::read_slices(runs, threads, uncached, piece, [b](int) { return b; }, e)) return false;
    for (const auto& [t, o] : at) pre_[t] = b + o;
    return true;
}

void GgufLoader::drop_ahead() {
    pre_.clear();
    pre_buf_.reset();
}

const lamina::TensorInfo* GgufLoader::find(const std::string& name, size_t* s) const {
    const lamina::TensorInfo* t = gm.find(name, s);
    if (!t) {
        std::fprintf(stderr, "lamina: missing %s\n", name.c_str());
        throw Fatal{1};
    }
    return t;
}

const uint8_t* GgufLoader::host(const std::string& name, const lamina::TensorInfo** ti) const {
    size_t s = 0;
    const lamina::TensorInfo* t = find(name, &s);
    if (ti) *ti = t;
    if (const auto it = pre_.find(t); it != pre_.end()) return it->second;
    return gm.shard(s).tensor_data(*t);
}

uint8_t* GgufLoader::device_bytes(const std::string& name, const lamina::TensorInfo** ti) const {
    const lamina::TensorInfo* t = nullptr;
    const uint8_t* src = host(name, &t);
    if (ti) *ti = t;
    return arena.copy(src, lamina::tensor_payload_bytes(*t), kWeightPad);
}

uint8_t* GgufLoader::device_room(const std::string& name, std::vector<Upload>& jobs,
                                 const lamina::TensorInfo** ti) const {
    const lamina::TensorInfo* t = nullptr;
    const uint8_t* src = host(name, &t);
    if (ti) *ti = t;
    const uint64_t n = lamina::tensor_payload_bytes(*t);
    uint8_t* d = arena.take(n + kWeightPad);
    LAMINA_CK(cudaMemset(d + n, 0, kWeightPad));   // (on the default stream: upload_parallel's copies wait for it)
    jobs.push_back({d, src, n});
    return d;
}

std::vector<float> GgufLoader::floats(const std::string& name) const {
    const lamina::TensorInfo* t = nullptr;
    const uint8_t* src = host(name, &t);
    std::vector<float> h;
    if (!tensor_floats(*t, src, h)) {
        std::fprintf(stderr, "lamina: %s is %s, expected F32, BF16, F16 or Q8_0\n", name.c_str(), t->type_name());
        throw Fatal{1};
    }
    return h;
}

}   // namespace lamina::core
