#include "lamina/core/native_dense.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/kernels/cpu/q8_0_rows.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/slice_read.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <set>

namespace lamina::core {
bool past_trunk(const std::string& name, int64_t n_layers) { return lamina::block_layer(name) >= n_layers; }

int64_t trunk_layers(const lamina::GgufFile& meta) {
    const lamina::MetaValue* arch = meta.get("general.architecture");
    const lamina::MetaValue* n = arch != nullptr ? meta.get(arch->s + ".block_count") : nullptr;
    if (n == nullptr || !n->is_int()) return std::numeric_limits<int64_t>::max();
    const lamina::MetaValue* mtp = meta.get(arch->s + ".nextn_predict_layers");
    return (int64_t) n->u - (mtp != nullptr && mtp->is_int() ? (int64_t) mtp->u : 0);
}

bool native_dense_name(const std::string& name, bool include_ple_key, int64_t n_layers) {
    if (name.rfind("blk.", 0) != 0 || past_trunk(name, n_layers)) return false;
    if (include_ple_key && name.ends_with(".ple_key.weight")) return true;
    static const char* suffixes[] = {".attn_qkv.weight",      ".attn_gate.weight",      ".ssm_out.weight",
                                     ".attn_q.weight",        ".attn_k.weight",         ".attn_v.weight",
                                     ".attn_output.weight",   ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight",
                                     ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes)
        if (name.ends_with(suffix)) return true;
    return false;
}

bool native_dense_served(const std::string& name, uint32_t type, bool include_ple_key, int64_t n_layers) {
    if (!native_dense_name(name, include_ple_key, n_layers)) return false;
    if (type == GgmlType::BF16) return !name.ends_with(".ple_key.weight");
    return lamina::kernels::native_mmvq_supported((int) type);
}

uint64_t native_dense_bytes(uint32_t type, int64_t n_in, int64_t n_out) {
    if (type == GgmlType::BF16) return (uint64_t) n_in * (uint64_t) n_out * 2;
    return lamina::kernels::native_mmvq_weight_bytes((int) type, (int) n_in, (int) n_out);
}

bool hc_q8_type(uint32_t type) {
    return type == GgmlType::Q8_0 || type == GgmlType::BF16 || type == GgmlType::F16 || type == GgmlType::F32;
}

bool hc_q8_name(const std::string& name, int64_t n_layers) {
    if (name.rfind("blk.", 0) != 0) return name == "output_hc_down.weight" || name == "output_hc_up.weight";
    if (past_trunk(name, n_layers)) return false;
    return name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_attn_up.weight") ||
           name.ends_with(".hc_ffn_down.weight") || name.ends_with(".hc_ffn_up.weight");
}

std::string dense_spans_problem(const lamina::GgufModel& model) {
    const int64_t n_layers = trunk_layers(model.meta());
    for (size_t s = 0; s < model.size(); ++s) {
        const lamina::GgufFile& gguf = model.shard(s);
        // the trunk's tensors not uploaded too: the pack and the expert source read them from the file
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        for (const auto& tensor : gguf.tensors()) {
            if (past_trunk(tensor.name, n_layers)) continue;
            const uint64_t bytes = lamina::tensor_payload_bytes(tensor);
            if (bytes == 0)   // a type without a block geometry, a row no block divides, no values or an overflow
                return "native dense: invalid block geometry or extent " + tensor.name;
            if (tensor.offset > payload || bytes > payload - tensor.offset)
                return "native dense: truncated payload " + tensor.name;
        }
    }
    return {};
}

namespace {
/// A matrix's place in its owner's one allocation: at cudaMalloc's alignment, with room for `tail` bytes after it
constexpr uint64_t kMatrixAlign = 256;
uint64_t room_of(uint64_t bytes, uint64_t tail = 0) {
    return (bytes + tail + kMatrixAlign - 1) / kMatrixAlign * kMatrixAlign;
}

/// An owner's allocation of `bytes` on the current device (`zero`: cleared on the default stream, which
/// upload_files' copies wait for); false with what failed in `err`.
bool alloc_all(DeviceBuffer& data, uint64_t bytes, bool zero, const char* who, size_t n, std::string& err) {
    cudaError_t status = data.alloc(bytes) ? cudaSuccess : data.refusal();
    if (status == cudaSuccess && zero) status = cudaMemset(data.get(), 0, bytes);
    if (status == cudaSuccess) return true;
    (void) cudaGetLastError();
    char what[96];
    std::snprintf(what, sizeof what, "%s: %zu matrices, %.1f MiB: ", who, n, (double) bytes / (1024.0 * 1024.0));
    err = what + std::string(cudaGetErrorString(status));
    return false;
}

struct Pending {
    WeightRef* ref;
    int type;
    uint64_t at;      // its place in the allocation
    FileUpload job;   // its bytes in their shard (`dev` set once allocated)
};

/// The names of the tensors of the model of `shards` that `take(tensor, the trunk's layer count)` takes, into `out`;
/// false with the error, `what` naming the caller
template <class Take>
bool tensor_names(const std::vector<std::string>& shards, const char* what, const Take& take,
                  std::set<std::string>& out, std::string& err) {
    try {
        const lamina::GgufModel model(shards);
        const int64_t n_layers = trunk_layers(model.meta());
        for (size_t s = 0; s < model.size(); ++s)
            for (const auto& t : model.shard(s).tensors())
                if (take(t, n_layers)) out.insert(t.name);
        return true;
    } catch (const std::exception& error) {
        err = std::string(what) + ": " + error.what();
        return false;
    }
}
}   // namespace

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key, std::set<std::string>& out,
                               std::string& err) {
    const auto served = [&](const lamina::TensorInfo& t, int64_t n_layers) {
        return native_dense_served(t.name, t.type, include_ple_key, n_layers) && t.shape.size() == 2;
    };
    return tensor_names(shards, "native dense", served, out, err);
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key) {
    if (data_.get() != nullptr) {
        err = "native dense: already loaded";
        return false;
    }
    if (shards.empty()) {
        err = "native dense: at least one GGUF shard is required";
        return false;
    }
    try {
        std::vector<Pending> pending;
        uint64_t total = 0, room = 0;
        // the shards together: a later shard's merged weights are listed by their halves (lamina::split_merged)
        const lamina::GgufModel model(shards);
        err = lamina::check_architecture(model.meta());   // (the metadata shard's guard)
        if (err.empty()) err = dense_spans_problem(model);
        if (!err.empty()) return false;
        const int64_t n_layers = trunk_layers(model.meta());
        std::vector<lamina::platform::FileAt> files;
        if (!shard_readers(model, files, err)) return false;
        for (size_t s = 0; s < model.size(); ++s) {
            const lamina::GgufFile& gguf = model.shard(s);
            for (const auto& tensor : gguf.tensors()) {
                if (!native_dense_name(tensor.name, include_ple_key, n_layers)) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                auto& ref = found->second;
                if (ref.native_data) {
                    err = "native dense: override already attached";
                    return false;
                }
                if (!native_dense_served(tensor.name, tensor.type, include_ple_key, n_layers)) continue;
                // (a BF16 matrix's rows are read in pairs: MMVF's)
                if (ref.kind != WeightKind::Native || tensor.shape.size() != 2 || ref.ne0 <= 0 || ref.ne0 > INT_MAX ||
                    ref.ne1 <= 0 || ref.ne1 > INT_MAX || tensor.shape[0] != (uint64_t) ref.ne0 ||
                    tensor.shape[1] != (uint64_t) ref.ne1 || (tensor.type == GgmlType::BF16 && ref.ne0 % 2 != 0)) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                const auto bytes = native_dense_bytes(tensor.type, ref.ne0, ref.ne1);
                pending.push_back(Pending{
                    &ref, (int) tensor.type, room, {nullptr, &files[s], gguf.data_start() + tensor.offset, bytes}});
                total += bytes;
                // a zeroed tail: the prompt path's MMQ reads past the last row of a matrix whose rows are not whole
                // 256-value steps (the shared expert's down projection, 640), and NaN times a zero input is NaN
                room += room_of(bytes, kWeightPad);
            }
        }
        if (pending.empty()) {
            err = "native dense: no supported GDN/QSA matrices in supplied shards";
            return false;
        }
        DeviceBuffer data;
        if (!alloc_all(data, room, true, "native dense", pending.size(), err)) return false;
        std::vector<FileUpload> jobs;
        jobs.reserve(pending.size());
        for (Pending& p : pending) {
            p.job.dev = data.as<uint8_t>() + p.at;
            jobs.push_back(p.job);
        }
        if (!upload_files(jobs, "native dense upload", err)) return false;
        // All checks and the upload finish before publishing any reference.
        for (const Pending& p : pending) {
            p.ref->native_data = data.as<uint8_t>() + p.at;
            p.ref->native_type = p.type;
        }
        data_ = std::move(data);
        count_ = pending.size();
        bytes_ = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

bool HcQ8::names(const std::vector<std::string>& shards, std::set<std::string>& out, std::string& err) {
    const auto rounded = [](const lamina::TensorInfo& t, int64_t n_layers) {
        return hc_q8_name(t.name, n_layers) && hc_q8_type(t.type);
    };
    return tensor_names(shards, "hc q8", rounded, out, err);
}

bool HcQ8::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err) {
    try {
        struct Job {
            size_t shard;
            const lamina::GgufFile* gguf;
            const lamina::TensorInfo* t;
            WeightRef* ref;
            uint32_t type;         // Q8_0 (its blocks split into codes and scales) or F32, F16, BF16 rows
            uint64_t q_at, s_at;   // its codes' and its scales' places in the allocation
        };
        const lamina::GgufModel model(shards);
        const int64_t n_layers = trunk_layers(model.meta());
        std::vector<Job> jobs;
        uint64_t room = 0, span = 0;   // the allocation's bytes, and the largest matrix's span in it
        for (size_t s = 0; s < model.size(); ++s) {
            const lamina::GgufFile& gguf = model.shard(s);
            for (const auto& t : gguf.tensors()) {
                if (!hc_q8_name(t.name, n_layers) || !hc_q8_type(t.type)) continue;
                auto found = table.table_.find(t.name);
                if (found == table.table_.end()) {
                    err = "hc q8: tensor absent from the canonical table: " + t.name;
                    return false;
                }
                WeightRef& ref = found->second;
                if (t.shape.size() != 2 || t.shape[0] != (uint64_t) ref.ne0 || t.shape[1] != (uint64_t) ref.ne1 ||
                    ref.ne0 % 32 != 0) {
                    err = "hc q8: " + t.name + " has another shape (" + t.type_name() + ")";
                    return false;
                }
                const uint64_t n = (uint64_t) (ref.ne0 * ref.ne1);
                const uint64_t q_at = room;
                room += room_of(n);
                jobs.push_back(Job{s, &gguf, &t, &ref, t.type, q_at, room});
                room += room_of(n / 32 * 2);
                span = std::max(span, room - q_at);
            }
        }
        if (jobs.empty()) return true;
        // the matrices read from their shards (a read's pages come from the file cache in large pieces; the mapping's
        // come a fault at a time)
        std::vector<lamina::platform::FileAt> files;
        if (!shard_readers(model, files, err)) return false;
        DeviceBuffer data;
        if (!alloc_all(data, room, false, "hc q8", jobs.size(), err)) return false;
        auto* base = data.as<uint8_t>();
        // a matrix a piece on upload_pieces' threads (one rounded IQ3_S's 194 BF16 matrices in 2 s): its codes, then
        // its scales at their places' distance, written into the staging and sent as one copy
        const auto piece = [&](size_t k, uint8_t* stage, void*& dev, uint64_t& bytes, std::string& why) {
            const Job& j = jobs[k];
            const int64_t cols = j.ref->ne0, rows = j.ref->ne1;
            const uint64_t n = (uint64_t) (rows * cols), gap = j.s_at - j.q_at;
            int8_t* q = (int8_t*) stage;
            uint16_t* s = (uint16_t*) (stage + gap);
            std::memset(stage + n, 0, (size_t) (gap - n));
            std::vector<float> row((size_t) cols);
            thread_local std::vector<uint8_t> in;   // the matrix as stored
            in.resize((size_t) lamina::tensor_payload_bytes(*j.t));
            if (!files[j.shard].read(j.gguf->data_start() + j.t->offset, in.data(), in.size(), why)) return false;
            const uint8_t* src = in.data();
            const size_t value_bytes = j.type == GgmlType::F32 ? sizeof(float) : sizeof(uint16_t);
            for (int64_t r = 0; r < rows; ++r) {
                int8_t* qr = q + r * cols;
                uint16_t* sr = s + r * (cols / 32);
                if (j.type == GgmlType::Q8_0) {   // as stored: {f16 d, 32 codes} a block
                    const uint8_t* bl = src + (size_t) (r * (cols / 32)) * kQ8_0Bytes;
                    for (int64_t b = 0; b < cols / 32; ++b) {
                        std::memcpy(sr + b, bl + b * kQ8_0Bytes, 2);
                        std::memcpy(qr + b * 32, bl + b * kQ8_0Bytes + 2, 32);
                    }
                    continue;
                }
                lamina::widen_floats(j.type, src + (size_t) (r * cols) * value_bytes, (size_t) cols, row.data());
                lamina::kernels::cpu::quantize_q8_0_row_split(row.data(), cols, qr, sr);
            }
            dev = base + j.q_at;
            bytes = gap + n / 32 * 2;
            return true;
        };
        if (!upload_pieces(jobs.size(), span, piece, "hc q8: the upload", err)) return false;
        for (const Job& j : jobs) {
            bytes_ += (uint64_t) (j.ref->ne0 * j.ref->ne1) / 32 * kQ8_0Bytes;   // the codes and an f16 scale a 32
            if (j.type == GgmlType::Q8_0) ++q8_0_;
            j.ref->hc_codes = (const int8_t*) (base + j.q_at);
            j.ref->hc_scales = (const uint16_t*) (base + j.s_at);
        }
        data_ = std::move(data);
        count_ = jobs.size();
        return true;
    } catch (const std::exception& error) {
        err = std::string("hc q8: ") + error.what();
        return false;
    }
}
}   // namespace lamina::core
