// The MXFP4 tensor-core expert pair against the path MXFP4 took before the
// port: nemo_grouped_moe, which does up -> clamped_relu2 -> q8_1 -> down for
// the same rows.  Both compute the same integer dots; only the accumulation
// order differs (the MMA sums a 32-value block inside the tensor core), so the
// comparison is relative, with finiteness checked first.
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/nemo_prompt.hpp"
#include <cuda_runtime.h>

// block_mxfp4's declaration alone (ggml-common.h's GGML_COMMON_DECL_CPP), as
// src/kernels/cpu/iq_avx2.cpp includes it: third_party/ggml is on this
// target's include path (CMakeLists.txt), not exported by lamina_kernels.
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace lamina::kernels;
using lamina::GgmlType;

constexpr int kLat = 768, kFf = 4096, kRows = 3;
constexpr size_t kUpRow = size_t(kLat / 32) * sizeof(block_mxfp4);
constexpr size_t kDnRow = size_t(kFf / 32) * sizeof(block_mxfp4);

void ck(cudaError_t r) {
    if (r != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(r));
        std::exit(1);
    }
}

void run(cudaStream_t stream) {
    std::mt19937 rng(90210);
    std::vector<uint8_t> up(kUpRow * kFf), dn(kDnRow * kLat);
    for (auto& b : up) b = uint8_t(rng());
    for (auto& b : dn) b = uint8_t(rng());
    for (size_t i = 0; i < up.size(); i += sizeof(block_mxfp4)) up[i] = uint8_t(120 + rng() % 8);
    for (size_t i = 0; i < dn.size(); i += sizeof(block_mxfp4)) dn[i] = uint8_t(120 + rng() % 8);

    std::vector<float> x(size_t(kRows) * kLat);
    for (auto& f : x) f = float(int(rng() % 2000) - 1000) / 500.f;

    const size_t lat_packed = size_t(kRows) * kLat / 32 * 36;   // packed latent rows
    const size_t hid_packed = size_t(kRows) * kFf / 32 * 36;    // packed hidden rows

    lamina::core::DeviceBuffer dw_up, dw_dn, dx, dxq, dhq, ref, out, hid, tiles, toks, dsts;
    if (!dw_up.alloc(up.size()) || !dw_dn.alloc(dn.size()) || !dx.alloc(x.size() * 4) ||
        !dxq.alloc(lat_packed) || !dhq.alloc(hid_packed) || !ref.alloc(size_t(kRows) * kLat * 4) ||
        !out.alloc(size_t(kRows) * kLat * 4) || !hid.alloc(hid_packed) ||
        !tiles.alloc(2 * sizeof(NemoTcMoETile)) || !toks.alloc(kRows * 4) || !dsts.alloc(kRows * 4))
        std::exit(1);

    ck(cudaMemcpyAsync(dw_up.get(), up.data(), up.size(), cudaMemcpyHostToDevice, stream));
    ck(cudaMemcpyAsync(dw_dn.get(), dn.data(), dn.size(), cudaMemcpyHostToDevice, stream));
    ck(cudaMemcpyAsync(dx.get(), x.data(), x.size() * 4, cudaMemcpyHostToDevice, stream));

    // Tile descriptors: one tile covering all three rows for each projection.
    NemoTcMoETile h_up{}, h_dn{};
    h_up.w = dw_up.as<uint8_t>();
    h_up.row_off = 0;
    h_up.count = kRows;
    h_dn.w = dw_dn.as<uint8_t>();
    h_dn.row_off = 0;
    h_dn.count = kRows;
    int32_t h_tok[kRows] = {0, 1, 2};
    int32_t h_dst[kRows] = {0, 1, 2};
    ck(cudaMemcpyAsync(tiles.get(), &h_up, sizeof(h_up), cudaMemcpyHostToDevice, stream));
    ck(cudaMemcpyAsync(tiles.as<NemoTcMoETile>() + 1, &h_dn, sizeof(h_dn), cudaMemcpyHostToDevice, stream));
    ck(cudaMemcpyAsync(toks.get(), h_tok, sizeof(h_tok), cudaMemcpyHostToDevice, stream));
    ck(cudaMemcpyAsync(dsts.get(), h_dst, sizeof(h_dst), cudaMemcpyHostToDevice, stream));

    // Reference: the pre-port grouped path, same expert blob for every row.
    native_quantize_q8_1(dx.as<float>(), dxq.get(), kLat * kRows, 1, stream);
    NemoExpertBatch eb{};
    eb.count = kRows;
    for (int r = 0; r < kRows; ++r) {
        eb.up[r] = dw_up.as<uint8_t>();
        eb.dn[r] = dw_dn.as<uint8_t>();
        eb.tok[r] = r;
        eb.dst[r] = r;
    }
    nemo_grouped_moe(GgmlType::MXFP4, GgmlType::MXFP4, kUpRow, kDnRow, kLat, kFf, eb,
                     dxq.get(), dhq.get(), ref.as<float>(), stream, false);
    ck(cudaStreamSynchronize(stream));
    std::vector<float> expect(size_t(kRows) * kLat);
    ck(cudaMemcpy(expect.data(), ref.get(), expect.size() * 4, cudaMemcpyDeviceToHost));

    // Tensor-core path: pack the latent rows, then up (fused relu2 and q8_1
    // pack), then down.
    nemo_tc_pack_act(dx.as<float>(), dxq.get(), kLat, kRows, false, stream);
    nemo_tc_moe_up_mxfp4(tiles.as<NemoTcMoETile>(), 1, toks.as<int32_t>(), dxq.get(), kRows,
                        hid.get(), kRows, stream);
    nemo_tc_moe_down_mxfp4(tiles.as<NemoTcMoETile>() + 1, 1, dsts.as<int32_t>(), hid.get(), kRows,
                           out.as<float>(), stream);
    ck(cudaStreamSynchronize(stream));
    std::vector<float> got(size_t(kRows) * kLat);
    ck(cudaMemcpy(got.data(), out.get(), got.size() * 4, cudaMemcpyDeviceToHost));

    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "MXFP4 tensor-core output non-finite at %zu\n", i);
            std::exit(1);
        }
        const double err = std::fabs(double(got[i]) - double(expect[i]));
        worst = std::max(worst, err / (std::fabs(double(expect[i])) + 1e-3));
    }
    std::printf("mxfp4 tc parity: %zu values, max relative error %.3g\n", got.size(), worst);
    if (!(worst < 1e-2)) {
        std::fprintf(stderr, "MXFP4 tensor-core path disagrees with nemo_grouped_moe\n");
        std::exit(1);
    }
}
}  // namespace

int main() {
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    run(stream);
    ck(cudaStreamDestroy(stream));
    return 0;
}
