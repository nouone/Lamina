// include/lamina/core/card_loader.hpp - the shared loader (gguf_loader.hpp) for the engine paths that place every
// weight on the GPUs of a layer split (Gemma 4, NemoChonk): a matrix's GGUF blocks on the current device, its upload
// queued in that device's list for the load's end; a vector as floats; the bytes placed counted.
#pragma once

#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/run_owned.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lamina::core {

struct CardLoader : GgufLoader {
    std::map<int, std::vector<Upload>> jobs;   ///< each device's uploads to send
    uint64_t bytes = 0;                        ///< the bytes placed so far
    using GgufLoader::GgufLoader;

    static int current_device() {
        int dev = 0;
        LAMINA_CK(cudaGetDevice(&dev));
        return dev;
    }
    /// The matrix's GGUF blocks on the current device (with the arena's zeroed tail), its upload queued
    Mat mat(const std::string& name) {
        const lamina::TensorInfo* t = nullptr;
        const uint8_t* d = device_room(name, jobs[current_device()], &t);
        Mat w = mat_shape(*t);
        w.d = d;
        bytes += lamina::tensor_payload_bytes(*t);
        return w;
    }
    /// The tensor's values as floats on the current device
    const float* vec(const std::string& name) {
        bytes += find(name)->elements() * sizeof(float);
        return f32(name);
    }
    /// The queued uploads sent, each device's from it (the current one current again after); false with why in `err`
    bool send(const char* what, std::string& err) {
        const int here = current_device();
        bool ok = true;
        for (auto& [dev, list] : jobs) {
            LAMINA_CK(cudaSetDevice(dev));
            ok = ok && upload_parallel(list, what, err);
        }
        jobs.clear();
        LAMINA_CK(cudaSetDevice(here));
        return ok;
    }
};

}   // namespace lamina::core
