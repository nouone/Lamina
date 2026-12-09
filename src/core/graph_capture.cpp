// src/core/graph_capture.cpp - see include/lamina/core/graph_capture.hpp.
#include "lamina/core/graph_capture.hpp"

#include "lamina/core/graph_dump.hpp"

namespace lamina::core {

bool end_capture(cudaStream_t s, bool recorded, cudaGraphExec_t& exec, const std::string& what, std::string& err,
                 const std::string& dump) {
    exec = nullptr;
    cudaGraph_t graph = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(s, &graph);
    auto fail = [&](const char* step, cudaError_t e) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        if (exec != nullptr) cudaGraphExecDestroy(exec);
        exec = nullptr;
        if (step != nullptr) err = what + ": " + step + ": " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    };
    if (!recorded) return fail(nullptr, ended);
    if (ended != cudaSuccess) return fail("end capture", ended);
    if (!dump.empty()) dump_graph_if_asked(graph, dump);
    if (const cudaError_t e = cudaGraphInstantiate(&exec, graph, 0); e != cudaSuccess) {
        exec = nullptr;
        return fail("instantiate", e);
    }
    cudaGraphDestroy(graph);
    graph = nullptr;
    if (const cudaError_t e = cudaGraphUpload(exec, s); e != cudaSuccess) return fail("upload", e);
    if (const cudaError_t e = cudaStreamSynchronize(s); e != cudaSuccess) return fail("sync", e);
    return true;
}

}   // namespace lamina::core
