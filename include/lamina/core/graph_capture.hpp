// include/lamina/core/graph_capture.hpp - a graph recorded on a stream: the capture begun, the recording's failure or
// exception its own, the capture ended into a graph ready to launch (instantiated, uploaded and its stream
// synchronized), a step's failure reported as that step's and cleared.
#pragma once

#include "lamina/core/cuda_owners.hpp"

#include <cuda_runtime.h>

#include <exception>
#include <string>
#include <utility>

namespace lamina::core {

/// Ends the capture `s` began (cudaStreamBeginCapture) into `exec`: the graph instantiated, uploaded and `s`
/// synchronized, so neither the instantiation nor the kernels it loads wait for a first launch (whose implicit upload
/// waited behind a device-side spin); with LAMINA_GRAPH_DUMP set, the graph written out first as `dump` (empty: not).
/// `recorded` false (the recording failed, its reason in `err`): the capture ended and dropped, `err` as it was.
/// Otherwise false on the first step that fails, `err` "<what>: <step>: <CUDA's words>".  On every failure `exec` is
/// null and the thread's last error cleared: the kernels' launch checks would take it for theirs and end the process.
bool end_capture(cudaStream_t s, bool recorded, cudaGraphExec_t& exec, const std::string& what, std::string& err,
                 const std::string& dump = {});

/// A graph recorded on `s` into `exec`: the capture begun (the thread's alone), `record()` called (false: it failed,
/// its reason in `err`) and the capture ended (end_capture).  An exception the recording throws (a kernel wrapper's
/// refused argument or CUDA error) is its failure, `err` "<what>: <its message>", and the capture is ended all the
/// same: a stream left capturing refuses its owner's next sync, and the error that leaves behind is the next launch
/// check's.  Another (run_owned's Fatal, the run's end) goes on once the capture is ended.
template <class Record>
bool capture_graph(cudaStream_t s, cudaGraphExec_t& exec, const std::string& what, std::string& err, Record&& record,
                   const std::string& dump = {}) {
    exec = nullptr;
    if (const cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal); e != cudaSuccess) {
        err = what + ": begin capture: " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    bool recorded = false;
    try {
        recorded = record();
    } catch (const std::exception& e) {
        err = what + ": " + e.what();
    } catch (...) {
        std::string ended;
        end_capture(s, false, exec, what, ended, dump);
        throw;
    }
    return end_capture(s, recorded, exec, what, err, dump);
}

/// The same into an owner, which holds the graph from then on (and keeps the one it held where the capture fails).
template <class Record>
bool capture_graph(cudaStream_t s, GraphExec& exec, const std::string& what, std::string& err, Record&& record,
                   const std::string& dump = {}) {
    cudaGraphExec_t x = nullptr;
    if (!capture_graph(s, x, what, err, std::forward<Record>(record), dump)) return false;
    exec.reset(x);
    return true;
}

}   // namespace lamina::core
