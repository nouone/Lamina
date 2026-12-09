// include/lamina/platform/nvml.hpp - NVML from the driver, one library for the whole process (the GPUs' choice and
// clock locks, the server's telemetry): loaded at the first use from the system's folders and, under Windows, then the
// driver's NVSMI folder (not PATH or the current folder); elsewhere libnvidia-ml.so.1, then libnvidia-ml.so.
#pragma once

namespace lamina::platform {

/// NVML's entry point `name`, else `fallback`'s (an older driver's): null without the library or either
void* nvml_symbol(const char* name, const char* fallback = nullptr);

/// Whether NVML is initialized: nvmlInit_v2 (else nvmlInit) is called until it succeeds, then not again
bool nvml_ready();

}   // namespace lamina::platform
