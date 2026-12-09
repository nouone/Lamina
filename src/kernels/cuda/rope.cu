// src/kernels/cuda/rope.cu - the process's rope configuration (rope_scaling.hpp), which every rope kernel's launch
// resolves into its kernel arguments.
#include "lamina/kernels/rope_scaling.hpp"

namespace lamina::kernels {

namespace {
// One writer - the engine's startup thread, before session_init captures any graph - and readers after it.
RopeScaling g_rope_scaling;
}   // namespace

void rope_scaling_set(const RopeScaling& scaling) { g_rope_scaling = scaling; }
const RopeScaling& rope_scaling() { return g_rope_scaling; }

}   // namespace lamina::kernels
