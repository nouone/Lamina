// tests/core/graph_dump_test.cu - dump_graph (graph_dump.hpp) over a graph of four nodes: a kernel given its argument
// pointers, the same kernel given its arguments packed in one buffer (`extra`, as the driver's launches pass them), a
// memset and a host call, each after the one before: a line a node, both kernels' arguments in hex, each node's
// predecessor.  A GPU, well under a second; no device: skipped (77).
#include "lamina/core/graph_dump.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

__global__ void add_kernel(int* p, int v) { p[threadIdx.x] += v; }
void host_call(void*) {}

constexpr int kInts = 32;
constexpr int kFirst = 0x11223344, kSecond = 0x55667788;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

std::vector<std::string> lines_of(const std::string& path) {
    std::vector<std::string> out;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) out.push_back(line);
    return out;
}

/// `n` bytes at `p` in hex, as dump_graph writes them
std::string hex(const void* p, size_t n) {
    std::string s;
    char b[3];
    for (size_t i = 0; i < n; ++i) {
        std::snprintf(b, sizeof b, "%02x", ((const unsigned char*) p)[i]);
        s += b;
    }
    return s;
}

bool has(const std::string& line, const std::string& part) { return line.find(part) != std::string::npos; }

}   // namespace

int main() {
    std::printf("graph_dump_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    int* d = nullptr;
    cudaGraph_t g = nullptr;
    bool ok = cudaMalloc(&d, kInts * sizeof(int)) == cudaSuccess && cudaGraphCreate(&g, 0) == cudaSuccess;
    int first = kFirst;
    void* args[] = {&d, &first};
    cudaKernelNodeParams kp{};
    kp.func = (void*) add_kernel;
    kp.gridDim = dim3(1);
    kp.blockDim = dim3(kInts);
    kp.kernelParams = args;
    struct Packed {   // the kernel's arguments at their offsets (a pointer, then an int)
        int* p;
        int v;
    } packed{d, kSecond};
    size_t packed_size = offsetof(Packed, v) + sizeof packed.v;   // the arguments' space, no padding after it
    void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &packed, CU_LAUNCH_PARAM_BUFFER_SIZE, &packed_size,
                     CU_LAUNCH_PARAM_END};
    cudaKernelNodeParams kx = kp;
    kx.kernelParams = nullptr;
    kx.extra = extra;
    cudaMemsetParams mp{};
    mp.dst = d;
    mp.elementSize = sizeof(int);
    mp.width = kInts;
    mp.height = 1;
    cudaHostNodeParams hp{};
    hp.fn = host_call;
    cudaGraphNode_t n[4] = {};
    ok = ok && cudaGraphAddKernelNode(&n[0], g, nullptr, 0, &kp) == cudaSuccess &&
         cudaGraphAddKernelNode(&n[1], g, &n[0], 1, &kx) == cudaSuccess &&
         cudaGraphAddMemsetNode(&n[2], g, &n[1], 1, &mp) == cudaSuccess &&
         cudaGraphAddHostNode(&n[3], g, &n[2], 1, &hp) == cudaSuccess;
    check(ok, "a graph of four nodes");
    const std::string path = "graph_dump_test.txt";
    std::string err;
    const bool dumped = ok && lamina::core::dump_graph(g, path, err);
    const std::vector<std::string> l = lines_of(path);
    check(dumped && l.size() == 4, "written, a line a node" + (err.empty() ? std::string() : ": " + err));
    const std::string ptr = hex(&d, sizeof d);
    const bool kernels = l.size() == 4 && has(l[0], " kernel ") && has(l[0], ptr + " " + hex(&first, sizeof first)) &&
                         has(l[1], " kernel ") && has(l[1], ptr + " " + hex(&packed.v, sizeof packed.v));
    check(kernels, "both kernels' arguments in hex, the packed one's read at their offsets");
    check(l.size() == 4 && has(l[2], " set ") && has(l[3], " host ") && has(l[1], " after 0") &&
              has(l[2], " after 1") && has(l[3], " after 2"),
          "the memset and the host call, each node after the one before");
    std::remove(path.c_str());
    if (g != nullptr) cudaGraphDestroy(g);
    cudaFree(d);
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
