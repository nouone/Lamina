// src/core/graph_dump.cpp - see include/lamina/core/graph_dump.hpp.
#include "lamina/core/graph_dump.hpp"

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace lamina::core {
namespace {

void put_hex(std::FILE* f, const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) std::fprintf(f, "%02x", b[i]);
}

// the buffer a node made with `extra` packs its arguments in (CU_LAUNCH_PARAM_BUFFER_POINTER), or null
const uint8_t* packed_args(void* const* extra) {
    for (size_t i = 0; extra != nullptr && extra[i] != CU_LAUNCH_PARAM_END; i += 2)
        if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) return (const uint8_t*) extra[i + 1];
    return nullptr;
}

// a kernel: its function, grid, block, dynamic shared memory and each argument's bytes, from its argument pointers or,
// a node made with `extra`, at the argument's offset in the packed buffer ("?" where it has neither)
bool put_kernel(std::FILE* f, cudaGraphNode_t node) {
    cudaKernelNodeParams p{};
    if (cudaGraphKernelNodeGetParams(node, &p) != cudaSuccess) return false;
    const char* name = nullptr;
    if (cudaFuncGetName(&name, p.func) != cudaSuccess) name = nullptr;
    std::fprintf(f, " kernel %s grid %u,%u,%u block %u,%u,%u shared %u args", name != nullptr ? name : "?", p.gridDim.x,
                 p.gridDim.y, p.gridDim.z, p.blockDim.x, p.blockDim.y, p.blockDim.z, p.sharedMemBytes);
    const uint8_t* packed = p.kernelParams == nullptr ? packed_args(p.extra) : nullptr;
    for (size_t a = 0;; ++a) {   // until the call past the last argument fails
        size_t off = 0, size = 0;
        if (cudaFuncGetParamInfo(p.func, a, &off, &size) != cudaSuccess) break;
        const void* arg = p.kernelParams != nullptr ? p.kernelParams[a] : packed != nullptr ? packed + off : nullptr;
        std::fputc(' ', f);
        if (arg != nullptr) put_hex(f, arg, size);
        else std::fputc('?', f);
    }
    return true;
}

bool put_copy(std::FILE* f, cudaGraphNode_t node) {
    cudaMemcpy3DParms p{};
    if (cudaGraphMemcpyNodeGetParams(node, &p) != cudaSuccess) return false;
    std::fprintf(f, " copy %p -> %p extent %zu,%zu,%zu kind %d", p.srcPtr.ptr, p.dstPtr.ptr, p.extent.width,
                 p.extent.height, p.extent.depth, (int) p.kind);
    return true;
}

bool put_set(std::FILE* f, cudaGraphNode_t node) {
    cudaMemsetParams p{};
    if (cudaGraphMemsetNodeGetParams(node, &p) != cudaSuccess) return false;
    std::fprintf(f, " set %p value %u size %u width %zu height %zu pitch %zu", p.dst, p.value, p.elementSize, p.width,
                 p.height, p.pitch);
    return true;
}

bool put_host(std::FILE* f, cudaGraphNode_t node) {
    cudaHostNodeParams p{};
    if (cudaGraphHostNodeGetParams(node, &p) != cudaSuccess) return false;
    std::fprintf(f, " host %p user %p", (void*) p.fn, p.userData);
    return true;
}

// a node's kind and its parameters
bool put_node(std::FILE* f, cudaGraphNode_t node) {
    cudaGraphNodeType type{};
    if (cudaGraphNodeGetType(node, &type) != cudaSuccess) return false;
    switch (type) {
        case cudaGraphNodeTypeKernel: return put_kernel(f, node);
        case cudaGraphNodeTypeMemcpy: return put_copy(f, node);
        case cudaGraphNodeTypeMemset: return put_set(f, node);
        case cudaGraphNodeTypeHost: return put_host(f, node);
        default: std::fprintf(f, " type %d", (int) type); return true;
    }
}

// the indices of the nodes `node` follows
bool put_after(std::FILE* f, cudaGraphNode_t node, std::unordered_map<cudaGraphNode_t, size_t>& index) {
    size_t n = 0;
    if (cudaGraphNodeGetDependencies(node, nullptr, nullptr, &n) != cudaSuccess) return false;
    std::vector<cudaGraphNode_t> deps(n);
    if (n > 0 && cudaGraphNodeGetDependencies(node, deps.data(), nullptr, &n) != cudaSuccess) return false;
    std::fprintf(f, " after");
    for (cudaGraphNode_t d : deps) std::fprintf(f, " %zu", index[d]);
    return true;
}

}   // namespace

bool dump_graph(cudaGraph_t graph, const std::string& path, std::string& err) {
    size_t n = 0;
    if (cudaGraphGetNodes(graph, nullptr, &n) != cudaSuccess) {
        err = "graph dump: the graph's nodes could not be read";
        return false;
    }
    std::vector<cudaGraphNode_t> nodes(n);
    if (n > 0 && cudaGraphGetNodes(graph, nodes.data(), &n) != cudaSuccess) {
        err = "graph dump: the graph's nodes could not be read";
        return false;
    }
    std::unordered_map<cudaGraphNode_t, size_t> index;
    for (size_t i = 0; i < n; ++i) index[nodes[i]] = i;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        err = "graph dump: " + path + " could not be written";
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < n && ok; ++i) {
        std::fprintf(f, "%zu", i);
        ok = put_node(f, nodes[i]) && put_after(f, nodes[i], index);
        std::fputc('\n', f);
    }
    (void) cudaGetLastError();   // (cudaFuncGetParamInfo's call past each kernel's last argument, a query refused)
    if (std::fclose(f) != 0) ok = false;
    if (!ok) err = "graph dump: " + path + " is incomplete";
    return ok;
}

void dump_graph_if_asked(cudaGraph_t graph, const std::string& name) {
    const char* dir = std::getenv("LAMINA_GRAPH_DUMP");
    if (dir == nullptr || *dir == '\0') return;
    std::string err;
    if (!dump_graph(graph, std::string(dir) + "/" + name + ".txt", err))
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
}

}   // namespace lamina::core
