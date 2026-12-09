// cublasLt.h - the names of cuBLASLt that llama.cpp's ggml-cuda headers mention (common.cuh: a context's handle, made
// on demand), for a CUDA toolkit installed without cuBLAS, as cublas_v2.h beside it.  Declarations alone.
#pragma once

#include "cublas_v2.h"

struct cublasLtContext;
typedef struct cublasLtContext* cublasLtHandle_t;

#ifdef __cplusplus
extern "C" {
#endif
cublasStatus_t cublasLtCreate(cublasLtHandle_t* handle);
cublasStatus_t cublasLtDestroy(cublasLtHandle_t handle);
#ifdef __cplusplus
}
#endif
