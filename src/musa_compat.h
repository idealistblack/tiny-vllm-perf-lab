#pragma once

// CUDA-to-HIP compatibility header for tiny-vllm
// Keeps CUDA spellings in source and aliases them to HIP on AMD GPUs

#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>

// bfloat16 type mappings
#define __mt_bfloat16 __hip_bfloat16
#define mt_bfloat16   __hip_bfloat16

// CUDA runtime -> HIP runtime
#define musaMalloc              hipMalloc
#define musaFree                hipFree
#define musaMemcpy              hipMemcpy
#define musaMemcpyHostToDevice  hipMemcpyHostToDevice
#define musaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define musaMemcpyDeviceToHost  hipMemcpyDeviceToHost
#define musaGetLastError        hipGetLastError
#define musaDeviceSynchronize   hipDeviceSynchronize
#define musaGetDeviceCount      hipGetDeviceCount
#define musaGetDeviceProperties hipGetDeviceProperties
#define musaMemGetInfo          hipMemGetInfo
#define musaDeviceProp          hipDeviceProp_t
#define musaError               hipError_t
#define musaError_t             hipError_t
#define musaSuccess             hipSuccess

// cuBLAS -> hipBLAS
#define mublasHandle_t          hipblasHandle_t
#define mublasStatus_t          hipblasStatus_t
#define mublasCreate            hipblasCreate
#define mublasDestroy           hipblasDestroy
#define mublasGemmEx            hipblasGemmEx
#define MUBLAS_STATUS_SUCCESS   HIPBLAS_STATUS_SUCCESS
#define MUBLAS_OP_N             HIPBLAS_OP_N
#define MUBLAS_OP_T             HIPBLAS_OP_T
#define MUBLAS_COMPUTE_32F      HIPBLAS_COMPUTE_32F
#define MUBLAS_GEMM_DEFAULT     HIPBLAS_GEMM_DEFAULT

// Data types for GEMM
#define MUSA_R_16BF             HIP_R_16BF

// Warp shuffle mask for HIP (64-bit required)
// HIP requires 64-bit masks for __shfl_* functions
#define WARP_FULL_MASK 0xffffffffffffffffULL

#else

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mublas.h>

// On CUDA, use the standard 32-bit mask
#define WARP_FULL_MASK 0xffffffff

#endif
