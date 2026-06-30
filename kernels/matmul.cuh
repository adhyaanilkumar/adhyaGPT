#pragma once

#include "tensor.cuh"

namespace adhya {

// Naive matmul: one thread per output element. Computes C[MxN] = A[MxK] * B[KxN]
// (row-major, contiguous). Accumulates with __fmaf_rn so each multiply-add is a
// single fused rounding step rather than separate multiply + add roundings.
__global__ void matmul_naive_kernel(const float* A, const float* B, float* C,
                                    int M, int N, int K);

// Host launcher. Pulls FP32 device pointers from the tensors and launches the
// kernel. A, B, C must be FP32 GPU tensors shaped MxK, KxN, MxN respectively.
void matmul_naive(const Tensor& A, const Tensor& B, Tensor& C,
                  int M, int N, int K);

}  // namespace adhya
