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

// Global-memory-coalesced matmul: same output as the naive kernel, but threads
// are mapped so consecutive lanes in a warp cover consecutive output columns.
// This turns the strided (effectively column-major) B reads and C writes of the
// naive kernel into aligned, coalesced row-major accesses. Same shapes as above.
__global__ void matmul_coalesced_kernel(const float* A, const float* B,
                                        float* C, int M, int N, int K);

void matmul_coalesced(const Tensor& A, const Tensor& B, Tensor& C,
                      int M, int N, int K);

// Shared-memory-tiled matmul: each block computes one 32x32 tile of C. The
// block slides a 32x32 tile of A along the K dimension (and the matching tile
// of B down its rows), staging both in shared memory so each global element is
// loaded once per block instead of once per thread. Same shapes as above;
// dimensions need not be multiples of 32 (out-of-range tile slots load as 0).
__global__ void matmul_shared_kernel(const float* A, const float* B, float* C,
                                     int M, int N, int K);

void matmul_shared(const Tensor& A, const Tensor& B, Tensor& C,
                   int M, int N, int K);

// 1D-blocktiled matmul: each block computes a 64x64 tile of C in shared
// memory chunks of depth 8, and each thread computes a column strip of 8
// output elements held in registers. Raises arithmetic intensity over the
// shared kernel: each Bs value is read once per 8 FMAs instead of once per
// FMA. Same shapes as above; dimensions need not be multiples of the tile.
__global__ void matmul_blocktile_1d_kernel(const float* A, const float* B,
                                           float* C, int M, int N, int K);

void matmul_blocktile_1d(const Tensor& A, const Tensor& B, Tensor& C,
                         int M, int N, int K);

// 2D-blocktiled matmul: each block computes a 128x128 tile of C in shared
// memory chunks of depth 8, and each thread computes an 8x8 sub-tile of
// results as a register outer product. Raises arithmetic intensity again:
// 16 shared loads feed 64 FMAs per dotIdx step. Same shapes as above;
// dimensions need not be multiples of the tile.
__global__ void matmul_blocktile_2d_kernel(const float* A, const float* B,
                                           float* C, int M, int N, int K);

void matmul_blocktile_2d(const Tensor& A, const Tensor& B, Tensor& C,
                         int M, int N, int K);

// Vectorized matmul: 2D blocktiling with float4 global loads/stores and the
// A tile transposed in shared memory for contiguous inner-loop reads.
// Requires N and K to be multiples of 4 (16-byte row alignment); the host
// launcher falls back to matmul_blocktile_2d for shapes that don't qualify.
__global__ void matmul_vectorized_kernel(const float* A, const float* B,
                                         float* C, int M, int N, int K);

void matmul_vectorized(const Tensor& A, const Tensor& B, Tensor& C,
                       int M, int N, int K);

}  // namespace adhya
