#include "matmul.cuh"

#include <cuda_runtime.h>

namespace adhya {

__global__ void matmul_naive_kernel(const float* A, const float* B, float* C,
                                    int M, int N, int K) {
    // x indexes rows of A / C (0..M), y indexes cols of B / C (0..N).
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < M && y < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            // C[x,y] += A[x,i] * B[i,y], fused into one rounding step.
            sum = __fmaf_rn(A[x * K + i], B[i * N + y], sum);
        }
        C[x * N + y] = sum;
    }
}

void matmul_naive(const Tensor& A, const Tensor& B, Tensor& C,
                  int M, int N, int K) {
    dim3 threads(16, 16);
    dim3 blocks((M + threads.x - 1) / threads.x,
                (N + threads.y - 1) / threads.y);
    matmul_naive_kernel<<<blocks, threads>>>(
        A.data_as<float>(), B.data_as<float>(), C.data_as<float>(), M, N, K);
}

// Tile width for the coalesced kernel. The block is a 1-D group of
// BLOCKSIZE*BLOCKSIZE threads; with BLOCKSIZE == 32 a warp spans exactly one row
// of the tile, so its 32 lanes hit 32 consecutive columns.
static constexpr int BLOCKSIZE = 32;

__global__ void matmul_coalesced_kernel(const float* A, const float* B,
                                        float* C, int M, int N, int K) {
    // Both indices come from the linear threadIdx.x. The row is constant across
    // a group of BLOCKSIZE consecutive threads while the column advances by one
    // per thread, so consecutive lanes in a warp address consecutive columns.
    // The result: B[i*N+y] reads and C[x*N+y] writes collapse into a single
    // 128-byte coalesced transaction per warp, and A[x*K+i] is a broadcast read.
    int x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);  // row of A / C
    int y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);  // col of B / C
    if (x < M && y < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            sum = __fmaf_rn(A[x * K + i], B[i * N + y], sum);
        }
        C[x * N + y] = sum;
    }
}

void matmul_coalesced(const Tensor& A, const Tensor& B, Tensor& C,
                      int M, int N, int K) {
    dim3 threads(BLOCKSIZE * BLOCKSIZE);
    dim3 blocks((M + BLOCKSIZE - 1) / BLOCKSIZE,
                (N + BLOCKSIZE - 1) / BLOCKSIZE);
    matmul_coalesced_kernel<<<blocks, threads>>>(
        A.data_as<float>(), B.data_as<float>(), C.data_as<float>(), M, N, K);
}

}  // namespace adhya
