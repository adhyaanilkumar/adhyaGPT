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

}  // namespace adhya
