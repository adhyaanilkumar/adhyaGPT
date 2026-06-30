#include "tensor.cuh"
#include "matmul.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

using namespace adhya;

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t e = (expr);                                                \
        if (e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                         cudaGetErrorString(e), __FILE__, __LINE__);           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// Fill a CPU FP32 tensor with uniform random values in [-1, 1]. Seeded so runs
// are reproducible across the benchmark.
static void fill_random(Tensor& t) {
    static std::mt19937 gen(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float* p = t.data_as<float>();
    for (std::int64_t i = 0; i < t.numel(); ++i) p[i] = dist(gen);
}

// Double-precision reference matmul on the GPU. Reads the same FP32 inputs but
// accumulates in double, giving a high-precision ground truth for max-abs-error.
__global__ void matmul_ref_double_kernel(const float* A, const float* B,
                                         double* C, int M, int N, int K) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < M && y < N) {
        double sum = 0.0;
        for (int i = 0; i < K; ++i)
            sum += static_cast<double>(A[x * K + i]) *
                   static_cast<double>(B[i * N + y]);
        C[x * N + y] = sum;
    }
}

struct Size {
    const char* name;
    int M, N, K;
};

int main() {
    int dev = 0;
    cudaError_t e = cudaGetDeviceCount(&dev);
    if (e != cudaSuccess || dev == 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 2;
    }

    // GPT-2 matmul shapes, as M x N x K (A is MxK, B is KxN, C is MxN).
    Size sizes[] = {
        {"qkv",      1024, 2304,  768},
        {"attn_out", 1024, 768,   768},
        {"mlp_fc",   1024, 3072,  768},
        {"mlp_proj", 1024, 768,   3072},
        {"lm_head",  1024, 50257, 768},
    };

    std::ofstream csv("kernel_tests/matmul_results.csv");
    csv << "name,M,N,K,ms,tflops,max_abs_err\n";

    const int warmup = 2, iters = 10;

    for (const auto& s : sizes) {
        Tensor hA({s.M, s.K}, DType::FP32, Device::CPU);
        Tensor hB({s.K, s.N}, DType::FP32, Device::CPU);
        fill_random(hA);
        fill_random(hB);
        Tensor A = hA.to(Device::GPU);
        Tensor B = hB.to(Device::GPU);
        Tensor C({s.M, s.N}, DType::FP32, Device::GPU);

        for (int w = 0; w < warmup; ++w) matmul_naive(A, B, C, s.M, s.N, s.K);
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int it = 0; it < iters; ++it) matmul_naive(A, B, C, s.M, s.N, s.K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms_total = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
        float ms = ms_total / iters;
        double flops = 2.0 * s.M * s.N * s.K;
        double tflops = flops / (ms / 1e3) / 1e12;

        // Precision: compare FP32 result against the double-precision reference.
        std::size_t out_elems = static_cast<std::size_t>(s.M) * s.N;
        double* dref = nullptr;
        CUDA_CHECK(cudaMalloc(&dref, out_elems * sizeof(double)));
        dim3 th(16, 16);
        dim3 bl((s.M + th.x - 1) / th.x, (s.N + th.y - 1) / th.y);
        matmul_ref_double_kernel<<<bl, th>>>(A.data_as<float>(),
                                             B.data_as<float>(), dref,
                                             s.M, s.N, s.K);
        CUDA_CHECK(cudaDeviceSynchronize());

        Tensor hC = C.to(Device::CPU);
        std::vector<double> ref(out_elems);
        CUDA_CHECK(cudaMemcpy(ref.data(), dref, out_elems * sizeof(double),
                              cudaMemcpyDeviceToHost));
        const float* cp = hC.data_as<float>();
        double max_err = 0.0;
        for (std::size_t i = 0; i < out_elems; ++i) {
            double err = std::fabs(static_cast<double>(cp[i]) - ref[i]);
            if (err > max_err) max_err = err;
        }
        cudaFree(dref);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        std::printf("%-9s M=%-5d N=%-6d K=%-5d  %9.3f ms  %7.3f TFLOP/s  "
                    "max_abs_err=%.3e\n",
                    s.name, s.M, s.N, s.K, ms, tflops, max_err);
        csv << s.name << "," << s.M << "," << s.N << "," << s.K << "," << ms
            << "," << tflops << "," << max_err << "\n";
    }

    csv.close();
    std::printf("\nWrote kernel_tests/matmul_results.csv\n");
    return 0;
}
