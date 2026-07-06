#include "tensor.cuh"
#include "matmul.cuh"

#include <cuda_runtime.h>

#include <chrono>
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

// A kernel under test: a label for the CSV and the host launcher to invoke.
struct Kernel {
    const char* name;
    void (*launch)(const Tensor&, const Tensor&, Tensor&, int, int, int);
};

// Sustained warmup: launch the kernel back-to-back for at least `ms` wall-clock
// milliseconds so the GPU climbs from its idle power state to sustained boost
// clocks before timing. A fixed iteration count is not enough — short kernels
// finish while the GPU is still ramping, which understates their throughput.
static void warmup_sustained(const Kernel& k, const Tensor& A, const Tensor& B,
                             Tensor& C, int M, int N, int K, double ms) {
    auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
        for (int i = 0; i < 8; ++i) k.launch(A, B, C, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        elapsed = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
    } while (elapsed < ms);
}

// Burn-in: sustained large matmuls pull the GPU from idle to its sustained
// boost clocks before anything is timed. The per-size warmups alone are too
// short to climb the full ramp, which skews the first-measured sizes low and
// makes results incomparable with the separately-run PyTorch benchmark
// (which does the same burn-in).
static void burn_in(double ms) {
    const int n = 4096;
    Tensor hA({n, n}, DType::FP32, Device::CPU);
    Tensor hB({n, n}, DType::FP32, Device::CPU);
    fill_random(hA);
    fill_random(hB);
    Tensor A = hA.to(Device::GPU);
    Tensor B = hB.to(Device::GPU);
    Tensor C({n, n}, DType::FP32, Device::GPU);
    auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
        matmul_blocktile_2d(A, B, C, n, n, n);
        CUDA_CHECK(cudaDeviceSynchronize());
        elapsed = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
    } while (elapsed < ms);
}

int main() {
    int dev = 0;
    cudaError_t e = cudaGetDeviceCount(&dev);
    if (e != cudaSuccess || dev == 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 2;
    }

    std::printf("Burn-in (10 s)...\n");
    burn_in(10000.0);

    // Benchmark shapes, as M x N x K (A is MxK, B is KxN, C is MxN).
    // The large square size runs first: it is compute-bound, comparable to
    // published kernel benchmarks (Boehm, cuBLAS), and long-running enough to
    // hold the GPU at sustained clocks. The GPT-2 shapes are the regression
    // suite for what the model will actually execute.
    Size sizes[] = {
        {"sq4096",   4096, 4096,  4096},
        {"qkv",      1024, 2304,  768},
        {"attn_out", 1024, 768,   768},
        {"mlp_fc",   1024, 3072,  768},
        {"mlp_proj", 1024, 768,   3072},
        {"lm_head",  1024, 50257, 768},
    };

    // Opening with truncation discards any previous results file.
    std::ofstream csv("kernel_tests/matmul_results.csv");
    csv << "kernel,name,M,N,K,ms,tflops,max_abs_err\n";

    const Kernel kernels[] = {
        {"naive",     matmul_naive},
        {"coalesced", matmul_coalesced},
        {"shared",    matmul_shared},
        {"tile1d",    matmul_blocktile_1d},
        {"tile2d",    matmul_blocktile_2d},
        {"vec4",      matmul_vectorized},
    };

    const double warmup_ms = 500.0;
    const int iters = 10;

    for (const auto& s : sizes) {
        Tensor hA({s.M, s.K}, DType::FP32, Device::CPU);
        Tensor hB({s.K, s.N}, DType::FP32, Device::CPU);
        fill_random(hA);
        fill_random(hB);
        Tensor A = hA.to(Device::GPU);
        Tensor B = hB.to(Device::GPU);
        Tensor C({s.M, s.N}, DType::FP32, Device::GPU);

        // Double-precision reference, computed once and shared by every kernel
        // for this size as the ground truth for max-abs-error.
        std::size_t out_elems = static_cast<std::size_t>(s.M) * s.N;
        double* dref = nullptr;
        CUDA_CHECK(cudaMalloc(&dref, out_elems * sizeof(double)));
        dim3 th(16, 16);
        dim3 bl((s.M + th.x - 1) / th.x, (s.N + th.y - 1) / th.y);
        matmul_ref_double_kernel<<<bl, th>>>(A.data_as<float>(),
                                             B.data_as<float>(), dref,
                                             s.M, s.N, s.K);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> ref(out_elems);
        CUDA_CHECK(cudaMemcpy(ref.data(), dref, out_elems * sizeof(double),
                              cudaMemcpyDeviceToHost));
        cudaFree(dref);

        for (const auto& k : kernels) {
            warmup_sustained(k, A, B, C, s.M, s.N, s.K, warmup_ms);

            cudaEvent_t start, stop;
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));
            CUDA_CHECK(cudaEventRecord(start));
            for (int it = 0; it < iters; ++it)
                k.launch(A, B, C, s.M, s.N, s.K);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms_total = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
            float ms = ms_total / iters;
            double flops = 2.0 * s.M * s.N * s.K;
            double tflops = flops / (ms / 1e3) / 1e12;

            // Precision: compare FP32 result against the double reference.
            Tensor hC = C.to(Device::CPU);
            const float* cp = hC.data_as<float>();
            double max_err = 0.0;
            for (std::size_t i = 0; i < out_elems; ++i) {
                double err = std::fabs(static_cast<double>(cp[i]) - ref[i]);
                if (err > max_err) max_err = err;
            }
            cudaEventDestroy(start);
            cudaEventDestroy(stop);

            std::printf("%-9s %-9s M=%-5d N=%-6d K=%-5d  %9.3f ms  "
                        "%7.3f TFLOP/s  max_abs_err=%.3e\n",
                        k.name, s.name, s.M, s.N, s.K, ms, tflops, max_err);
            csv << k.name << "," << s.name << "," << s.M << "," << s.N << ","
                << s.K << "," << ms << "," << tflops << "," << max_err << "\n";
        }
    }

    csv.close();
    std::printf("\nWrote kernel_tests/matmul_results.csv\n");
    return 0;
}
