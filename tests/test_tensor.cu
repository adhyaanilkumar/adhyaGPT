#include "tensor.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

using namespace adhya;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::cerr << "FAIL: " << msg << " (line " << __LINE__ << ")\n"; \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

__global__ void scale_kernel(float* x, float k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * k;
}

static void test_metadata() {
    Tensor t({2, 3, 4}, DType::FP32, Device::CPU);
    CHECK(t.shape().size() == 3, "rank");
    CHECK(t.shape()[0] == 2 && t.shape()[1] == 3 && t.shape()[2] == 4, "shape");
    CHECK(t.stride()[0] == 12 && t.stride()[1] == 4 && t.stride()[2] == 1, "stride");
    CHECK(t.numel() == 24, "numel");
    CHECK(t.nbytes() == 24 * 4, "nbytes FP32");
    CHECK(t.dtype() == DType::FP32, "dtype");
    CHECK(t.device() == Device::CPU, "device");
    CHECK(t.offset() == 0, "offset");
    std::cout << "[ok] metadata: " << t << "\n";
}

static void test_dtype_sizes() {
    CHECK(Tensor({10}, DType::FP32, Device::CPU).nbytes() == 40, "FP32 bytes");
    CHECK(Tensor({10}, DType::TF32, Device::CPU).nbytes() == 40, "TF32 bytes");
    CHECK(Tensor({10}, DType::FP16, Device::CPU).nbytes() == 20, "FP16 bytes");
    CHECK(Tensor({10}, DType::BF16, Device::CPU).nbytes() == 20, "BF16 bytes");
    CHECK(Tensor({10}, DType::INT8, Device::CPU).nbytes() == 10, "INT8 bytes");
    CHECK(Tensor({10}, DType::INT4, Device::CPU).nbytes() == 5, "INT4 bytes (10*4 bits = 40 bits = 5 bytes)");
    CHECK(Tensor({7}, DType::INT4, Device::CPU).nbytes() == 4, "INT4 odd count rounds up");
    std::cout << "[ok] dtype sizes\n";
}

static void test_cpu_to_gpu_roundtrip() {
    const int N = 256;
    Tensor host({N}, DType::FP32, Device::CPU);
    float* hp = host.data_as<float>();
    for (int i = 0; i < N; ++i) hp[i] = static_cast<float>(i);

    Tensor dev = host.to(Device::GPU);
    CHECK(dev.device() == Device::GPU, "moved to GPU");
    CHECK(dev.numel() == N, "numel preserved");

    Tensor back = dev.to(Device::CPU);
    float* bp = back.data_as<float>();
    for (int i = 0; i < N; ++i) {
        CHECK(bp[i] == static_cast<float>(i), "roundtrip value");
    }
    std::cout << "[ok] CPU->GPU->CPU roundtrip\n";
}

static void test_kernel_launch() {
    const int N = 1024;
    Tensor host({N}, DType::FP32, Device::CPU);
    float* hp = host.data_as<float>();
    for (int i = 0; i < N; ++i) hp[i] = 1.0f;

    Tensor dev = host.to(Device::GPU);
    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    scale_kernel<<<blocks, threads>>>(dev.data_as<float>(), 3.5f, N);
    cudaError_t err = cudaDeviceSynchronize();
    CHECK(err == cudaSuccess, cudaGetErrorString(err));

    Tensor out = dev.to(Device::CPU);
    float* op = out.data_as<float>();
    for (int i = 0; i < N; ++i) {
        CHECK(op[i] == 3.5f, "kernel result");
    }
    std::cout << "[ok] kernel launch via Tensor::data_as<float>()\n";
}

static void test_in_place_move() {
    const int N = 64;
    Tensor t({N}, DType::FP32, Device::CPU);
    float* p = t.data_as<float>();
    for (int i = 0; i < N; ++i) p[i] = -static_cast<float>(i);

    t.to_(Device::GPU);
    CHECK(t.device() == Device::GPU, "in-place to GPU");

    t.to_(Device::CPU);
    CHECK(t.device() == Device::CPU, "in-place back to CPU");
    float* q = t.data_as<float>();
    for (int i = 0; i < N; ++i) {
        CHECK(q[i] == -static_cast<float>(i), "in-place values preserved");
    }
    std::cout << "[ok] in-place to_(Device)\n";
}

static void test_move_semantics() {
    Tensor a({100}, DType::FP16, Device::GPU);
    void* raw = a.data();
    CHECK(raw != nullptr, "alloc non-null");

    Tensor b = std::move(a);
    CHECK(b.data() == raw, "moved pointer");
    CHECK(a.data() == nullptr, "source nulled");
    CHECK(b.numel() == 100, "moved numel");

    Tensor c({1}, DType::INT8, Device::CPU);
    c = std::move(b);
    CHECK(c.data() == raw, "move-assigned pointer");
    CHECK(c.dtype() == DType::FP16, "move-assigned dtype");
    std::cout << "[ok] move semantics\n";
}

static void test_offset_view() {
    Tensor t({16}, DType::FP32, Device::CPU);
    float* p = t.data_as<float>();
    for (int i = 0; i < 16; ++i) p[i] = static_cast<float>(i);
    t.set_offset(4);
    float* v = t.data_as<float>();
    CHECK(v[0] == 4.0f, "offset shifts pointer");
    CHECK(v[3] == 7.0f, "offset elem 3");
    std::cout << "[ok] offset view\n";
}

int main() {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count == 0) {
        std::cerr << "No CUDA device available: "
                  << (err != cudaSuccess ? cudaGetErrorString(err) : "0 devices")
                  << "\n";
        return 2;
    }
    std::cout << "CUDA devices: " << dev_count << "\n";

    test_metadata();
    test_dtype_sizes();
    test_cpu_to_gpu_roundtrip();
    test_kernel_launch();
    test_in_place_move();
    test_move_semantics();
    test_offset_view();

    std::cout << "\nAll tensor smoke tests passed.\n";
    return 0;
}
