#include "tensor.cuh"

#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace adhya {

namespace {

#define ADHYA_CUDA_CHECK(expr)                                              \
    do {                                                                    \
        cudaError_t _err = (expr);                                          \
        if (_err != cudaSuccess) {                                          \
            std::ostringstream _oss;                                        \
            _oss << "CUDA error at " << __FILE__ << ":" << __LINE__         \
                 << " in " #expr ": " << cudaGetErrorString(_err);          \
            throw std::runtime_error(_oss.str());                           \
        }                                                                   \
    } while (0)

}  // namespace

const char* to_string(DType dtype) {
    switch (dtype) {
        case DType::FP32: return "FP32";
        case DType::TF32: return "TF32";
        case DType::FP16: return "FP16";
        case DType::BF16: return "BF16";
        case DType::INT8: return "INT8";
        case DType::INT4: return "INT4";
    }
    return "UNKNOWN";
}

const char* to_string(Device device) {
    switch (device) {
        case Device::CPU: return "CPU";
        case Device::GPU: return "GPU";
    }
    return "UNKNOWN";
}

std::size_t dtype_bits(DType dtype) {
    switch (dtype) {
        case DType::FP32: return 32;
        case DType::TF32: return 32;  // stored as FP32; TF32 is a math mode
        case DType::FP16: return 16;
        case DType::BF16: return 16;
        case DType::INT8: return 8;
        case DType::INT4: return 4;
    }
    return 0;
}

std::size_t dtype_storage_bytes(DType dtype, std::int64_t numel) {
    if (numel <= 0) return 0;
    const std::size_t bits = dtype_bits(dtype);
    const std::size_t total_bits = bits * static_cast<std::size_t>(numel);
    return (total_bits + 7) / 8;
}

Tensor::Tensor(std::vector<std::int64_t> shape, DType dtype, Device device)
    : shape_(std::move(shape)), dtype_(dtype), device_(device) {
    numel_ = 1;
    for (auto d : shape_) {
        if (d < 0) {
            throw std::invalid_argument("Tensor shape dimensions must be non-negative");
        }
        numel_ *= d;
    }
    compute_contiguous_stride();
    allocate();
}

Tensor::Tensor(std::initializer_list<std::int64_t> shape, DType dtype, Device device)
    : Tensor(std::vector<std::int64_t>(shape), dtype, device) {}

Tensor::~Tensor() {
    free();
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)),
      stride_(std::move(other.stride_)),
      dtype_(other.dtype_),
      device_(other.device_),
      offset_(other.offset_),
      numel_(other.numel_),
      data_(other.data_) {
    other.data_ = nullptr;
    other.numel_ = 0;
    other.offset_ = 0;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this == &other) return *this;
    free();
    shape_ = std::move(other.shape_);
    stride_ = std::move(other.stride_);
    dtype_ = other.dtype_;
    device_ = other.device_;
    offset_ = other.offset_;
    numel_ = other.numel_;
    data_ = other.data_;
    other.data_ = nullptr;
    other.numel_ = 0;
    other.offset_ = 0;
    return *this;
}

void Tensor::compute_contiguous_stride() {
    stride_.assign(shape_.size(), 1);
    if (shape_.empty()) return;
    for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(shape_.size()) - 2; i >= 0; --i) {
        stride_[i] = stride_[i + 1] * shape_[i + 1];
    }
}

void Tensor::allocate() {
    const std::size_t bytes = nbytes();
    if (bytes == 0) {
        data_ = nullptr;
        return;
    }
    if (device_ == Device::CPU) {
        data_ = std::malloc(bytes);
        if (!data_) {
            throw std::bad_alloc();
        }
    } else {
        ADHYA_CUDA_CHECK(cudaMalloc(&data_, bytes));
    }
}

void Tensor::free() {
    if (!data_) return;
    if (device_ == Device::CPU) {
        std::free(data_);
    } else {
        // Best-effort free in destructor path: swallow error to keep noexcept
        // semantics. A failure here typically means the CUDA context is
        // already torn down.
        cudaFree(data_);
    }
    data_ = nullptr;
}

Tensor Tensor::to(Device target) const {
    Tensor out(shape_, dtype_, target);
    out.offset_ = offset_;
    out.stride_ = stride_;

    const std::size_t bytes = nbytes();
    if (bytes == 0 || data_ == nullptr) return out;

    cudaMemcpyKind kind;
    if (device_ == Device::CPU && target == Device::CPU) {
        std::memcpy(out.data_, data_, bytes);
        return out;
    } else if (device_ == Device::CPU && target == Device::GPU) {
        kind = cudaMemcpyHostToDevice;
    } else if (device_ == Device::GPU && target == Device::CPU) {
        kind = cudaMemcpyDeviceToHost;
    } else {
        kind = cudaMemcpyDeviceToDevice;
    }
    ADHYA_CUDA_CHECK(cudaMemcpy(out.data_, data_, bytes, kind));
    return out;
}

void Tensor::to_(Device target) {
    if (target == device_) return;
    Tensor moved = to(target);
    *this = std::move(moved);
}

std::ostream& operator<<(std::ostream& os, const Tensor& t) {
    os << "Tensor(shape=[";
    for (std::size_t i = 0; i < t.shape().size(); ++i) {
        os << t.shape()[i] << (i + 1 < t.shape().size() ? ", " : "");
    }
    os << "], stride=[";
    for (std::size_t i = 0; i < t.stride().size(); ++i) {
        os << t.stride()[i] << (i + 1 < t.stride().size() ? ", " : "");
    }
    os << "], dtype=" << to_string(t.dtype())
       << ", device=" << to_string(t.device())
       << ", offset=" << t.offset()
       << ", numel=" << t.numel()
       << ", nbytes=" << t.nbytes() << ")";
    return os;
}

}  // namespace adhya
