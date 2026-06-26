#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <ostream>
#include <vector>

namespace adhya {

enum class DType {
    FP32,
    TF32,
    FP16,
    BF16,
    INT8, //Used for quantization
    INT4 //Used for quantization
};

enum class Device {
    CPU,
    GPU
};

const char* to_string(DType dtype);
const char* to_string(Device device);

// Size of a single element in bits. INT4 is sub-byte (4 bits).
std::size_t dtype_bits(DType dtype);

// Total storage in bytes for `numel` elements of `dtype`. INT4 is packed two
// per byte and rounds up on odd counts.
std::size_t dtype_storage_bytes(DType dtype, std::int64_t numel);

class Tensor {
public:
    Tensor() = default;
    Tensor(std::vector<std::int64_t> shape, DType dtype, Device device);
    Tensor(std::initializer_list<std::int64_t> shape, DType dtype, Device device);

    ~Tensor();

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    // Returns a new tensor on the target device, copying data. If the target
    // device equals the current device, the result is a deep copy.
    Tensor to(Device target) const;

    // In-place move to target device. No-op if already on target.
    void to_(Device target);

    const std::vector<std::int64_t>& shape() const { return shape_; }
    const std::vector<std::int64_t>& stride() const { return stride_; }
    DType dtype() const { return dtype_; }
    Device device() const { return device_; }
    std::int64_t offset() const { return offset_; }
    std::int64_t numel() const { return numel_; }
    std::size_t nbytes() const { return dtype_storage_bytes(dtype_, numel_); }

    // Raw pointer to the start of the allocation. Add `offset()` elements (not
    // bytes) to reach the logical start when slicing views.
    void* data() { return data_; }
    const void* data() const { return data_; }

    // Typed pointer to the logical start (allocation base + offset elements).
    // The caller is responsible for matching T to dtype_. INT4 has no native
    // C++ type — access the raw packed bytes via data() instead.
    template <typename T>
    T* data_as() {
        return reinterpret_cast<T*>(static_cast<char*>(data_) +
                                    offset_ * (dtype_bits(dtype_) / 8));
    }
    template <typename T>
    const T* data_as() const {
        return reinterpret_cast<const T*>(static_cast<const char*>(data_) +
                                          offset_ * (dtype_bits(dtype_) / 8));
    }

    // Set a slicing offset (in elements) into the underlying allocation. Does
    // not reallocate.
    void set_offset(std::int64_t offset) { offset_ = offset; }

private:
    std::vector<std::int64_t> shape_;
    std::vector<std::int64_t> stride_;
    DType dtype_{DType::FP32};
    Device device_{Device::CPU};
    std::int64_t offset_{0};
    std::int64_t numel_{0};
    void* data_{nullptr};

    void compute_contiguous_stride();
    void allocate();
    void free();
};

std::ostream& operator<<(std::ostream& os, const Tensor& t);

}  // namespace adhya
