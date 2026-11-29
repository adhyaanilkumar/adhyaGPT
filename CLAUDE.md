# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

adhyaGPT is a from-scratch implementation of the GPT-2 architecture written directly in CUDA kernels. The core `Tensor` type (host/device memory, dtype handling, transfers) exists, and a ladder of increasingly optimized FP32 matmul kernels is built on top of it, following Simon Boehm's CUDA matmul optimization progression. Future work adds the remaining neural-network ops as CUDA kernels.

## Build & Test

Builds are driven by Windows batch scripts, not a cross-platform build system. They hardcode toolchain paths: each calls `vcvars64.bat` (Visual Studio 18 / VC) to set up the MSVC environment, then invokes `nvcc` (CUDA v13.3) with `-std=c++17 -O2 -arch=sm_89 -Iinclude -Ikernels` (`sm_89` targets Ada/RTX 40-series; change `-arch` for other GPUs).

```bat
tests\build_test_tensor.bat          :: builds tests\test_tensor.exe
kernel_tests\build_test_matmul.bat   :: builds kernel_tests\test_matmul.exe
```

Run the binaries directly after building. Both are single-binary smoke-test harnesses, not unit-test frameworks; they exit non-zero on failure or `2` if no CUDA device is present.

### Matmul benchmark workflow

```bat
kernel_tests\build_test_matmul.bat
kernel_tests\test_matmul.exe                 :: benches all kernels, writes kernel_tests\matmul_results.csv
python kernel_tests\bench_matmul_torch.py    :: benches PyTorch FP32 (TF32 off), prints %-of-torch per kernel
```

`test_matmul.exe` validates every kernel against a double-precision GPU reference (max-abs-error column) and benchmarks it on one compute-bound square size (`sq4096`, run first) plus the GPT-2 forward-pass shapes (qkv, attn_out, mlp_fc, mlp_proj, lm_head). `bench_matmul_torch.py` discovers the kernel list from the CSV, so new kernels appear in the comparison automatically.

**Benchmarking methodology — do not skip these:**

- Both benchmarks start with a ~10 s burn-in (sustained large matmuls) because laptop GPUs take that long to reach sustained boost clocks; without it the first-measured sizes read 2-3x low and cross-process comparisons are meaningless.
- Each measurement is preceded by a sustained (wall-clock, not fixed-count) warmup.
- Set the Windows power mode to Best Performance before benchmarking; on Balanced, clocks sag between short kernel launches. Results still jitter a few percent run-to-run from thermals (the dev GPU is an RTX 4060 Laptop, ~100 W / 85 C sustained).
- A single kernel launch must stay under ~2 s or the Windows TDR watchdog resets the driver. This is why naive/FP64-heavy work at large sizes must be avoided or chunked.

## Architecture

- `include/tensor.cuh` / `src/tensor.cu` — the `adhya::Tensor` class and supporting types.
- `kernels/matmul.cuh` / `kernels/matmul.cu` — matmul kernels and their host launchers.
- `kernel_tests/` — matmul benchmark harness, PyTorch comparison script, results CSV.

Everything lives in `namespace adhya`.

### Matmul kernels

Each kernel has a `__global__` kernel plus a host launcher taking `(const Tensor& A, const Tensor& B, Tensor& C, int M, int N, int K)` for row-major FP32 `C[MxN] = A[MxK] * B[KxN]`. In benchmark order, with sq4096 throughput on the dev GPU:

| kernel | idea | TFLOP/s |
|---|---|---|
| `matmul_naive` | one thread per output element | 0.22 |
| `matmul_coalesced` | linear thread ids so warps read/write consecutive columns | 0.92 |
| `matmul_shared` | 32x32 shared-memory tiling | 1.09 |
| `matmul_blocktile_1d` | 64x64 tile, each thread computes 8 results (`tile1d` namespace) | 2.13 |
| `matmul_blocktile_2d` | 128x128 tile, 8x8 register outer product per thread (`tile2d`) | 4.93 |
| `matmul_vectorized` | tile2d + float4 loads/stores, As transposed in smem (`vec4`) | 5.94 |

Conventions the kernels share:

- Grid mapping: `blockIdx.x` covers M (rows), `blockIdx.y` covers N (cols).
- Per-kernel tile constants live in a small namespace (`tile1d`, `tile2d`, `vec4`) since the names (BM/BN/BK/TM/TN) repeat with different values.
- Accumulate with `__fmaf_rn`. All kernels sum k in ascending order, so every kernel produces bit-identical output for a given input.
- Bounds handling everywhere via zero-fill on shared-memory loads plus guarded stores — lm_head's N=50257 is not a multiple of any tile size. `matmul_vectorized` additionally requires `N % 4 == 0 && K % 4 == 0` (16-byte row alignment for float4); its launcher falls back to `matmul_blocktile_2d` otherwise, which is what lm_head actually runs.

To add a kernel: implement kernel + launcher in `kernels/matmul.cu`, declare both in `kernels/matmul.cuh`, and register the launcher in the `kernels[]` table in `kernel_tests/test_matmul.cu`. The harness handles validation, timing, and the CSV automatically.

### Tensor design points

- **Dtype is metadata-only storage sizing.** `DType` (FP32/TF32/FP16/BF16/INT8/INT4) drives `dtype_storage_bytes`. TF32 is stored as 32 bits (it's a math mode, not a storage format). INT4 is sub-byte: packed two-per-byte, byte counts round up on odd element counts. INT4 has no native C++ type, so `data_as<T>()` cannot be used for it — access raw packed bytes via `data()`.
- **Ownership is move-only.** Copy constructor/assignment are deleted; the class owns its allocation and frees it in the destructor. Pass tensors by reference or `std::move`. `cudaFree` errors are swallowed in the destructor to preserve `noexcept`.
- **Device transfers.** `to(Device)` returns a new tensor (deep copy if same device; CPU<->GPU via `cudaMemcpy`). `to_(Device)` moves in place. Allocation routes to `std::malloc` (CPU) or `cudaMalloc` (GPU).
- **Strides are contiguous, row-major.** Computed in `compute_contiguous_stride()`. There is no non-contiguous/broadcast support yet.
- **Offset-based views.** `set_offset(n)` / `offset()` shift the logical start by `n` *elements* (not bytes); `data_as<T>()` already applies the offset. `to()` preserves offset and stride but copies the full allocation.
- **CUDA error handling.** Use the `ADHYA_CUDA_CHECK(expr)` macro (defined in `src/tensor.cu`) to wrap CUDA calls — it throws `std::runtime_error` with file/line on failure. The test harnesses use their own `CUDA_CHECK` that prints and exits.

When adding kernels, get a typed device pointer with `tensor.data_as<float>()` (or the matching type) and launch as in the existing launchers in `kernels/matmul.cu`.
