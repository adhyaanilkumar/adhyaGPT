"""Benchmark PyTorch's FP32 matmul (TF32 disabled) on the GPT-2 matmul shapes,
then compare against this project's CUDA kernels (naive and coalesced).

Run the C++ benchmark first so kernel_tests/matmul_results.csv exists:
    kernel_tests\\build_test_matmul.bat
    kernel_tests\\test_matmul.exe
    python kernel_tests\\bench_matmul_torch.py

Reports, per size: torch TFLOP/s, each kernel's TFLOP/s and % of torch speed,
the coalesced-over-naive speedup, and each kernel's max-abs-error.
"""

import csv
import os
import time

import torch

# Force true FP32 math so we compare against torch's FP32 path, not TF32 tensor
# cores (which would be an unfair, much faster baseline).
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# (name, M, N, K): A is MxK, B is KxN, C is MxN. Must match test_matmul.cu.
SIZES = [
    ("qkv",      1024, 2304,  768),
    ("attn_out", 1024, 768,   768),
    ("mlp_fc",   1024, 3072,  768),
    ("mlp_proj", 1024, 768,   3072),
    ("lm_head",  1024, 50257, 768),
]

# Sustained warmup duration (ms). Spin the matmul for this long before timing so
# the GPU reaches its boosted clocks; a fixed iteration count lets short matmuls
# finish while the GPU is still ramping from idle, understating throughput.
WARMUP_MS = 500.0
ITERS = 10

CSV_PATH = os.path.join(os.path.dirname(__file__), "matmul_results.csv")


def bench_torch(M, N, K):
    """Average ms and TFLOP/s for one FP32 matmul, timed with CUDA events."""
    a = torch.randn(M, K, device="cuda", dtype=torch.float32)
    b = torch.randn(K, N, device="cuda", dtype=torch.float32)

    # Sustained warmup: spin until WARMUP_MS of wall-clock has elapsed so the
    # GPU is at boosted clocks before the timed region (see WARMUP_MS).
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < WARMUP_MS:
        for _ in range(8):
            torch.matmul(a, b)
        torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        torch.matmul(a, b)
    stop.record()
    torch.cuda.synchronize()

    ms = start.elapsed_time(stop) / ITERS
    tflops = (2.0 * M * N * K) / (ms / 1e3) / 1e12
    return ms, tflops


def load_ours():
    """Map (kernel, name) -> (ms, tflops, max_abs_err) from the C++ CSV."""
    if not os.path.exists(CSV_PATH):
        return {}
    out = {}
    with open(CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            out[(row["kernel"], row["name"])] = (
                float(row["ms"]),
                float(row["tflops"]),
                float(row["max_abs_err"]),
            )
    return out


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available to PyTorch")
    print(f"Device: {torch.cuda.get_device_name(0)}  (TF32 disabled)\n")

    ours = load_ours()
    if not ours:
        print(f"WARNING: {CSV_PATH} not found; run test_matmul.exe first.\n")

    nan = float("nan")
    header = (
        f"{'name':<9} {'torch':>9} {'naive':>9} {'coalesced':>10} "
        f"{'naive%':>8} {'coal%':>8} {'speedup':>8} "
        f"{'naive_err':>11} {'coal_err':>11}"
    )
    print(header)
    print("-" * len(header))
    for name, M, N, K in SIZES:
        _, t_tflops = bench_torch(M, N, K)
        naive = ours.get(("naive", name))
        coal = ours.get(("coalesced", name))

        n_tf = naive[1] if naive else nan
        c_tf = coal[1] if coal else nan
        n_err = naive[2] if naive else nan
        c_err = coal[2] if coal else nan
        n_pct = 100.0 * n_tf / t_tflops if naive else nan
        c_pct = 100.0 * c_tf / t_tflops if coal else nan
        speedup = c_tf / n_tf if (naive and coal and n_tf > 0) else nan

        print(
            f"{name:<9} {t_tflops:>9.3f} {n_tf:>9.3f} {c_tf:>10.3f} "
            f"{n_pct:>7.1f}% {c_pct:>7.1f}% {speedup:>7.2f}x "
            f"{n_err:>11.3e} {c_err:>11.3e}"
        )


if __name__ == "__main__":
    main()
