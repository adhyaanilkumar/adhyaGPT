"""Benchmark PyTorch's FP32 matmul (TF32 disabled) on the GPT-2 matmul shapes,
then compare against this project's CUDA kernels.

Run the C++ benchmark first so kernel_tests/matmul_results.csv exists:
    kernel_tests\\build_test_matmul.bat
    kernel_tests\\test_matmul.exe
    python kernel_tests\\bench_matmul_torch.py

Reports, per size: torch TFLOP/s, then each kernel's TFLOP/s and % of torch
speed. The kernel list is taken from the CSV, so new kernels added to
test_matmul.cu show up here automatically.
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
    ("sq4096",   4096, 4096,  4096),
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


def burn_in(ms=10000.0):
    """Sustained large matmuls pull the GPU from idle to its sustained boost
    clocks before anything is timed. The per-size warmups alone are too short
    to climb the full ramp, which skews the first-measured sizes low and makes
    results incomparable with the separately-run C++ kernel benchmark (which
    does the same burn-in)."""
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < ms:
        for _ in range(4):
            torch.matmul(a, b)
        torch.cuda.synchronize()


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
    """Return (kernel names in CSV order, map (kernel, name) -> tflops)."""
    if not os.path.exists(CSV_PATH):
        return [], {}
    kernels = []
    out = {}
    with open(CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            if row["kernel"] not in kernels:
                kernels.append(row["kernel"])
            out[(row["kernel"], row["name"])] = float(row["tflops"])
    return kernels, out


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available to PyTorch")
    print(f"Device: {torch.cuda.get_device_name(0)}  (TF32 disabled)\n")

    kernels, ours = load_ours()
    if not ours:
        raise SystemExit(f"{CSV_PATH} not found; run test_matmul.exe first.")

    print("Burn-in (10 s)...")
    burn_in()

    header = f"{'name':<9} {'torch':>9}"
    for k in kernels:
        header += f" {k:>9} {k + '%':>8}"
    print(header)
    print("-" * len(header))
    for name, M, N, K in SIZES:
        _, t_tflops = bench_torch(M, N, K)
        line = f"{name:<9} {t_tflops:>9.3f}"
        for k in kernels:
            tf = ours.get((k, name))
            if tf is None:
                line += f" {'-':>9} {'-':>8}"
            else:
                line += f" {tf:>9.3f} {100.0 * tf / t_tflops:>7.1f}%"
        print(line)


if __name__ == "__main__":
    main()
