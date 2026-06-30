"""Benchmark PyTorch's FP32 matmul (TF32 disabled) on the GPT-2 matmul shapes,
then compare against this project's naive CUDA kernel.

Run the C++ benchmark first so kernel_tests/matmul_results.csv exists:
    kernel_tests\\build_test_matmul.bat
    kernel_tests\\test_matmul.exe
    python kernel_tests\\bench_matmul_torch.py

Reports, per size: torch TFLOP/s, our TFLOP/s, and what % of torch speed we hit.
"""

import csv
import os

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

WARMUP = 2
ITERS = 10

CSV_PATH = os.path.join(os.path.dirname(__file__), "matmul_results.csv")


def bench_torch(M, N, K):
    """Average ms and TFLOP/s for one FP32 matmul, timed with CUDA events."""
    a = torch.randn(M, K, device="cuda", dtype=torch.float32)
    b = torch.randn(K, N, device="cuda", dtype=torch.float32)

    for _ in range(WARMUP):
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
    """Map size name -> (ms, tflops, max_abs_err) from the C++ CSV."""
    if not os.path.exists(CSV_PATH):
        return {}
    out = {}
    with open(CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            out[row["name"]] = (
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

    header = f"{'name':<9} {'torch TFLOP/s':>14} {'ours TFLOP/s':>13} {'% of torch':>11} {'max_abs_err':>13}"
    print(header)
    print("-" * len(header))
    for name, M, N, K in SIZES:
        _, t_tflops = bench_torch(M, N, K)
        if name in ours:
            _, o_tflops, o_err = ours[name]
            pct = f"{100.0 * o_tflops / t_tflops:.1f}%"
            print(f"{name:<9} {t_tflops:>14.3f} {o_tflops:>13.3f} {pct:>11} {o_err:>13.3e}")
        else:
            print(f"{name:<9} {t_tflops:>14.3f} {'--':>13} {'--':>11} {'--':>13}")


if __name__ == "__main__":
    main()
