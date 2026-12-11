"""DIAGNOSTIC ONLY. Kernel-level limits of this node for the shapes of the surrogate (N = 200k, k = 8, dim = 64), vs threads:
  - GEMM throughput for the edge-MLP shape [1.6M, 64] x [64, 64] and for a large square GEMM (what the BLAS can reach)
  - memory bandwidth of copy_ and add_ on 410 MB tensors, and SiLU throughput
  - the BLAS / MKL version and the instruction set MKL selected (MKL_VERBOSE), and the ATen CPU capability

    OMP_PROC_BIND=close  OMP_PLACES=cores python bench_kernels.py --threads 1 16 32 64
    OMP_PROC_BIND=spread OMP_PLACES=cores python bench_kernels.py --threads 16 32
"""
import argparse
import os
import subprocess
import sys
import time

import torch


def best(f, reps=5):
    f()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def mkl_info():
    """First MKL_VERBOSE line of a small GEMM: MKL version and the selected instruction set."""
    code = "import torch; torch.mm(torch.randn(64, 64), torch.randn(64, 64))"
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "MKL_VERBOSE": "1"},
                       capture_output=True, text=True)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if "MKL_VERBOSE" in l]
    return "\n     ".join(lines[:2]) if lines else "no MKL_VERBOSE output (GEMM not done by MKL?)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 16, 32, 64])
    ap.add_argument("--rows", type=int, default=1_600_000, help="edge rows: N * k")
    a = ap.parse_args()

    cfg = torch.__config__.show()
    libs = [l.strip(" -") for l in cfg.splitlines() if "Math Kernel Library" in l or "oneDNN" in l]
    flags = [f.strip().split(": ")[-1] for f in cfg.replace("\n", ",").split(",")
             if f.strip().split(": ")[-1].startswith(("BLAS_INFO", "LAPACK_INFO", "USE_MKL", "USE_OPENMP"))]
    print(f"torch {torch.__version__}; ATen CPU capability: {torch.backends.cpu.get_cpu_capability()}; "
          f"OMP_PROC_BIND={os.environ.get('OMP_PROC_BIND')} OMP_PLACES={os.environ.get('OMP_PLACES')}")
    print("build:", " | ".join(libs + flags))
    print("MKL:", mkl_info(), flush=True)

    M, D, S = a.rows, 64, 4096
    x, z, w = torch.randn(M, D), torch.randn(M, D), torch.randn(D, D)
    y = torch.empty(M, D)
    A, Bm, C = torch.randn(S, S), torch.randn(S, S), torch.empty(S, S)
    nbytes = M * D * 4

    print(f"{'threads':>7} {'GEMM edge GF/s':>15} {'per core':>9} {'GEMM 4096 GF/s':>15} {'per core':>9} "
          f"{'copy_ GB/s':>11} {'add_ GB/s':>10} {'silu_ Gel/s':>12}")
    for p in a.threads:
        torch.set_num_threads(p)
        ge = 2 * M * D * D / best(lambda: torch.mm(x, w, out=y)) / 1e9
        gs = 2 * S ** 3 / best(lambda: torch.mm(A, Bm, out=C), reps=3) / 1e9
        bc = 2 * nbytes / best(lambda: y.copy_(x)) / 1e9             # read x, write y
        ba = 3 * nbytes / best(lambda: y.add_(z)) / 1e9              # read y, read z, write y
        su = M * D / best(lambda: torch.nn.functional.silu(y, inplace=True)) / 1e9
        print(f"{p:7d} {ge:15.0f} {ge / p:9.1f} {gs:15.0f} {gs / p:9.1f} {bc:11.0f} {ba:10.0f} {su:12.2f}", flush=True)


if __name__ == "__main__":
    main()
