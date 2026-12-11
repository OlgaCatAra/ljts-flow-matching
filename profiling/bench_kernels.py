"""DIAGNOSTIC ONLY. Kernel-level limits of this node for the shapes of the surrogate (N = 200k, k = 8, dim = 64), vs threads:
  - GEMM throughput for the edge-MLP shape [1.6M, 64] x [64, 64]: torch.mm, and the same product split into one chunk
    per thread (torch.bmm), and for a large square GEMM (what the BLAS can reach)
  - memory bandwidth of copy_ and add_ on 410 MB tensors, and SiLU throughput
  - the MKL version, the instruction set it selected, and the number of threads it used for the edge-shape GEMM
Tensors are allocated and first touched with the thread count of each row, so that their memory placement
(first touch) matches that of tensors produced by parallel ops in the model.

    OMP_PROC_BIND=close  OMP_PLACES=cores python bench_kernels.py --threads 1 16 32 64
    OMP_PROC_BIND=spread OMP_PLACES=cores python bench_kernels.py --threads 16 32
    MKL_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores python bench_kernels.py --threads 16 32 64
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


def mkl_verbose(code):
    """MKL_VERBOSE lines printed while running `code` in a fresh process with the same environment."""
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "MKL_VERBOSE": "1"},
                       capture_output=True, text=True)
    return [l for l in (r.stdout + r.stderr).splitlines() if "MKL_VERBOSE" in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 16, 32, 64])
    ap.add_argument("--rows", type=int, default=1_600_000, help="edge rows: N * k")
    a = ap.parse_args()
    M, D, S = a.rows, 64, 4096

    cfg = torch.__config__.show()
    libs = [l.strip(" -") for l in cfg.splitlines() if "Math Kernel Library" in l]
    flags = [f.strip().split(": ")[-1] for f in cfg.replace("\n", ",").split(",")
             if f.strip().split(": ")[-1].startswith(("BLAS_INFO", "USE_MKL", "USE_OPENMP"))]
    print(f"torch {torch.__version__}; ATen CPU capability: {torch.backends.cpu.get_cpu_capability()}; "
          + " ".join(f"{v}={os.environ.get(v)}" for v in ("OMP_PROC_BIND", "OMP_PLACES", "MKL_DYNAMIC")))
    print("build:", " | ".join(libs + flags))
    v = mkl_verbose("import torch; torch.mm(torch.randn(64, 64), torch.randn(64, 64))")
    print("MKL:", v[0] if v else "no MKL_VERBOSE output (GEMM not done by MKL?)")
    pmax = max(a.threads)
    v = mkl_verbose(f"import torch; torch.set_num_threads({pmax}); x = torch.ones({M}, {D}); w = torch.ones({D}, {D})\n"
                    f"for _ in range(3): torch.mm(x, w)")
    print(f"edge-shape GEMM at {pmax} threads:", v[-1].split(") ", 1)[-1] if v else "no MKL_VERBOSE output", flush=True)

    print(f"{'threads':>7} {'GEMM edge GF/s':>15} {'per core':>9} {'chunked':>9} {'per core':>9} "
          f"{'GEMM 4096 GF/s':>15} {'per core':>9} {'copy_ GB/s':>11} {'add_ GB/s':>10} {'silu_ Gel/s':>12}")
    w = torch.randn(D, D) / 8
    A, Bm = torch.randn(S, S), torch.randn(S, S)
    for p in a.threads:
        torch.set_num_threads(p)
        x, y, z = torch.empty(M, D), torch.empty(M, D), torch.empty(M, D)   # first touched by p threads
        x.fill_(0.01), y.fill_(0.0), z.fill_(0.02)
        C = torch.empty(S, S).fill_(0.0)
        nbytes = M * D * 4
        nch = p if M % p == 0 else 1
        xc, yc, wc = x.view(nch, M // nch, D), y.view(nch, M // nch, D), w.expand(nch, D, D)
        ge = 2 * M * D * D / best(lambda: torch.mm(x, w, out=y)) / 1e9
        gc = 2 * M * D * D / best(lambda: torch.bmm(xc, wc, out=yc)) / 1e9
        gs = 2 * S ** 3 / best(lambda: torch.mm(A, Bm, out=C), reps=3) / 1e9
        bc = 2 * nbytes / best(lambda: y.copy_(x)) / 1e9             # read x, write y
        ba = 3 * nbytes / best(lambda: y.add_(z)) / 1e9              # read y, read z, write y
        su = M * D / best(lambda: torch.nn.functional.silu(y, inplace=True)) / 1e9
        print(f"{p:7d} {ge:15.0f} {ge / p:9.1f} {gc:9.0f} {gc / p:9.1f} {gs:15.0f} {gs / p:9.1f} "
              f"{bc:11.0f} {ba:10.0f} {su:12.2f}", flush=True)
        del x, y, z, xc, yc, C


if __name__ == "__main__":
    main()
