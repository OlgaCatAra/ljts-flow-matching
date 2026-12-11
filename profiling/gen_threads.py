"""DIAGNOSTIC ONLY. Thread scan of the surrogate-model generation: wall time of model.sample vs number of threads.

For each N and thread count: one untimed warm-up sample, then REPS timed samples. One row per run is appended to
OUT_CSV right after the run, so a job that hits the time limit can simply be resubmitted (finished runs are skipped).

    python gen_threads.py                                   # defaults below
    python gen_threads.py --N 202612 --threads 1 8 32 --reps 1
    python gen_threads.py --threads 64 --out prof_64 --profile   # plus a per-op profile (torch.profiler)
    python gen_threads.py --threads 64 --egnn_block 0 8192 16384 32768 --out blocks_64   # scan EGNN block sizes
    python gen_threads.py --threads 16 64 --row_gemm 0 1 --out rowgemm   # with/without row-chunked GEMMs
    python gen_threads.py --threads 64 --knn kdtree numba --out knn_64    # k-NN backends (fm_model_phys.KNN)
Plot:  python plot_gen_threads.py --csv thread_probe/gen_threads_runs.csv
"""
import argparse
import importlib.util
import itertools
import json
import os
import resource
import sys
import time

import pandas as pd
import torch

# ---------------- SETTINGS ----------------
CKPT = f"../checkpoints/model_490.pt"
CODE_DIR = "../."                     # folder with the fm_model_phys.py that matches the checkpoint
N_LIST = [200000]
THREADS = [2, 8, 16, 32, 64]
REPS = 1
T_STAR, RHO_STAR = 1.0, 0.8          # state point (the cost depends on it only through the density)
STEPS = 10                           # Euler steps, as in production
WARMUP_N = 500
OUT_CSV = "thread_probe3/gen_threads_runs.csv"
# ------------------------------------------


def load_model(ckpt, code_dir):
    sys.path.insert(0, code_dir)
    spec = importlib.util.spec_from_file_location("fm_model_phys", os.path.join(code_dir, "fm_model_phys.py"))
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = json.load(open(os.path.join(os.path.dirname(ckpt), "config.json")))
    model = fm.build_fm(cfg)
    model.load_state_dict(c.get("model_state_dict", c))
    return model.eval(), fm


def sample(model, N, seed):
    torch.manual_seed(seed)
    L = (N / RHO_STAR) ** (1 / 3)
    with torch.no_grad():
        model.sample(N, torch.tensor([T_STAR, RHO_STAR]), L, n_samples=1, steps=STEPS, solver="euler")


def cpu_time():
    r = resource.getrusage(resource.RUSAGE_SELF)          # user + system time of all threads of this process
    return r.ru_utime + r.ru_stime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=N_LIST)
    ap.add_argument("--threads", type=int, nargs="+", default=THREADS)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--code_dir", default=CODE_DIR)
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument("--profile", action="store_true",
                    help="after each timed run, profile one more sample and print the per-op table")
    ap.add_argument("--egnn_block", type=int, nargs="+", default=[0],
                    help="particles per block of EGNN edge computations (fm_model_phys.EGNN_BLOCK); 0 = no blocking")
    ap.add_argument("--row_gemm", type=int, nargs="+", default=[1],
                    help="1/0: with/without row-chunked GEMMs (fm_model_phys.ROW_GEMM)")
    ap.add_argument("--knn", nargs="+", default=[None],
                    help="CPU k-NN backend(s): numba, kdtree, cell (fm_model_phys.KNN); default: the module's default")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        old = pd.read_csv(a.out)
        blk = old.egnn_block if "egnn_block" in old.columns else [0] * len(old)
        rg = old.row_gemm if "row_gemm" in old.columns else [0] * len(old)
        kb = old.knn if "knn" in old.columns else ["kdtree"] * len(old)
        done = set(zip(old.N, old.threads, old.rep, blk, rg, kb))
    model, fm = load_model(a.ckpt, a.code_dir)
    print(f"model {a.ckpt}; allowed CPUs {len(os.sched_getaffinity(0))}; output {a.out}; "
          f"numba {getattr(getattr(fm, 'numba', None), '__version__', 'not installed')} "
          f"(max threads {os.environ.get('NUMBA_NUM_THREADS')})")
    knn_default = getattr(fm, "KNN", {}).get("cpu_backend", "kdtree")

    for N, p, blk, rg, kb in itertools.product(a.N, a.threads, a.egnn_block, a.row_gemm, a.knn):
        kb = kb or knn_default
        todo = [r for r in range(1, a.reps + 1) if (N, p, r, blk, rg, kb) not in done]
        tag = f"N={N} threads={p} egnn_block={blk} row_gemm={rg} knn={kb}"
        if not todo:
            print(f"{tag}: done before")
            continue
        fm.EGNN_BLOCK["particles"] = blk
        if hasattr(fm, "ROW_GEMM"):
            fm.ROW_GEMM["on"] = bool(rg)
        if hasattr(fm, "KNN"):
            fm.KNN["cpu_backend"] = kb
        torch.set_num_threads(p)
        sample(model, WARMUP_N, 0)                    # warm-up at this thread count, not timed
        for rep in todo:
            c0, t0 = cpu_time(), time.perf_counter()
            sample(model, N, rep)
            t, cpu = time.perf_counter() - t0, cpu_time() - c0
            row = dict(N=N, threads=p, rep=rep, egnn_block=blk, row_gemm=rg, knn=kb, t_gen_s=t, core_s=p * t, cpu_s=cpu,
                       busy_cores=cpu / t, torch_threads=torch.get_num_threads(),
                       allowed_cpus=len(os.sched_getaffinity(0)),
                       T=T_STAR, rho=RHO_STAR, steps=STEPS, host=os.uname().nodename)
            pd.DataFrame([row]).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
            print(f"{tag} rep={rep}: {t:.2f} s, busy cores {cpu / t:.1f}", flush=True)
            if a.profile:
                from torch.profiler import profile, ProfilerActivity
                t0 = time.perf_counter()
                with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
                    sample(model, N, rep)
                pool = getattr(fm, "_KNN_POOL", {})
                nb = getattr(fm, "numba", None)
                layer = (f"{nb.threading_layer()}, {nb.get_num_threads()} of max {nb.config.NUMBA_NUM_THREADS} "
                         f"threads") if nb is not None and kb == "numba" else None
                print(f"profiled sample: {time.perf_counter() - t0:.2f} s; k-NN {kb}; k-NN pool: {pool.get('size')} "
                      f"threads on {pool.get('cpus')} CPUs; numba threading layer {layer}", flush=True)
                print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25), flush=True)
                print(prof.key_averages(group_by_input_shape=True).table(
                    sort_by="self_cpu_time_total", row_limit=25, max_shapes_column_width=60), flush=True)


if __name__ == "__main__":
    main()
