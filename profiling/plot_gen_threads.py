"""Thread scan of the surrogate-model generation (results of gen_threads.py).

    python plot_gen_threads.py --csv thread_probe/gen_threads_runs.csv

Figure gen_threads (PDF + PNG, written to --out, default: the folder of the csv):
  (a) speed-up t(p_min) / t(p) vs threads p, with the ideal line (p / p_min)
  (b) generation core-s = p * t(p) vs threads; open symbols: CPU time actually used (busy cores * t)
Table gen_threads.csv: medians over the repeats per (N, threads), with parallel efficiency and busy cores.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- SETTINGS ----------------
CSV = "thread_probe/gen_threads_runs.csv"   # written by gen_threads.py
OUT = ""                                    # "" = same folder as the csv
# ------------------------------------------

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "legend.fontsize": 7, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "axes.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "legend.frameon": False, "pdf.fonttype": 42})


def load(csv):
    r = pd.read_csv(csv).rename(columns={"t_gen_s": "t_gen", "busy_cores": "busy", "allowed_cpus": "allowed"})
    bad = r[(r.torch_threads.notna()) & (r.torch_threads != r.threads)]
    if len(bad):
        print(f"WARNING: torch used a different thread count than requested in {len(bad)} runs:\n"
              f"{bad[['N', 'threads', 'torch_threads']].to_string(index=False)}")
    few = r[r.allowed.notna() & (r.allowed < r.threads)]
    if len(few):
        print(f"WARNING: fewer allowed CPUs than threads in {len(few)} runs (threads share CPUs)")
    t = r.groupby(["N", "threads"]).agg(n=("t_gen", "size"), t_gen=("t_gen", "median"), core_s=("core_s", "median"),
                                        cpu_s=("cpu_s", "median"), busy=("busy", "median"),
                                        allowed=("allowed", "min")).reset_index()
    out = []
    for N, g in t.groupby("N"):
        g = g.sort_values("threads").copy()
        p0, t0 = g.threads.iloc[0], g.t_gen.iloc[0]
        g["speedup"] = t0 / g.t_gen
        g["efficiency"] = g.speedup / (g.threads / p0)
        g["best"] = g.core_s == g.core_s.min()
        out.append(g)
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    out = a.out or os.path.dirname(os.path.abspath(a.csv))
    t = load(a.csv)
    t.to_csv(os.path.join(out, "gen_threads.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.375, 4.4), sharex=True, gridspec_kw=dict(hspace=0.08))
    for k, (N, g) in enumerate(t.groupby("N")):
        c, mk = COLORS[k % len(COLORS)], MARKERS[k % len(MARKERS)]
        lab = f"$N$ = {N / 1e6:.2g}M" if N >= 1e6 else f"$N$ = {N / 1e3:.0f}k"
        a1.plot(g.threads, g.speedup, color=c, marker=mk, ms=3.5, lw=1.0, label=lab)
        a2.plot(g.threads, g.core_s, color=c, marker=mk, ms=3.5, lw=1.0, label=f"{lab}, reserved ($p\\,t$)")
        if g.cpu_s.notna().any():
            a2.plot(g.threads, g.cpu_s, color=c, marker=mk, ms=3.5, lw=0.7, ls=":", mfc="white",
                    label=f"{lab}, used (CPU time)")
        b = g[g.best].iloc[0]
        a2.plot(b.threads, b.core_s, ls="none", marker="o", ms=8, mfc="none", mec=c, mew=0.8)   # cheapest
        a2.annotate("min", (b.threads, b.core_s), textcoords="offset points", xytext=(7, 5), fontsize=6.5, color=c)
    p = np.array(sorted(t.threads.unique()), float)
    a1.plot(p, p / p[0], color="0.4", ls="--", lw=0.8, label="ideal")
    a1.set_xscale("log", base=2); a1.set_yscale("log", base=2)
    a1.set_ylabel(f"speed-up relative to {int(p[0])} thread" + ("s" if p[0] > 1 else ""))
    a1.legend(loc="upper left")
    a1.text(0.97, 0.05, "(a)", transform=a1.transAxes, ha="right")
    a2.set_xscale("log", base=2); a2.set_yscale("log")
    a2.set_xlabel("threads $p$"); a2.set_ylabel("generation cost (core$\\cdot$s)")
    a2.legend(loc="upper left", fontsize=6)
    lo, hi = a2.get_ylim(); a2.set_ylim(lo / 1.5, hi * 4)
    a2.text(0.97, 0.92, "(b)", transform=a2.transAxes, ha="right")
    for ax in (a1, a2):
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"gen_threads.{ext}"))
    print(f"written: {os.path.join(out, 'gen_threads')}.pdf/.png/.csv")


if __name__ == "__main__":
    main()
