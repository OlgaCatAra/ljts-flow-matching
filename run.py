"""
Training script for the conditional flow-matching model (see train_paper.sh for the settings used in the paper).

Outputs in --out_dir: config.json, history.csv (per-epoch losses and tracked metrics), model_<epoch>.pt,
best_fm.pt (lowest validation FM loss), best_phys.pt (lowest |T_conf/T* - 1| + g(r) RMSE on tracked validation
configurations), metrics.json (final evaluation) and, optionally, plots/.
"""
import argparse
import os
import pickle
import time
import json
import math
import torch
import numpy as np
from collections import defaultdict, deque

from dataset import MD_dataset
from fm_model_phys import build_fm, build_knn, lj_tconf_terms
from extra import seed_everything, select_device, save_checkpoint, load_checkpoint

try:
    import matplotlib
    matplotlib.use("Agg")  # no display needed (e.g. on a cluster)
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception as _mpl_err:
    _HAS_MPL = False
    _MPL_IMPORT_ERROR = _mpl_err


# ======================================================================================================================
# Loss per configuration
# ======================================================================================================================
def data_to_fm(data, mean, std, device):
    """Undo the standardisation of the positions and return fractional positions (1,N,3), L, T* and rho*."""
    pos_z = data.pos.float().to(device)
    s_frac = (pos_z * std[:3] + mean[:3]) % 1.0 # (N,3) -> [0,1)
    box = data.box_size.flatten()[:3].float()
    L = float(box[0])
    if float(box.max() - box.min()) > 1e-4 * L:
        print(f"  WARNING: non-cubic box {box.tolist()} and the model assumes cubic, using L={L:.4f}")
    t_star = float(data.t_star.flatten()[0])
    rho = float(data.rho.flatten()[0])
    return s_frac.unsqueeze(0).to(device), L, t_star, rho

EXTRA_KEYS = ["tconf_ratio", "tconf_sep", "tconf_ratio_value", "contact_rdf", "umatch"]

def fm_loss_scenario(model, data, mean, std, device, reps=1):
    """Loss for one configuration, averaged over `reps` evaluations (different prior samples and flow times).
    Returns the total loss and a dict of the individual terms."""

    s_frac, L, t_star, rho = data_to_fm(data, mean, std, device)
    cond = torch.tensor([[t_star, rho]], dtype=torch.float32, device=device)

    total, fm_sum, en_sum, rdf_sum, tb_sum, fm_force_sum, fw1_sum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    extra = {k: 0.0 for k in EXTRA_KEYS}
    for _ in range(reps):
        loss, comps = model.loss(s_frac, cond, L)  # only positions are used
        total, fm_sum, en_sum = total + loss, fm_sum + comps["fm"], en_sum + comps["energy"]
        rdf_sum = rdf_sum + comps["rdf"]
        tb_sum = tb_sum + comps["three_body"]
        fm_force_sum = fm_force_sum + comps["force_mean"]
        fw1_sum = fw1_sum + comps["force_w1"]
        for k in EXTRA_KEYS: extra[k] = extra[k] + float(comps.get(k, 0.0))

    return total / reps, {"fm": fm_sum / reps, "energy": en_sum / reps, "rdf": rdf_sum / reps,
                          "three_body": tb_sum / reps, "force_mean": fm_force_sum / reps, "force_w1": fw1_sum / reps,
                          **{k: v / reps for k, v in extra.items()}}

# ======================================================================================================================
# Training and validation for one epoch
# ======================================================================================================================
def train_one_epoch(model, dataset, opt, mean, std, device, epoch,
                    grad_clip=1.0, accum_steps=1, fm_reps=1, log_every=50,
                    spike_factor=10.0, spike_window=100, _loss_hist=deque(maxlen=200)):
    """One training epoch with gradient accumulation and loss-spike protection.

    Gradient clipping bounds the norm of the accumulated gradient but not its direction: a single configuration
    with a very large loss (e.g. from a rollout with a close particle pair) can dominate the accumulated gradient.
    Such a configuration is therefore rejected before backward() if its loss exceeds spike_factor times the running
    median of recent losses (or is not finite). An accumulation group with a non-finite gradient norm is skipped.
    """
    model.train()
    model.set_epoch(epoch)
    order = np.random.permutation(len(dataset))
    n = len(dataset)
    tot, tot_fm, tot_en, tot_rdf, tot_tb, tot_fmean, tot_fw1 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    n_used = 0  # configurations that contributed
    tot_extra = {k: 0.0 for k in EXTRA_KEYS}
    n_skipped = 0
    opt.zero_grad(set_to_none=True)
    accum_count = 0

    for step, idx in enumerate(order):
        loss, comps = fm_loss_scenario(model, dataset[int(idx)], mean, std, device, fm_reps)
        loss_val = float(loss.item())

        # spike guard, decided before backward()
        bad = False
        if not np.isfinite(loss_val):
            bad = True  # NaN / Inf
        elif len(_loss_hist) >= spike_window:
            ref = float(np.median(_loss_hist))
            if loss_val > spike_factor * ref:
                bad = True

        if bad:
            n_skipped += 1
            del loss, comps  # drop the graph without backward()
            if log_every:
                ref_str = f"{float(np.median(_loss_hist)):.3f}" if len(_loss_hist) >= spike_window else "n/a"
                print(f"  epoch {epoch:03d} step {step + 1:04d}/{n}  SKIPPED "
                      f"(loss={loss_val:.4g}, running median={ref_str})")
            continue

        _loss_hist.append(loss_val)
        (loss / accum_steps).backward()
        accum_count += 1

        if accum_count == accum_steps or step == n - 1:
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            # a non-finite gradient can still arise from a finite loss: skip the accumulation group
            if torch.isfinite(gnorm):
                opt.step()
            else:
                n_skipped += accum_count
                if log_every:
                    print(f"  epoch {epoch:03d} step {step + 1:04d}/{n}  SKIPPED STEP (non-finite grad norm)")
            opt.zero_grad(set_to_none=True)
            accum_count = 0

        tot += loss_val
        tot_fm += float(comps["fm"].item())
        tot_en += float(comps["energy"].item())
        tot_rdf += float(comps["rdf"].item())
        tot_tb += float(comps["three_body"].item())
        tot_fmean += float(comps["force_mean"].item())
        tot_fw1 += float(comps["force_w1"].item())
        for k in EXTRA_KEYS: tot_extra[k] += float(comps[k])
        n_used += 1

        if log_every and (step + 1) % log_every == 0:
            print(f"  epoch {epoch:03d} step {step + 1:04d}/{n}  "
                  f"loss={loss_val:.4f} (fm={comps['fm'].item():.4f} energy={comps['energy'].item():.4f} "
                  f"rdf={comps['rdf'].item():.5f} three_body={comps['three_body'].item():.5f} "
                  f"force_mean={comps['force_mean'].item():.5f} force_w1={comps['force_w1'].item():.5f})")

    if n_skipped:
        print(f"  epoch {epoch:03d}: skipped {n_skipped}/{n} samples ({100.0 * n_skipped / n:.1f}%)")

    d = max(n_used, 1)  # average over contributing configurations only
    return tot / d, tot_fm / d, tot_en / d, tot_rdf / d, tot_tb / d, tot_fmean / d, tot_fw1 / d, {k: v / d for k, v in tot_extra.items()}

@torch.no_grad()
def validate(model, dataset, mean, std, device, max_scenarios=0, fm_reps=2):
    model.eval()
    n_total = len(dataset)
    n = n_total if not max_scenarios else min(max_scenarios, n_total)
    idxs = range(n) if n == n_total else np.random.choice(n_total, size=n, replace=False)

    tot_fm, tot_en, tot_rdf, tot_tb, tot_fmean, tot_fw1 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    tot_extra = {k: 0.0 for k in EXTRA_KEYS}
    for i in idxs:
        _, comps = fm_loss_scenario(model, dataset[int(i)], mean, std, device, fm_reps)
        tot_fm += float(comps["fm"].item())
        tot_en += float(comps["energy"].item())
        tot_rdf += float(comps["rdf"].item())
        tot_tb += float(comps["three_body"].item())
        tot_fmean += float(comps["force_mean"].item())
        tot_fw1 += float(comps["force_w1"].item())
        for k in EXTRA_KEYS: tot_extra[k] += float(comps[k])
    return tot_fm / n, tot_en / n, tot_rdf / n, tot_tb / n, tot_fmean / n, tot_fw1 / n, {k: v / n for k, v in tot_extra.items()}


# ======================================================================================================================
# Physical metrics of generated vs reference configurations
# ======================================================================================================================
@torch.no_grad()
def compute_metrics(model, dataset, mean, std, device, solver, n_eval=4, steps=40, seed=0):
    """Generate one configuration for each of n_eval randomly chosen validation configurations (same N, L, T*, rho*)
    and compare: g(r) RMSE and first peak, U/N and W1 of per-particle energies, minimum distance and overlap
    fraction, and T_conf/T*. Returns the averages over the n_eval configurations."""
    model.eval()
    rng = np.random.default_rng(seed)
    n_total = len(dataset)
    idxs = rng.choice(n_total, size=min(n_eval, n_total), replace=False)
    acc = defaultdict(list)

    for i in idxs:
        s_frac, L, t_star, rho = data_to_fm(dataset[int(i)], mean, std, device)
        N = s_frac.shape[1]
        pos_ref = (s_frac[0] * L) % L
        cond = torch.tensor([t_star, rho], dtype=torch.float32, device=device)
        s_gen = model.sample(N, cond, L, n_samples=1, steps=steps, device=device, solver=solver)
        pos_gen = (s_gen[0] * L) % L

        # radial distribution function
        r_max = min(L / 2.0, 5.0)
        rc, g_ref = compute_rdf(pos_ref, L, r_max)
        _, g_gen = compute_rdf(pos_gen, L, r_max)
        acc["rdf_rmse"].append(torch.sqrt(((g_gen - g_ref) ** 2).mean()).item())

        pk = (rc >= 0.5) & (rc <= 2.0)  # first-peak window
        rcp, pr, pg = rc[pk], g_ref[pk], g_gen[pk]
        true_peak, gen_peak = pr.argmax(), pg.argmax()
        acc["peak_r_ref"].append(rcp[true_peak].item())
        acc["peak_h_ref"].append(pr.max().item())
        acc["peak_r_gen"].append(rcp[gen_peak].item())
        acc["peak_h_gen"].append(pg.max().item())

        # potential energy: U/N and per-particle energies e_i
        u_ref, ei_ref = compute_energy(pos_ref, L)
        u_gen, ei_gen = compute_energy(pos_gen, L)
        acc["U_ref"].append(u_ref)
        acc["U_gen"].append(u_gen)
        acc["dU"].append(abs(u_gen - u_ref))
        acc["E_w1"].append(w1_distance(ei_gen, ei_ref))

        # close particle pairs: nearest-neighbour distance below 0.8 sigma counts as overlap
        md_ref, ov_ref = min_and_overlap(pos_ref, L)
        md_gen, ov_gen = min_and_overlap(pos_gen, L)
        acc["min_dist_ref"].append(md_ref)
        acc["min_dist_gen"].append(md_gen)
        acc["overlap_ref"].append(ov_ref)
        acc["overlap_gen"].append(ov_gen)

        # configurational temperature relative to T*
        f2g, lapg, _ = lj_tconf_terms(pos_gen.unsqueeze(0).double(), L, k=64)
        f2r, lapr, _ = lj_tconf_terms(pos_ref.unsqueeze(0).double(), L, k=64)
        acc["tconf_ratio_gen"].append(float(f2g / lapg) / t_star)
        acc["tconf_ratio_ref"].append(float(f2r / lapr) / t_star)

    return {k: float(np.mean(v)) for k, v in acc.items()}

@torch.no_grad()
def compute_rdf(pos, L, r_max, n_bins=120, block=1024):
    """g(r) of one configuration pos (N,3) up to r_max, all pairs, in blocks of rows."""
    N = pos.shape[0]
    device = pos.device
    hist = torch.zeros(n_bins, device=device)
    for i0 in range(0, N, block):
        d = pos[i0:i0 + block].unsqueeze(1) - pos.unsqueeze(0)
        d = d - L * torch.round(d / L)
        r = d.norm(dim=-1).reshape(-1)
        r = r[(r > 1e-6) & (r < r_max)]
        if r.numel():
            hist += torch.histc(r, bins=n_bins, min=0.0, max=r_max)
    edges = torch.linspace(0.0, r_max, n_bins + 1, device=device)
    r_c = 0.5 * (edges[1:] + edges[:-1])
    shell = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    rho = N / (L ** 3)
    norm = N * rho * shell  # ideal-gas ordered-pair count
    return r_c, hist / norm

@torch.no_grad()
def compute_energy(pos, L, r_cut=2.5, r_floor=0.75, block=1024):
    """LJ energy per particle with cutoff r_cut (not shifted; r clamped at r_floor). Returns U/N and e_i (N,)."""
    N = pos.shape[0]
    device = pos.device
    e_i = torch.zeros(N, device=device)
    rc2, rf2 = r_cut * r_cut, r_floor * r_floor
    for i0 in range(0, N, block):
        b = min(block, N - i0)
        d = pos[i0:i0 + b].unsqueeze(1) - pos.unsqueeze(0)
        d = d - L * torch.round(d / L)
        r2 = (d * d).sum(-1)                               # (b,N)
        rows = torch.arange(b, device=device)
        r2[rows, i0 + rows] = float("inf")                 # drop self
        mask = r2 < rc2
        inv6 = (1.0 / r2.clamp(min=rf2)) ** 3
        pair_e = torch.where(mask, 4.0 * (inv6 ** 2 - inv6), torch.zeros_like(inv6))
        e_i[i0:i0 + b] = 0.5 * pair_e.sum(dim=1)           # split pair energy
    return e_i.sum().item() / N, e_i

@torch.no_grad()
def min_and_overlap(pos, L, thresh=0.8):
    """Minimum nearest-neighbour distance and fraction of particles with a neighbour closer than thresh."""
    idx = build_knn(pos.unsqueeze(0), L, 1)[0]             # (N,1)
    d = pos - pos[idx[:, 0]]
    d = d - L * torch.round(d / L)
    r = d.norm(dim=-1)
    return r.min().item(), (r < thresh).float().mean().item()

def w1_distance(a, b, n_q=512):
    """Quantile approximation of the Wasserstein-1 distance between two 1D distributions."""
    qs = torch.linspace(0.0, 1.0, n_q, device=a.device)
    return (torch.quantile(a, qs) - torch.quantile(b, qs)).abs().mean().item()

def write_metrics(out_dir, rows):
    path = os.path.join(out_dir, "metrics.json")
    with open(path, "w") as f: json.dump(rows, f, indent=2)

def _fmt(v):
    return f"{v:.5g}" if isinstance(v, float) else str(v)

# Columns of history.csv
TRACK_KEYS = ["rdf_rmse", "dU", "E_w1", "min_dist_gen", "tconf_ratio_gen", "tconf_ratio_ref"]
HISTORY_COLUMNS = ["epoch", "train_loss", "train_fm", "train_energy", "train_rdf", "train_three_body",
                   "train_force_mean", "train_force_w1",
                   "val_fm", "val_energy", "val_rdf", "val_three_body", "val_force_mean", "val_force_w1",
                   "lr"] + [f"train_{k}" for k in EXTRA_KEYS] + [f"val_{k}" for k in EXTRA_KEYS] + TRACK_KEYS

def append_history(path, row, columns):
    newfile = not os.path.exists(path)
    with open(path, "a") as f:
        if newfile:
            f.write(",".join(columns) + "\n")
        f.write(",".join(_fmt(row.get(c, "")) for c in columns) + "\n")

# ======================================================================================================================
# Progress plots during training
# ======================================================================================================================

def plot_progress(out_dir, epoch, history_rows, model, dataset, mean, std, device, solver="euler",
                  n_eval=2, steps=40, seed=0):
    """Save a figure with g(r) of generated vs reference configurations and the loss curves so far."""
    if not _HAS_MPL:
        print(f"  [plot] skipped (matplotlib unavailable: {_MPL_IMPORT_ERROR})")
        return

    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    n_total = len(dataset)
    idxs = rng.choice(n_total, size=min(n_eval, n_total), replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # left: g(r) generated vs reference
    ax = axes[0]
    with torch.no_grad():
        for j, i in enumerate(idxs):
            s_frac, L, t_star, rho = data_to_fm(dataset[int(i)], mean, std, device)
            N = s_frac.shape[1]
            pos_ref = (s_frac[0] * L) % L
            cond = torch.tensor([t_star, rho], dtype=torch.float32, device=device)
            s_gen = model.sample(N, cond, L, n_samples=1, steps=steps, device=device, solver=solver)
            pos_gen = (s_gen[0] * L) % L

            r_max = min(L / 2.0, 5.0)
            rc, g_ref = compute_rdf(pos_ref, L, r_max)
            _, g_gen = compute_rdf(pos_gen, L, r_max)
            ax.plot(rc.cpu().numpy(), g_ref.cpu().numpy(), color="k", alpha=0.4, lw=1.5,
                    label="reference (MD)" if j == 0 else None)
            ax.plot(rc.cpu().numpy(), g_gen.cpu().numpy(), color="C1", alpha=0.85, lw=1.3,
                    label="generated" if j == 0 else None)
    ax.axhline(1.0, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("r"); ax.set_ylabel("g(r)")
    ax.set_title(f"epoch {epoch}: g(r) generated vs. reference")
    ax.legend(frameon=False, fontsize=9)

    # right: loss curves
    ax = axes[1]
    ep = [r["epoch"] for r in history_rows]
    ax.plot(ep, [r["train_fm"] for r in history_rows], label="train_fm", color="C0")
    ax.plot(ep, [r["val_fm"] for r in history_rows], label="val_fm", color="C0", ls="--")
    if any(float(r.get("train_energy", 0.0) or 0.0) > 0 for r in history_rows):
        ax.plot(ep, [r["train_energy"] for r in history_rows], label="train_energy", color="C3")
        ax.plot(ep, [r["val_energy"] for r in history_rows], label="val_energy", color="C3", ls="--")
    if any(float(r.get("train_rdf", 0.0) or 0.0) > 0 for r in history_rows):
        ax.plot(ep, [r["train_rdf"] for r in history_rows], label="train_rdf", color="C2")
        ax.plot(ep, [r["val_rdf"] for r in history_rows], label="val_rdf", color="C2", ls="--")
    if any(float(r.get("train_three_body", 0.0) or 0.0) > 0 for r in history_rows):
        ax.plot(ep, [r["train_three_body"] for r in history_rows], label="train_three_body", color="C4")
        ax.plot(ep, [r["val_three_body"] for r in history_rows], label="val_three_body", color="C4", ls="--")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    if all(float(v) > 0 for v in [r["train_fm"] for r in history_rows] + [r["val_fm"] for r in history_rows]):
        ax.set_yscale("log")
    ax.set_title("training progress")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(f"run={os.path.basename(out_dir.rstrip('/'))}  epoch={epoch}", fontsize=9, y=1.02)
    fig.tight_layout()
    out_path = os.path.join(plot_dir, f"progress_epoch_{epoch:04d}.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    fig.savefig(os.path.join(plot_dir, "latest.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    if was_training:
        model.train()
    print(f"        [plot] saved {out_path}")


# ====================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Train the conditional flow-matching model for LJTS fluids.")
    # architecture
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--n_mp", type=int, default=3)
    p.add_argument("--knn_k", type=int, default=12)
    p.add_argument("--n_rbf", type=int, default=16)
    p.add_argument("--coupling", default="ot", choices=["independent", "ot", "hungarian"])
    p.add_argument("--hungarian_block", type=int, default=32,
                   help="block size for block-local Hungarian coupling (--coupling hungarian): "
                        "both point sets are Morton-sorted then matched by EXACT assignment within "
                        "contiguous blocks of this size, rather than one global O(N^3) solve")
    p.add_argument("--edge_feat", default="rbf", choices=["rbf", "dist2", "dist", "rbf_dist2", "lj", "rbf_lj"])
    p.add_argument("--lj_r_floor", type=float, default=0.4, help="clamp radius for the explicit 1/r^6, 1/r^12 edge features")
    p.add_argument("--lj_sigma", type=float, default=1.0, help="LJ sigma in reduced units used by the lj/rbf_lj edge features")
    p.add_argument("--time_embed", default="sinusoidal", choices=["sinusoidal", "linear"])
    p.add_argument("--learnable_rbf", action="store_true")
    p.add_argument("--subtract_mean_velocity", action="store_true")
    p.add_argument("--solver", default="euler", choices=["euler", "rk4"])


    # differentiable rollout shared by all auxiliary losses
    p.add_argument("--rollout_steps", type=int, default=30, help="Euler steps of the differentiable rollout used by the auxiliary losses")
    p.add_argument("--energy_every", type=int, default=4, help="evaluate the auxiliary losses every N training loss evaluations")


    # short-range repulsion loss (energy_weight=0 disables)
    p.add_argument("--energy_weight", type=float, default=0.03, help="weight of the LJ repulsive-core penalty")
    p.add_argument("--energy_k", type=int, default=12)
    p.add_argument("--energy_r_floor", type=float, default=0.75)
    p.add_argument("--energy_r_cut", type=float, default=1.0)
    p.add_argument("--energy_warmup_epochs", type=int, default=0, help="linearly ramp energy_weight")

    # g(r) matching loss (rdf_weight=0 disables)
    p.add_argument("--rdf_weight", type=float, default=0.03, help="weight of the differentiable soft-RDF matching loss")
    p.add_argument("--rdf_k", type=int, default=40, help="kNN cutoff used to approximate short-range g(r) (see soft_rdf_from_knn)")
    p.add_argument("--rdf_r_max", type=float, default=2.0, help="max radius (in sigma) covered by the soft-RDF loss -- first+second shell")
    p.add_argument("--rdf_n_bins", type=int, default=40)
    p.add_argument("--rdf_bin_sigma", type=float, default=0.04, help="Gaussian kernel width for the soft binning (in sigma)")
    p.add_argument("--rdf_warmup_epochs", type=int, default=0, help="linearly ramp rdf_weight")

    # sliced three-body correlation loss (three_body_weight=0 disables)
    p.add_argument("--three_body_weight", type=float, default=0.03, help="weight of the sliced 3-body matching loss")
    p.add_argument("--three_body_k", type=int, default=10, help="kNN cutoff for 3-body triples -- cost scales as k^2, keep small")
    p.add_argument("--three_body_r_max", type=float, default=1.6, help="max radius (in sigma) covered by the 3-body loss; "
                   "three_body_k must be large enough for the neighbours to reach this radius at the highest density")
    p.add_argument("--three_body_n_bins", type=int, default=10)
    p.add_argument("--three_body_n_anchors", type=int, default=20, help="number of random (r12,r13) anchor slices per call")
    p.add_argument("--three_body_bin_sigma", type=float, default=0.1, help="Gaussian kernel width for the r23 soft binning")
    p.add_argument("--three_body_anchor_sigma", type=float, default=0.1, help="Gaussian kernel width for the anchor weighting")
    p.add_argument("--three_body_warmup_epochs", type=int, default=0, help="linearly ramp three_body_weight; use a warm-up at "
                   "least as long as that of the energy/rdf terms (shorter warm-ups for added terms made training unstable)")

    # Force-magnitude matching: force_mean_weight matches rms|F|, force_w1_weight the shape of the |F_i|
    # distribution (quantile W1 distance). Distance-based statistics (g(r), three-body) do not fully constrain forces.
    p.add_argument("--force_mean_weight", type=float, default=0.03, help="weight of the rms|F| matching loss "
                   "(forces have a larger scale than the other terms, so small weights are appropriate)")
    p.add_argument("--force_w1_weight", type=float, default=0.03, help="weight of the force-distribution-SHAPE (W1) matching loss")
    p.add_argument("--force_k", type=int, default=12, help="number of neighbours for the force; at high density the "
                   "effective cutoff is set by force_k rather than force_r_cut")
    p.add_argument("--force_r_cut", type=float, default=2.5, help="LJTS interaction cutoff")
    p.add_argument("--force_r_floor", type=float, default=0.75)
    p.add_argument("--force_n_q", type=int, default=64, help="number of quantiles used for the W1 shape match")
    p.add_argument("--force_warmup_epochs", type=int, default=0, help="linearly ramp BOTH force_mean_weight and force_w1_weight")

    # Configurational-temperature term: weight 0 before tconf_start_epoch, then linear ramp to full weight over
    # tconf_warmup_epochs. The same ramp is used by the contact-g(r) term and, with --u_ramp tconf, by the U/N term.
    p.add_argument("--tconf_ratio_weight", type=float, default=0.0, help="(log T_conf_gen - log T*)^2")
    p.add_argument("--tconf_sep_weight", type=float, default=0.0, help="log-match <|F|^2> and <lap U> to the reference")
    p.add_argument("--tconf_target", default="cond", choices=["cond", "ref"])
    p.add_argument("--tconf_k", type=int, default=64, help="k-NN size; must reach r_c=2.5 (64 is enough up to rho*~0.95)")
    p.add_argument("--contact_rdf_weight", type=float, default=0.0, help="fine-binned g(r) loss on r in [0.8,1.5] (not used in the paper)")
    p.add_argument("--tconf_start_epoch", type=int, default=30)
    p.add_argument("--tconf_warmup_epochs", type=int, default=30)
    p.add_argument("--energy_match", type=int, default=0, help="1 = repulsion term matched to the reference value instead of minimised (not used in the paper)")
    p.add_argument("--sk_weight", type=float, default=0.0, help="weight of the low-k S(k) matching loss (0 = off; not used in the paper)")
    p.add_argument("--sk_kmax", type=float, default=2.0, help="largest |k| (1/sigma) in the S(k) loss")
    p.add_argument("--u_weight", type=float, default=0.0, help="weight of the U/N matching loss (0 = off)")
    p.add_argument("--tconf_huber", type=float, default=0.0, help="Huber delta on log(T_conf/T*) in the T_conf loss; 0 = squared error")
    p.add_argument("--u_ramp", default="rdf", choices=["rdf", "tconf"], help="warm-up of the U/N term: same as the rdf term or the T_conf ramp")
    p.add_argument("--smooth_floor", type=int, default=0,
                   help="1 = linear continuation below r_floor in the repulsion/force terms, keeping gradients (not used in the paper)")
    p.add_argument("--init_ckpt", default="", help="initialise weights from a checkpoint (fresh optimizer and LR schedule)")
    p.add_argument("--select_by", default="phys", choices=["phys", "val_fm"],
                   help="checkpoint used for the final evaluation: 'phys' = min |T_conf/T*-1| + rdf_rmse on the tracked "
                        "validation configurations (best_phys.pt); 'val_fm' = min validation FM loss (best_fm.pt)")

    # training
    p.add_argument("--max_epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # loss-spike protection (see train_one_epoch)
    p.add_argument("--spike_factor", type=float, default=10.0,
                   help="reject a sample whose loss exceeds this multiple of the running median, BEFORE backward()")
    p.add_argument("--spike_window", type=int, default=100,
                   help="number of recent losses required before the spike guard activates")
    p.add_argument("--accum_steps", type=int, default=4)
    p.add_argument("--fm_reps", type=int, default=2)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--val_subset", type=int, default=0)

    # evaluation / metric logging
    p.add_argument("--run_name", default="run")
    p.add_argument("--n_eval", type=int, default=4)
    p.add_argument("--metric_steps", type=int, default=40)
    p.add_argument("--eval_solvers", default="")

    # per-epoch tracking
    p.add_argument("--metric_every", type=int, default=1)
    p.add_argument("--track_n_eval", type=int, default=2)
    p.add_argument("--track_steps", type=int, default=20)
    p.add_argument("--track_solver", default="euler", choices=["euler", "rk4"])
    p.add_argument("--plot_every", type=int, default=0)

    # data
    p.add_argument("--train_path", default="data/train_data.pkl", help="pickled list of (N,6) arrays (positions, velocities)")
    p.add_argument("--val_path", default="data/val_data.pkl")
    p.add_argument("--mean_file", default="checkpoints/mean.npy")
    p.add_argument("--std_file", default="checkpoints/std.npy")
    p.add_argument("--n_train_scenarios", type=int, default=5, help="random subset of training configurations (0 = use all)")
    p.add_argument("--n_val_scenarios", type=int, default=5, help="random subset of validation configurations (0 = use all)")
    p.add_argument("--save_used_data", type=int, default=1, choices=[0, 1],
                   help="1: pickle the exact (post-subsampling) train/val scenario lists to "
                        "out_dir/used_{train,val}_data.pkl; 0: skip")

    # misc
    p.add_argument("--out_dir", default="runs/fm_run0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--accelerator", default="auto")
    p.add_argument("--resume", default="")

    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = select_device(args.accelerator)
    print("device:", device)

    # ==================================================================================================================
    # 1) Load training and validation data
    # ==================================================================================================================

    print("Loading data ...")
    with open(args.train_path, "rb") as f: all_train = pickle.load(f)
    with open(args.val_path, "rb") as f: all_val = pickle.load(f)

    rng_sub = np.random.default_rng(args.seed)
    if args.n_train_scenarios and args.n_train_scenarios < len(all_train):
        keep = rng_sub.choice(len(all_train), size=args.n_train_scenarios, replace=False)
        all_train = [all_train[i] for i in keep]
    if args.n_val_scenarios and args.n_val_scenarios < len(all_val):
        keep = rng_sub.choice(len(all_val), size=args.n_val_scenarios, replace=False)
        all_val = [all_val[i] for i in keep]

    print(f"  train scenarios: {len(all_train)}  | val scenarios: {len(all_val)}")
    print(f"  particle counts (train): min={min(s.shape[0] for s in all_train)}, "
          f"max={max(s.shape[0] for s in all_train)}")

    # optionally save the (sub-sampled) configurations actually used in this run
    if args.save_used_data:
        used_train_path = os.path.join(args.out_dir, "used_train_data.pkl")
        used_val_path = os.path.join(args.out_dir, "used_val_data.pkl")
        with open(used_train_path, "wb") as f: pickle.dump(all_train, f)
        with open(used_val_path, "wb") as f: pickle.dump(all_val, f)
        print(f"  saved actually-used scenarios -> {used_train_path}, {used_val_path}")


    # normalisation statistics (computed with extra.compute_mean_std)
    mean, std = np.load(args.mean_file).astype(np.float32), np.load(args.std_file).astype(np.float32)
    mean_t, std_t = torch.from_numpy(mean).to(device), torch.from_numpy(std).to(device)

    # ==================================================================================================================
    # 2) Datasets
    # ==================================================================================================================

    train_dataset = MD_dataset(all_train, mean, std, seed=args.seed)
    val_dataset = MD_dataset(all_val, mean, std, seed=args.seed + 1)


    # ==================================================================================================================
    # 3) Model configuration (condition: T*, rho*)
    # ==================================================================================================================
    cfg = dict(
        dim=args.dim, cond_in=2, n_mp=args.n_mp, knn_k=args.knn_k, n_rbf=args.n_rbf, rbf_max=2.5,
        edge_feat=args.edge_feat, time_embed=args.time_embed, learnable_rbf=args.learnable_rbf,
        subtract_mean_velocity=args.subtract_mean_velocity, lj_r_floor=args.lj_r_floor, lj_sigma=args.lj_sigma,
        coupling=args.coupling, hungarian_block=args.hungarian_block, solver=args.solver,
        energy_weight=args.energy_weight, rollout_steps=args.rollout_steps,
        energy_every=args.energy_every, energy_k=args.energy_k,
        energy_r_floor=args.energy_r_floor, energy_r_cut=args.energy_r_cut,
        energy_warmup_epochs=args.energy_warmup_epochs,
        rdf_weight=args.rdf_weight, rdf_k=args.rdf_k, rdf_r_max=args.rdf_r_max,
        rdf_n_bins=args.rdf_n_bins, rdf_bin_sigma=args.rdf_bin_sigma,
        rdf_warmup_epochs=args.rdf_warmup_epochs,
        three_body_weight=args.three_body_weight, three_body_k=args.three_body_k,
        three_body_r_max=args.three_body_r_max, three_body_n_bins=args.three_body_n_bins,
        three_body_n_anchors=args.three_body_n_anchors, three_body_bin_sigma=args.three_body_bin_sigma,
        three_body_anchor_sigma=args.three_body_anchor_sigma,
        three_body_warmup_epochs=args.three_body_warmup_epochs,
        force_mean_weight=args.force_mean_weight, force_w1_weight=args.force_w1_weight,
        force_k=args.force_k, force_r_cut=args.force_r_cut, force_r_floor=args.force_r_floor,
        force_n_q=args.force_n_q, force_warmup_epochs=args.force_warmup_epochs,
        tconf_ratio_weight=args.tconf_ratio_weight, tconf_sep_weight=args.tconf_sep_weight,
        tconf_target=args.tconf_target, tconf_k=args.tconf_k, contact_rdf_weight=args.contact_rdf_weight,
        tconf_start_epoch=args.tconf_start_epoch, tconf_warmup_epochs=args.tconf_warmup_epochs,
        smooth_floor=bool(args.smooth_floor),
        energy_match=bool(args.energy_match), sk_weight=args.sk_weight, sk_kmax=args.sk_kmax, u_weight=args.u_weight,
        u_ramp=args.u_ramp, tconf_huber=args.tconf_huber,
    )

    # save the configuration (needed to rebuild the model from a checkpoint)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump({**cfg, "run_name": args.run_name, "seed": args.seed}, f, indent=2)

    model = build_fm(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.max_epochs)
    n_params = sum(p.numel() for p in model.parameters())
    start_epoch, best = 1, float("inf")

    # optional: initialise weights from a checkpoint, or resume a run (weights, optimizer and scheduler).
    # The loss settings do not change the model parameters, so checkpoints trained with other loss terms can be loaded.
    if args.init_ckpt:
        ck0 = load_checkpoint(args.init_ckpt, model, device)
        print(f"  initialised weights from {args.init_ckpt} (epoch {ck0.get('epoch')}); fresh optimizer and schedule")

    if args.resume and os.path.exists(args.resume):
        try:
            ckpt_d = load_checkpoint(args.resume, model, device, opt, sched)
            start_epoch = int(ckpt_d.get("epoch", 0)) + 1
            best = float(ckpt_d.get("best_val_nll", float("inf")))
            print(f"  resumed from {args.resume} at epoch {start_epoch} (best={best:.4f})")
        except Exception as e:
            print(f"  WARNING: could not resume ({e}). Starting from scratch")

    print(f"  trainable parameters: {n_params:,}")

    # ==================================================================================================================
    # 4) Training and validation
    # ==================================================================================================================
    ckpt = os.path.join(args.out_dir, "best_fm.pt")
    history_path = os.path.join(args.out_dir, "history.csv")
    t_train0 = time.time()

    best_rdf, best_phys = float("inf"), float("inf")
    history_rows = []

    for epoch in range(start_epoch, args.max_epochs + 1):
        t0 = time.time()

        # training
        tr, tr_fm, tr_en, tr_rdf, tr_tb, tr_fmean, tr_fw1, tr_extra = train_one_epoch(model, train_dataset, opt, mean_t, std_t, device, epoch,
                             args.grad_clip, max(args.accum_steps, 1), args.fm_reps, args.log_every,
                             spike_factor=args.spike_factor, spike_window=args.spike_window)

        # validation
        va_fm, va_en, va_rdf, va_tb, va_fmean, va_fw1, va_extra = validate(model, val_dataset, mean_t, std_t, device, args.val_subset)
        lr = opt.param_groups[0]["lr"]

        # log
        print(f"epoch {epoch:03d} [{time.time() - t0:6.1f}s]: "
              f"train_loss={tr:.4f} (fm={tr_fm:.4f} energy={tr_en:.4f} rdf={tr_rdf:.5f} three_body={tr_tb:.5f} "
              f"force_mean={tr_fmean:.5f} force_w1={tr_fw1:.5f})  "
              f"val_fm={va_fm:.4f} val_energy={va_en:.4f} val_rdf={va_rdf:.5f} val_three_body={va_tb:.5f} "
              f"val_force_mean={va_fmean:.5f} val_force_w1={va_fw1:.5f}  lr={lr:.2e}")

        row = {"epoch": epoch, "train_loss": round(tr, 6), "train_fm": round(tr_fm, 6),
               "train_energy": round(tr_en, 6), "train_rdf": round(tr_rdf, 6), "train_three_body": round(tr_tb, 6),
               "train_force_mean": round(tr_fmean, 6), "train_force_w1": round(tr_fw1, 6),
               "val_fm": round(va_fm, 6), "val_energy": round(va_en, 6), "val_rdf": round(va_rdf, 6),
               "val_three_body": round(va_tb, 6), "val_force_mean": round(va_fmean, 6), "val_force_w1": round(va_fw1, 6),
               "lr": lr,
               **{f"train_{k}": round(v, 6) for k, v in tr_extra.items()},
               **{f"val_{k}": round(v, 6) for k, v in va_extra.items()}}

        # every metric_every epochs: physical metrics on a small fixed set of validation configurations
        if args.metric_every and (epoch % args.metric_every == 0 or epoch == args.max_epochs):
            m = compute_metrics(model, val_dataset, mean_t, std_t, device,
                                solver=args.track_solver, n_eval=args.track_n_eval,
                                steps=args.track_steps, seed=args.seed)
            for k in TRACK_KEYS: row[k] = round(m[k], 5)

            best_rdf = min(best_rdf, m["rdf_rmse"])
            phys = abs(m["tconf_ratio_gen"] - 1.0) + m["rdf_rmse"]
            if phys < best_phys:
                best_phys = phys
                save_checkpoint(os.path.join(args.out_dir, "best_phys.pt"), model, opt, sched, epoch, va_fm)
                print(f"  -> saved best_phys (|T_conf/T-1| + rdf_rmse = {phys:.4f}, T_conf/T = {m['tconf_ratio_gen']:.4f})")
            print(f"        [track] rdf_rmse={m['rdf_rmse']:.4f} (best {best_rdf:.4f})  "
                  f"dU={m['dU']:.4f}  E_w1={m['E_w1']:.4f}  "
                  f"min_dist_gen={m['min_dist_gen']:.3f}  overlap_gen={m['overlap_gen']:.4f}")

        append_history(history_path, row, HISTORY_COLUMNS)
        history_rows.append(row)

        # progress plot
        if args.plot_every and (epoch % args.plot_every == 0 or epoch == args.max_epochs):
            plot_progress(args.out_dir, epoch, history_rows, model, val_dataset, mean_t, std_t,
                         device, solver=args.track_solver, n_eval=args.track_n_eval, steps=args.track_steps, seed=args.seed)

        ckpt_i = os.path.join(args.out_dir, f"model_{epoch}.pt")
        save_checkpoint(ckpt_i, model, opt, sched, epoch, va_fm)
        # best checkpoint by validation FM loss
        if va_fm < best:
            best = va_fm
            save_checkpoint(ckpt, model, opt, sched, epoch, best)
            print(f"  -> saved best (val_fm={best:.4f})")

        sched.step()
    train_time_s = time.time() - t_train0
    print(f"per-epoch history -> {history_path}")


    # ==================================================================================================================
    # 5) Final evaluation on validation configurations
    # ==================================================================================================================

    # load the selected checkpoint (best_phys.pt by default)
    if args.select_by == "phys" and os.path.exists(os.path.join(args.out_dir, "best_phys.pt")):
        ckpt = os.path.join(args.out_dir, "best_phys.pt")
    if os.path.exists(ckpt):
        try:
            load_checkpoint(ckpt, model, device, opt, sched)
            print(f"  loaded {os.path.basename(ckpt)} for evaluation (select_by={args.select_by})")
        except Exception as e:
            print(f"  WARNING: could not reload best ({e}). Evaluating last weights from the training loop ...")

    eval_solvers = [s for s in args.eval_solvers.split(",") if s] or [args.solver]
    base_row = dict(
        run_name=args.run_name, coupling=args.coupling, edge_feat=args.edge_feat,
        time_embed=args.time_embed, learnable_rbf=args.learnable_rbf,
        subtract_mean_velocity=args.subtract_mean_velocity,
        energy_weight=args.energy_weight, rdf_weight=args.rdf_weight, three_body_weight=args.three_body_weight,
        n_params=n_params, epochs=args.max_epochs,
        train_time_s=round(train_time_s, 1), best_val_loss=round(best, 5),
        metric_steps=args.metric_steps,
    )
    rows = []
    print("\nComputing validation data metrics ...")
    for sv in eval_solvers:
        m = compute_metrics(model, val_dataset, mean_t, std_t, device, solver=sv,
                            n_eval=args.n_eval, steps=args.metric_steps, seed=args.seed)
        row = {**base_row, "solver": sv, **m}
        rows.append(row)
        print(f"  [{sv:<8}] rdf_rmse={m['rdf_rmse']:.4f}  dU={m['dU']:.4f}  "
              f"E_w1={m['E_w1']:.4f}  min_dist_gen={m['min_dist_gen']:.3f} "
              f"(ref {m['min_dist_ref']:.3f})  overlap_gen={m['overlap_gen']:.4f}")
    write_metrics(args.out_dir, rows)
    print(f"metrics -> {os.path.join(args.out_dir, 'metrics.json')}")

if __name__ == "__main__":
    main()
