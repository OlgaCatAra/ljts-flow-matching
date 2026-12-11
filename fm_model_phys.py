"""
Conditional flow-matching model for truncated and shifted Lennard-Jones (LJTS) fluids.

Contents
  - periodic k-nearest-neighbour graph construction
  - block-local optimal-transport coupling on Morton-sorted particles
  - differentiable physics-informed auxiliary losses (repulsion, g(r), sliced three-body correlation,
    force magnitude, configurational temperature, potential energy)
  - periodic E(3)-equivariant graph neural network (EGNN) for the velocity field
  - ConditionalFlowMatch: training loss, ODE integration and sampling

All quantities are in reduced LJ units (epsilon = sigma = m = 1). Positions are in a cubic periodic box of side L.
"""
import math
import os
import itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

def _all_cpus():
    """Number of CPUs this process may use: the union of the affinity masks of all its threads. With OMP_PROC_BIND,
    the main thread alone is pinned to one core (see _process_cpus)."""
    try:
        cpus = set()
        for tid in os.listdir("/proc/self/task"):
            try:
                cpus |= os.sched_getaffinity(int(tid))
            except OSError:
                pass
        return len(cpus) or os.cpu_count()
    except (OSError, AttributeError):
        return os.cpu_count()


# numba fixes its maximum number of threads at import, from the affinity of the importing thread (one core with
# OMP_PROC_BIND): set it from all CPUs of the process instead, unless the user set it.
os.environ.setdefault("NUMBA_NUM_THREADS", str(max(1, _all_cpus() or 1)))
try:
    import numba          # optional: parallel cell-list k-NN on CPU (otherwise scipy's cKDTree)
except ImportError:
    numba = None


# ======================================================================================================================
# Periodic k-NN graph
# ======================================================================================================================
def knn_min_image(x, L, k):
    """Brute-force periodic k-NN. x: (B,N,3) positions. Returns neighbour indices (B,N,k), detached."""
    B, N, _ = x.shape
    k = min(k, N - 1)
    with torch.no_grad():
        d = x.unsqueeze(2) - x.unsqueeze(1)          # (B,N,N,3)
        d = d - L * torch.round(d / L)
        dist2 = (d * d).sum(-1)
        eye = torch.eye(N, device=x.device, dtype=torch.bool)
        dist2 = dist2.masked_fill(eye.unsqueeze(0), float("inf"))
        return torch.topk(dist2, k, dim=-1, largest=False).indices


def _cell_list_knn_single(x, L, k, r_cell):
    """Exact periodic k-NN for one configuration x: (N,3) in [0,L), using a cell list. Returns (N,k) indices.
    If some particle has fewer than k candidates in its 27 surrounding cells (dilute states), the cell size is
    enlarged and the search repeated; if the box becomes too small for a cell list, brute force is used."""
    device, N = x.device, x.shape[0]
    k_eff = min(k, N - 1)
    while True:
        nc = int(L // r_cell)
        if nc < 3:                                            # box too small for the cell list: brute force
            d = x.unsqueeze(1) - x.unsqueeze(0)
            d = d - L * torch.round(d / L)
            r2 = (d * d).sum(-1)
            r2.fill_diagonal_(float("inf"))
            return torch.topk(r2, k_eff, dim=-1, largest=False).indices
        cs = L / nc
        cell = torch.floor(x / cs).long() % nc                # (N,3) cell coordinates
        cid = (cell[:, 0] * nc + cell[:, 1]) * nc + cell[:, 2]   # (N,) flat cell id
        ncell = nc ** 3
        order = torch.argsort(cid)
        cid_sorted = cid[order]
        counts = torch.bincount(cid, minlength=ncell)
        starts = torch.cumsum(counts, 0) - counts
        maxpc = int(counts.max().item())
        within = torch.arange(N, device=device) - starts[cid_sorted]
        table = torch.full((ncell, maxpc), -1, dtype=torch.long, device=device)
        table[cid_sorted, within] = order                     # (ncell, maxpc), padded with -1
        offs = torch.tensor([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1)
                             for c in (-1, 0, 1)], device=device)               # (27,3)
        nbr = (cell.unsqueeze(1) + offs.unsqueeze(0)) % nc     # (N,27,3)
        ncid = (nbr[..., 0] * nc + nbr[..., 1]) * nc + nbr[..., 2]               # (N,27)
        cand = table[ncid].reshape(N, -1)                     # (N, 27*maxpc) candidates
        if cand.shape[1] >= k_eff:
            valid = cand >= 0
            self_m = cand == torch.arange(N, device=device).unsqueeze(1)
            d = x.unsqueeze(1) - x[cand.clamp(min=0)]             # (N, C, 3)
            d = d - L * torch.round(d / L)
            r2 = (d * d).sum(-1).masked_fill(~valid | self_m, float("inf"))
            vals, knn = torch.topk(r2, k_eff, dim=1, largest=False)
            if bool(torch.isfinite(vals).all()):              # every particle has k real neighbours
                return torch.gather(cand, 1, knn)             # (N,k) original indices
        r_cell = r_cell * 1.35                                # too few candidates somewhere: larger cells, retry


# k-NN backend for CPU tensors (all exact; they differ only in the order of equidistant neighbours).
#   "numba" : cell-list search compiled with numba, parallel over particles (see _numba_knn_single). The default;
#             without numba installed it raises an error (no silent fallback).
#   "kdtree": periodic k-d tree (scipy's cKDTree). The tree is built serially; the queries are split into chunks and
#             run on a persistent thread pool (cKDTree.query releases the GIL, but the Python code around it does not,
#             which limits scaling). scipy's own workers= argument is not used: it starts new threads on every call.
#   "cell"  : the original brute-force / cell-list path (as used in training, which ran on GPU). It builds
#             (N, 27 * max_per_cell) candidate tensors (about 90x more candidate pairs than graph edges for k = 8 and
#             r_cell = 2.5); that work is memory-bandwidth bound and does not scale with the number of threads.
#   n_workers        : threads for the k-NN; None = torch.get_num_threads()
#   chunks_per_worker: chunks per worker, for load balance ("kdtree")
#   min_chunk        : minimum number of queries per chunk ("kdtree"; bounds the per-chunk overhead for small N)
#   cell_occupancy   : mean number of particles per cell ("numba")
KNN = {"cpu_backend": "numba", "n_workers": None, "chunks_per_worker": 2,
       "min_chunk": 1024, "cell_occupancy": 3.0}
_KNN_POOL = {"pool": None, "size": 0}


def _process_cpus():
    """CPUs used by this process: the union of the affinity masks of all its threads, or None if unknown.
    With OMP_PROC_BIND set, the OpenMP runtime pins every thread, including the main thread, to one place, and a
    new thread inherits the mask of the thread that creates it; pool threads would then all share one core."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    cpus = set()
    try:
        for tid in os.listdir("/proc/self/task"):
            try:
                cpus |= os.sched_getaffinity(int(tid))
            except OSError:
                pass
    except OSError:
        return None
    return cpus or None


def _knn_pool(n):
    if _KNN_POOL["size"] != n:
        if _KNN_POOL["pool"] is not None:
            _KNN_POOL["pool"].shutdown(wait=True)
        cpus = _process_cpus()
        init = (lambda: os.sched_setaffinity(0, cpus)) if cpus else None
        _KNN_POOL["pool"] = ThreadPoolExecutor(max_workers=n, thread_name_prefix="knn", initializer=init)
        _KNN_POOL["size"] = n
        _KNN_POOL["cpus"] = len(cpus) if cpus else None    # CPUs the pool threads may run on (diagnostics)
    return _KNN_POOL["pool"]


def _kdtree_knn_single(x, L, k):
    """Exact periodic k-NN for one configuration x: (N,3) on the CPU. Returns (N,k) indices sorted by distance."""
    N = x.shape[0]
    k_eff = min(k, N - 1)
    xt = torch.remainder(x.detach().to(torch.float64), L)
    xt = torch.where(xt >= L, torch.zeros_like(xt), xt)  # remainder can round up to exactly L; cKDTree needs [0, L)
    xn = xt.numpy()
    with torch.profiler.record_function("knn::tree_build"):   # labels make the scipy time visible in profiles
        tree = cKDTree(xn, boxsize=L, balanced_tree=False, compact_nodes=False)  # fastest build, near-uniform data
    nb = np.empty((N, k_eff + 1), dtype=np.int64)

    def query(s, e):  # cKDTree.query releases the GIL; keep the GIL-holding work per chunk minimal
        nb[s:e] = tree.query(xn[s:e], k=k_eff + 1)[1].reshape(e - s, k_eff + 1)

    n_workers = KNN["n_workers"] or torch.get_num_threads()
    n_chunks = max(1, min(n_workers * KNN["chunks_per_worker"], N // KNN["min_chunk"]))
    with torch.profiler.record_function("knn::query"):
        if n_workers <= 1 or n_chunks == 1:
            query(0, N)
        else:
            bounds = [N * i // n_chunks for i in range(n_chunks + 1)]
            list(_knn_pool(n_workers).map(query, bounds[:-1], bounds[1:]))  # list() re-raises worker exceptions

    # Remove the particle itself: normally the first entry (distance 0). With coincident particles another index
    # can come first, and the particle can even be missing from its own list (then the farthest is dropped).
    out = torch.from_numpy(nb)[:, 1:].contiguous()            # parallel copy
    for r in np.flatnonzero(nb[:, 0] != np.arange(N)):         # rare
        row = nb[r]
        out[r] = torch.from_numpy(row[row != r][:k_eff])
    return out.to(x.device)


if numba is not None:
    @numba.njit(cache=True)
    def _nb_cell_sort(xn, L, nc):
        """Counting sort of the particles xn (N,3) in [0, L) into nc^3 cells. Returns the particle order, the start
        of each cell in it (nc^3 + 1), and the positions in that order."""
        N = xn.shape[0]
        w = L / nc
        cid = np.empty(N, np.int64)
        start = np.zeros(nc * nc * nc + 1, np.int64)
        for i in range(N):
            c0 = min(int(xn[i, 0] / w), nc - 1)
            c1 = min(int(xn[i, 1] / w), nc - 1)
            c2 = min(int(xn[i, 2] / w), nc - 1)
            cid[i] = (c0 * nc + c1) * nc + c2
            start[cid[i] + 1] += 1
        for c in range(nc * nc * nc):
            start[c + 1] += start[c]
        fill = start[:-1].copy()
        order = np.empty(N, np.int64)
        xs = np.empty((N, 3))
        for i in range(N):
            p = fill[cid[i]]
            fill[cid[i]] += 1
            order[p] = i
            xs[p, 0] = xn[i, 0]
            xs[p, 1] = xn[i, 1]
            xs[p, 2] = xn[i, 2]
        return order, start, xs

    @numba.njit(parallel=True, cache=True)
    def _nb_knn(xs, order, start, L, nc, k, out):
        """k nearest neighbours (excluding the particle itself) of all particles, cell-sorted (see _nb_cell_sort).
        Each particle scans shells of cells around its own (s = 0, 1, ...: the cells at Chebyshev distance s) and
        stops once its k-th distance is at most the distance to the boundary of the cube of cells scanned so far:
        no unscanned particle can be closer. If the next shell would wrap around the box onto cells already scanned,
        it scans all particles instead. Writes out[i] (original indices, sorted by distance; ties: first found)."""
        N = xs.shape[0]
        w = L / nc
        half = 0.5 * L
        n_chunks = (N + 255) // 256
        for ch in numba.prange(n_chunks):
            bd = np.empty(k)
            bi = np.empty(k, np.int64)
            for p in range(ch * 256, min(N, ch * 256 + 256)):
                x0, x1, x2 = xs[p, 0], xs[p, 1], xs[p, 2]
                c0 = min(int(x0 / w), nc - 1)
                c1 = min(int(x1 / w), nc - 1)
                c2 = min(int(x2 / w), nc - 1)
                for m in range(k):
                    bd[m] = np.inf
                    bi[m] = -1
                s = 0
                q_lo, q_hi = 0, N
                while True:
                    brute = 2 * s + 1 > nc                    # shells would wrap: scan all particles once
                    if brute:
                        for m in range(k):
                            bd[m] = np.inf
                            bi[m] = -1
                        q_lo, q_hi = 0, N
                    for a in range(-s, s + 1):
                        for b in range(-s, s + 1):
                            for c in range(-s, s + 1):
                                if brute:                     # one pass over all particles
                                    if a != -s or b != -s or c != -s:
                                        continue
                                elif max(abs(a), max(abs(b), abs(c))) != s:
                                    continue
                                else:
                                    cell = ((((c0 + a) % nc) * nc + (c1 + b) % nc) * nc + (c2 + c) % nc)
                                    q_lo, q_hi = start[cell], start[cell + 1]
                                for q in range(q_lo, q_hi):
                                    if q == p:
                                        continue
                                    d0 = xs[q, 0] - x0
                                    d1 = xs[q, 1] - x1
                                    d2 = xs[q, 2] - x2
                                    if d0 > half:
                                        d0 -= L
                                    elif d0 < -half:
                                        d0 += L
                                    if d1 > half:
                                        d1 -= L
                                    elif d1 < -half:
                                        d1 += L
                                    if d2 > half:
                                        d2 -= L
                                    elif d2 < -half:
                                        d2 += L
                                    r2 = d0 * d0 + d1 * d1 + d2 * d2
                                    if r2 < bd[k - 1]:        # insert, keeping bd sorted
                                        m = k - 1
                                        while m > 0 and bd[m - 1] > r2:
                                            bd[m] = bd[m - 1]
                                            bi[m] = bi[m - 1]
                                            m -= 1
                                        bd[m] = r2
                                        bi[m] = q
                    if brute or 2 * s + 1 == nc:              # all particles seen
                        break
                    # distance from the particle to the boundary of the scanned cube of cells, minus a margin for
                    # rounding in the cell assignment
                    g = min(min(x0 - (c0 - s) * w, (c0 + s + 1) * w - x0),
                            min(min(x1 - (c1 - s) * w, (c1 + s + 1) * w - x1),
                                min(x2 - (c2 - s) * w, (c2 + s + 1) * w - x2))) - 1e-9 * L
                    if g > 0 and bd[k - 1] <= g * g:
                        break
                    s += 1
                i = order[p]
                for m in range(k):
                    out[i, m] = order[bi[m]]


_NUMBA_CPUS = {}


def _numba_knn_single(x, L, k):
    """Exact periodic k-NN for one configuration x: (N,3) on the CPU with the numba cell-list kernel.
    Returns (N,k) indices sorted by distance."""
    N = x.shape[0]
    k_eff = min(k, N - 1)
    xt = torch.remainder(x.detach().to(torch.float64), L)
    xn = torch.where(xt >= L, torch.zeros_like(xt), xt).numpy()     # remainder can round up to exactly L
    nc = max(1, int(L / (KNN["cell_occupancy"] * L ** 3 / N) ** (1 / 3)))
    out = np.empty((N, k_eff), dtype=np.int64)
    # numba starts its thread pool in the first numba.set_num_threads or parallel call, and the pool (TBB in
    # particular) sizes and places its workers from the affinity of the calling thread; with OMP_PROC_BIND the main
    # thread is pinned to one core. Widen it to all CPUs of the process before any numba call, and restore it after.
    if "cpus" not in _NUMBA_CPUS:
        _NUMBA_CPUS["cpus"] = _process_cpus()
    cpus = _NUMBA_CPUS["cpus"]
    old = os.sched_getaffinity(0) if cpus else None
    if cpus:
        os.sched_setaffinity(0, cpus)
    try:
        n = min(KNN["n_workers"] or torch.get_num_threads(), numba.config.NUMBA_NUM_THREADS)
        numba.set_num_threads(max(1, n))
        with torch.profiler.record_function("knn::cell_sort"):
            order, start, xs = _nb_cell_sort(xn, float(L), nc)
        with torch.profiler.record_function("knn::numba"):
            _nb_knn(xs, order, start, float(L), nc, k_eff, out)
    finally:
        if cpus:
            os.sched_setaffinity(0, old)
    return torch.from_numpy(out).to(x.device)


def build_knn(x, L, k, r_cell=2.5, brute_below=1200):
    """Neighbour graph (B,N,k). On CPU: see KNN. Otherwise: brute force for small N, cell list for large N."""
    B, N, _ = x.shape
    with torch.no_grad():
        if x.device.type == "cpu" and KNN["cpu_backend"] == "numba":
            if numba is None:
                raise ImportError("The CPU k-NN backend 'numba' (fm_model_phys.KNN['cpu_backend']) needs numba: "
                                  "install it (pip install numba), or set KNN['cpu_backend'] = 'kdtree' (slower).")
            return torch.stack([_numba_knn_single(x[b], L, k) for b in range(B)], 0)
        if x.device.type == "cpu" and KNN["cpu_backend"] == "kdtree":
            return torch.stack([_kdtree_knn_single(x[b], L, k) for b in range(B)], 0)
        if N <= brute_below:
            return knn_min_image(x, L, k)
        return torch.stack([_cell_list_knn_single(x[b], L, k, r_cell)
                            for b in range(B)], 0)


# ======================================================================================================================
# Particle coupling (Morton codes + block-local Hungarian assignment)
# ======================================================================================================================
def _morton_code(xf, bits=10):
    """xf: (N,3) fractional coordinates in [0,1) -> (N,) interleaved-bit (Z-order) keys."""
    q = torch.clamp((xf * (1 << bits)).long(), 0, (1 << bits) - 1)
    code = torch.zeros(xf.shape[0], dtype=torch.long, device=xf.device)
    for b in range(bits):
        for d in range(3):
            code = code | (((q[:, d] >> b) & 1) << (3 * b + d))
    return code


def ot_align(x0, x1, L, mode="sort", block_size=32):
    """Reorder x1 (data) so that x1[b,i] is paired with x0[b,i] (prior sample).

    mode='sort'      : pairing by Morton rank only, O(N log N).
    mode='hungarian' : block-local Hungarian (used in the paper). Both point sets are Morton-sorted and split into
                       consecutive blocks of `block_size` particles; within each pair of blocks an exact
                       minimum-cost assignment is computed. Cost O(N log N + N * block_size^2).
    """
    B = x0.shape[0]
    out = torch.empty_like(x1)
    for b in range(B):
        o0 = torch.argsort(_morton_code((x0[b] / L) % 1.0))
        o1 = torch.argsort(_morton_code((x1[b] / L) % 1.0))
        x0_sorted, x1_sorted = x0[b][o0], x1[b][o1]

        if mode == "hungarian":
            N = x0_sorted.shape[0]
            aligned_sorted = torch.empty_like(x1_sorted)
            for start in range(0, N, block_size):
                end = min(start + block_size, N)
                blk_x0, blk_x1 = x0_sorted[start:end], x1_sorted[start:end]
                d = blk_x0.unsqueeze(1) - blk_x1.unsqueeze(0)
                d = d - L * torch.round(d / L)
                cost = (d * d).sum(-1).detach().cpu().numpy()
                r, c = linear_sum_assignment(cost)  # square block -> r is just arange
                c_t = torch.as_tensor(c, device=x1.device)
                aligned_sorted[start:end] = blk_x1[c_t]
            aligned = torch.empty_like(x1[b])
            aligned[o0] = aligned_sorted
        else:  # "sort": pure Morton-rank pairing
            aligned = torch.empty_like(x1[b])
            aligned[o0] = x1_sorted
        out[b] = aligned
    return out


def sinusoidal(t, dim):
    """t: (B,) in [0,1] -> (B, dim) sinusoidal features."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / max(half - 1, 1))
    ang = t[:, None] * freqs[None, :] * (2 * math.pi)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


# ======================================================================================================================
# Module-level options (set by build_fm)
# ======================================================================================================================
# SMOOTH_FLOOR: if on, functions of r^2 clamped at r_floor^2 are continued below the floor by their first-order
#   Taylor expansion, so that close pairs keep a non-zero gradient (not used in the paper: off).
# ENERGY_MATCH: if on, the repulsion term is matched to its value in the reference configuration instead of
#   minimised (not used in the paper: off).
# SK: optional low-k structure-factor loss, added to the g(r) term (not used in the paper: weight 0).
# UMATCH: potential-energy (U/N) matching loss, L_U in the paper.
SMOOTH_FLOOR = {"on": False}
ENERGY_MATCH = {"on": False, "beta": 0.05}
SK = {"w": 0.0, "kmax": 2.0}
UMATCH = {"w": 0.0, "beta": 0.02, "ramp": "rdf"}


# ======================================================================================================================
# Low-k structure factor (optional, not used)
# ======================================================================================================================
_KCACHE = {}


def _kvecs(L, kmax, device, dtype):
    key = (round(L, 6), kmax, str(device), str(dtype))
    if key in _KCACHE:
        return _KCACHE[key]
    n = int(kmax * L / (2 * math.pi)) + 1
    ks = []
    for nx, ny, nz in itertools.product(range(-n, n + 1), range(-n, n + 1), range(0, n + 1)):
        if nz == 0 and (ny < 0 or (ny == 0 and nx <= 0)):
            continue
        k = [2 * math.pi / L * v for v in (nx, ny, nz)]
        if sum(c * c for c in k) ** 0.5 <= kmax + 1e-9:
            ks.append(k)
    k = torch.tensor(ks, device=device, dtype=dtype)
    out = (k, torch.round(k.norm(dim=1) * 1000) / 1000)
    _KCACHE[key] = out
    return out


def sk_shells(x, L, kmax):
    """S(k) = |sum_j exp(i k.r_j)|^2 / N, averaged over |k| shells with 0 < |k| <= kmax."""
    k, km = _kvecs(float(L), kmax, x.device, x.dtype)
    ph = x @ k.T                                                   # (B,N,K)
    S = (torch.cos(ph).sum(1) ** 2 + torch.sin(ph).sum(1) ** 2) / x.shape[1]   # (B,K)
    sh = torch.unique(km)
    return torch.stack([S[:, km == v].mean() for v in sh])


# ======================================================================================================================
# Short-range repulsion (L_E)
# ======================================================================================================================
def _c1_below(fun, r2, rf2):
    """fun(r2) for r2 >= rf2. Below rf2: clamped (default) or, with SMOOTH_FLOOR on, the first-order Taylor
    expansion fun(rf2) + fun'(rf2) (r2 - rf2)."""
    if not SMOOTH_FLOOR["on"]:
        return fun(r2.clamp(min=rf2))
    h = 1e-4 * rf2
    rf = torch.tensor(rf2, dtype=torch.float64)
    f0 = float(fun(rf))
    df = float((fun(rf + h) - fun(rf - h)) / (2 * h))
    above = fun(r2.clamp(min=rf2))
    below = f0 + df * (r2 - rf2)
    return torch.where(r2 >= rf2, above, below)


def repulsive_penalty(x, L, k=12, r_floor=0.75, r_cut=1.0):
    """Mean of sum_{r_ij < r_cut} r_ij^-12 per particle (r clamped at r_floor). Penalises close pairs."""
    B, N, _ = x.shape
    idx = build_knn(x, L, k)                        # (B,N,k) topology, no gradient
    bidx = torch.arange(B, device=x.device).view(B, 1, 1)
    xj = x[bidx, idx]                                # (B,N,k,3) differentiable gather
    d = x.unsqueeze(2) - xj
    d = d - L * torch.round(d / L)
    r2 = (d * d).sum(-1)                             # (B,N,k)
    rep12 = _c1_below(lambda q: (1.0 / q) ** 6, r2, r_floor ** 2)
    rep = torch.where(r2 < r_cut ** 2, rep12, torch.zeros_like(rep12))
    return rep.sum(dim=(1, 2)).mean() / N


# ======================================================================================================================
# Differentiable (soft-binned) radial distribution function (L_g)
# ======================================================================================================================
def soft_rdf_from_knn(x, L, k=40, r_max=2.0, n_bins=40, bin_sigma=0.04):
    """g(r) up to r_max from the k nearest neighbours, with Gaussian soft binning (width bin_sigma).
    Returns bin centres (n_bins,) and g (B, n_bins)."""
    B, N, _ = x.shape
    idx = build_knn(x, L, k)                          # (B,N,k) topology, no gradient
    bidx = torch.arange(B, device=x.device).view(B, 1, 1)
    xj = x[bidx, idx]                                  # (B,N,k,3)
    d = x.unsqueeze(2) - xj
    d = d - L * torch.round(d / L)
    r = torch.linalg.norm(d, dim=-1)                   # (B,N,k) differentiable

    edges = torch.linspace(0.0, r_max, n_bins + 1, device=x.device, dtype=x.dtype)
    centers = 0.5 * (edges[1:] + edges[:-1])            # (n_bins,)

    valid = (r > 1e-6) & (r < r_max)                    # (B,N,k)
    w = torch.exp(-0.5 * ((r.unsqueeze(-1) - centers) / bin_sigma) ** 2)  # (B,N,k,n_bins) soft binning
    w = w * valid.unsqueeze(-1)
    hist = w.sum(dim=(1, 2))                            # (B,n_bins)

    shell = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)  # (n_bins,)
    rho = N / (L ** 3)
    norm = N * rho * shell                              # ideal-gas ordered-pair count
    g = hist / norm.unsqueeze(0)
    return centers, g


# ======================================================================================================================
# Differentiable sliced three-body correlation (L_3b)
# g(r) does not constrain angular correlations between neighbours, which contribute to the force distribution.
# For triples (i, j, k) of a particle and two of its neighbours, the distribution of r_jk is compared at randomly
# chosen anchor values of (r_ij, r_ik).
# ======================================================================================================================
def get_3body_triples(x, L, k=10):
    """Distances (r12, r13, r23) of all triples formed by a particle and two of its k nearest neighbours."""
    B, N, _ = x.shape
    idx = build_knn(x, L, k)                              # (B,N,k) topology, no gradient
    bidx = torch.arange(B, device=x.device).view(B, 1, 1)
    xj = x[bidx, idx]                                      # (B,N,k,3) differentiable gather

    d = x.unsqueeze(2) - xj
    d = d - L * torch.round(d / L)
    r = torch.linalg.norm(d, dim=-1)                       # (B,N,k) distance i -> neighbour

    d_jk = xj.unsqueeze(3) - xj.unsqueeze(2)                # (B,N,k,k,3)
    d_jk = d_jk - L * torch.round(d_jk / L)
    r_jk = torch.linalg.norm(d_jk, dim=-1)                  # (B,N,k,k)

    iu, ju = torch.triu_indices(k, k, offset=1, device=x.device)
    r12 = r[:, :, iu].reshape(B, -1)
    r13 = r[:, :, ju].reshape(B, -1)
    r23 = r_jk[:, :, iu, ju].reshape(B, -1)

    r12, r13 = torch.cat([r12, r13], dim=1), torch.cat([r13, r12], dim=1)
    r23 = torch.cat([r23, r23], dim=1)
    return r12, r13, r23


def soft_sliced_3body(r12, r13, r23, anchors, n_bins=10, r_max=2.0, bin_sigma=0.1, anchor_sigma=0.1):
    """Soft-binned distribution of r23 for triples near each anchor (r12, r13). anchors: (B,M,2).
    Returns normalised profiles (B,M,n_bins) and bin centres."""
    device = r12.device
    edges = torch.linspace(0, r_max, n_bins + 1, device=device, dtype=r12.dtype)
    centers = 0.5 * (edges[1:] + edges[:-1])

    r12a = anchors[..., 0].unsqueeze(-1)   # (B,M,1)
    r13a = anchors[..., 1].unsqueeze(-1)
    w_anchor = torch.exp(-0.5 * (((r12a - r12.unsqueeze(1)) / anchor_sigma) ** 2
                                + ((r13a - r13.unsqueeze(1)) / anchor_sigma) ** 2))   # (B,M,n_triples)
    w_bin = torch.exp(-0.5 * ((r23.unsqueeze(-1) - centers) / bin_sigma) ** 2)        # (B,n_triples,n_bins)

    profiles = torch.bmm(w_anchor, w_bin)                   # (B,M,n_bins)
    row_sums = profiles.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    profiles = profiles / row_sums * n_bins
    return profiles, centers


# ======================================================================================================================
# Differentiable per-particle force magnitude (L_FRMS, L_W1)
# ======================================================================================================================
def soft_force_from_knn(x, L, k=12, r_cut=2.5, r_floor=0.75):
    """|F_i| (B,N) from the LJ pair force over the k nearest neighbours (r clamped at r_floor). Differentiable in x."""
    B, N, _ = x.shape
    idx = build_knn(x, L, k)
    bidx = torch.arange(B, device=x.device).view(B, 1, 1)
    xj = x[bidx, idx]                                       # (B,N,k,3)
    d = x.unsqueeze(2) - xj
    d = d - L * torch.round(d / L)
    r2 = (d * d).sum(-1)                                    # (B,N,k)
    mask = r2 < r_cut ** 2
    fs = _c1_below(lambda q: 24.0 * (2 * (1.0 / q) ** 6 - (1.0 / q) ** 3) / q, r2, r_floor ** 2)
    f_scalar = torch.where(mask, fs, torch.zeros_like(fs))
    F_vec = (f_scalar.unsqueeze(-1) * d).sum(dim=2)          # (B,N,3)
    F_i = torch.linalg.norm(F_vec, dim=-1)                   # (B,N)
    return F_i


def _sorted_quantile_w1(a, b, n_q=64):
    """Quantile approximation of the Wasserstein-1 distance between two 1D distributions."""
    qs = torch.linspace(0.0, 1.0, n_q, device=a.device, dtype=a.dtype)
    qa = torch.quantile(a, qs)
    qb = torch.quantile(b, qs)
    return (qa - qb).abs().mean()


# ======================================================================================================================
# LJTS potential energy (L_U) and configurational temperature (L_Tconf)
#   T_conf = sum_i |F_i|^2 / sum_i lap_i U     (Rugh 1997; Butler et al. 1998)
# The k-NN list must reach r_c = 2.5 (k = 64 is sufficient up to rho* ~ 0.95). The Laplacian includes the
# delta-function term at r_c that arises from the shifted (discontinuous-force) potential.
# ======================================================================================================================
def lj_energy_per_particle(x, L, k=64, r_cut=2.5, r_clamp=0.6):
    """LJTS potential energy per particle, U/N (B,), from the k nearest neighbours. Differentiable in x."""
    B, N, _ = x.shape
    idx = build_knn(x, L, k)
    bidx = torch.arange(B, device=x.device).view(B, 1, 1)
    d = x.unsqueeze(2) - x[bidx, idx]
    d = d - L * torch.round(d / L)
    r2 = (d * d).sum(-1)
    inv6 = (1.0 / r2.clamp(min=r_clamp ** 2)) ** 3
    shift = 4.0 * (r_cut ** -12 - r_cut ** -6)
    u = torch.where(r2 < r_cut ** 2, 4.0 * (inv6 * inv6 - inv6) - shift, torch.zeros_like(r2))
    return 0.5 * u.sum(dim=(1, 2)) / N


def lj_tconf_terms(x, L, k=64, r_cut=2.5, r_clamp=0.6, delta_dr=0.05):
    """Returns sum_i |F_i|^2 / N, sum_i lap_i U / N (both (B,)) and the fraction of particles whose k-th neighbour
    lies beyond r_cut (sanity check that k is large enough)."""
    B, N, _ = x.shape
    idx = build_knn(x, L, k)
    bidx = torch.arange(B, device=x.device).view(B, 1, 1)
    xj = x[bidx, idx]                                        # (B,N,k,3) differentiable gather
    d = x.unsqueeze(2) - xj
    d = d - L * torch.round(d / L)
    r2 = (d * d).sum(-1)
    mask = r2 < r_cut ** 2
    r2c = r2.clamp(min=r_clamp ** 2)
    inv2 = 1.0 / r2c
    inv6 = inv2 ** 3
    s = torch.where(mask, (48.0 * inv6 * inv6 - 24.0 * inv6) * inv2, torch.zeros_like(r2))
    F = (s.unsqueeze(-1) * d).sum(2)                         # (B,N,3)
    sumF2 = (F * F).sum(dim=(1, 2)) / N                      # (B,)
    lap = torch.where(mask, 528.0 * inv6 * inv6 * inv2 - 120.0 * inv6 * inv2, torch.zeros_like(r2)).sum(dim=(1, 2)) / N
    with torch.no_grad():
        du_rc = -48.0 * r_cut ** -13 + 24.0 * r_cut ** -7
        n_shell = (mask & (r2 >= (r_cut - delta_dr) ** 2)).float().sum(dim=(1, 2)) / N
        frac_reached = (r2[..., -1] >= r_cut ** 2).float().mean()
    lap = lap - du_rc * n_shell / delta_dr
    return sumF2, lap, frac_reached


# ======================================================================================================================
# Base distribution
# ======================================================================================================================
def uniform_prior(B, N, L, device, dtype=torch.float32, generator=None):
    return torch.rand(B, N, 3, device=device, dtype=dtype, generator=generator) * L


# ======================================================================================================================
# EGNN velocity field  v_theta(x, t, cond)
# ======================================================================================================================
# Without autograd, the edge computations of each layer can run in blocks of this many consecutive particles
# (0 = one block, the default). With k = 8 and dim = 64, a block of 16384 particles has about 34 MB of temporaries,
# which can stay in cache through the whole edge MLP instead of streaming 400+ MB tensors through main memory
# (N = 200k). Whether this pays off depends on the machine (it is slower on an Apple M4); results are identical.
EGNN_BLOCK = {"particles": 0}

# Row-chunked GEMMs for sampling on CPU. All products in the EGNN are tall and narrow ([N*k or N, <=128] x [<=128, 64]).
# MKL threads a single such GEMM poorly: on a dual EPYC 75F3, [1.6M,64]x[64,64] runs at ~0.9 TFLOP/s on 64 threads,
# barely faster than on 16. Split into one block of rows per thread, the same product runs as a batched GEMM that MKL
# parallelises over the blocks: ~2.6-3.3 TFLOP/s on 64 threads. "on": use it; "min_rows": minimum rows per block.
ROW_GEMM = {"on": True, "min_rows": 256}


def _rows_mm(x, w_t, out=None, accumulate=False):
    """x (M,K) @ w_t (K,N) for tall x, as a batched GEMM over one block of rows per thread (see ROW_GEMM).
    accumulate=True adds the product to out in place. Use without autograd only."""
    M, K = x.shape
    P = min(torch.get_num_threads(), M // ROW_GEMM["min_rows"])
    if not ROW_GEMM["on"] or x.device.type != "cpu" or P <= 1:
        if out is None:
            return torch.mm(x, w_t)
        return out.addmm_(x, w_t) if accumulate else torch.mm(x, w_t, out=out)
    x = x.contiguous()
    w_t = w_t.contiguous()
    if out is None:
        out = x.new_empty(M, w_t.shape[1])
    q = M // P
    m0 = P * q
    xb, ob, wb = x[:m0].view(P, q, K), out[:m0].view(P, q, -1), w_t.expand(P, K, -1)
    if accumulate:
        ob.baddbmm_(xb, wb)
    else:
        torch.bmm(xb, wb, out=ob)
    if m0 < M:  # remaining rows (fewer than P)
        if accumulate:
            out[m0:].addmm_(x[m0:], w_t)
        else:
            torch.mm(x[m0:], w_t, out=out[m0:])
    return out


def _linear(x, lin, inplace):
    """lin(x) for x (..., in): row-chunked GEMM plus bias when sampling (inplace), the module itself otherwise."""
    if not inplace:
        return lin(x)
    y = _rows_mm(x.reshape(-1, x.shape[-1]), lin.weight.T)
    if lin.bias is not None:
        y.add_(lin.bias)
    return y.view(*x.shape[:-1], -1)


class EGNNField(nn.Module):
    def __init__(self, hidden_features_dim=96, cond_in=2, n_mp=4, k=24, n_rbf=16, rbf_max=2.5,
                 edge_feat="rbf", time_embd="sinusoidal", learn_rbf=False,
                 substract_mean_v=False, lj_r_floor=0.4, lj_sigma=1.0):
        super().__init__()

        self.hidden_features_dim = hidden_features_dim  # size of each node's hidden features
        self.cond_in = cond_in                          # size of the condition vector: 2 -> (T*, rho*)
        self.k = k                                      # number of graph neighbours
        self.n_mp = n_mp                                # number of message-passing layers

        assert edge_feat in ("rbf", "dist2", "dist", "rbf_dist2", "lj", "rbf_lj")
        assert time_embd in ("sinusoidal", "linear")
        self.edge_feat = edge_feat
        self.time_embd = time_embd
        self.substract_mean_v = substract_mean_v
        self.lj_r_floor = float(lj_r_floor)   # clamp radius for the 1/r^6, 1/r^12 edge features
        self.lj_sigma = float(lj_sigma)       # LJ sigma in reduced units

        edge_dist_dim = {"rbf": n_rbf, "dist2": 1, "dist": 1, "rbf_dist2": n_rbf + 1, "lj": 2, "rbf_lj": n_rbf + 2}[edge_feat]

        # Gaussian radial basis functions
        self.rbf_w = rbf_max / n_rbf
        if learn_rbf:
            self.rbf_c = nn.Parameter(torch.linspace(0.0, rbf_max, n_rbf))
            self.log_rbf_w = nn.Parameter(torch.log(torch.tensor(float(self.rbf_w))))
        else:
            self.register_buffer("rbf_c", torch.linspace(0.0, rbf_max, n_rbf))
            self.register_buffer("log_rbf_w", torch.log(torch.tensor(float(self.rbf_w))))
        self.learn_rbf = learn_rbf

        # Time embedding phi_t
        dim_in_time = hidden_features_dim if time_embd == "sinusoidal" else 1
        self.t_mlp = nn.Sequential(nn.Linear(dim_in_time, hidden_features_dim),
                                   nn.SiLU(),
                                   nn.Linear(hidden_features_dim, hidden_features_dim))

        # Condition embedding phi_c
        self.c_mlp = nn.Sequential(nn.Linear(cond_in, hidden_features_dim),
                                   nn.SiLU(),
                                   nn.Linear(hidden_features_dim, hidden_features_dim))

        # Initial node features phi_0
        self.node0 = nn.Sequential(nn.Linear(2 * hidden_features_dim, hidden_features_dim),
                                   nn.SiLU(),
                                   nn.Linear(hidden_features_dim, hidden_features_dim))

        # Per message-passing layer:
        #   edge_msg      phi_e: [h_i, h_j, edge features] -> message m_ij
        #   scalar_weight phi_d: m_ij -> scalar weight of the displacement vector (velocity contribution)
        #   update_feat   phi_h: [h_i, aggregated messages] -> residual node update
        #   msg_gate      phi_m: m_ij -> gate in (0,1) for message aggregation
        self.edge_msg = nn.ModuleList()
        self.scalar_weight = nn.ModuleList()
        self.update_feat = nn.ModuleList()
        self.msg_gate = nn.ModuleList()

        for _ in range(n_mp):
            self.edge_msg.append(nn.Sequential(
                nn.Linear(2 * hidden_features_dim + edge_dist_dim, hidden_features_dim),
                nn.SiLU(),
                nn.Linear(hidden_features_dim, hidden_features_dim),
                nn.SiLU()))

            self.scalar_weight.append(nn.Linear(hidden_features_dim, 1))

            self.update_feat.append(nn.Sequential(
                nn.Linear(2 * hidden_features_dim, hidden_features_dim),
                nn.LayerNorm(hidden_features_dim),
                nn.SiLU(),
                nn.Linear(hidden_features_dim, hidden_features_dim)))

            self.msg_gate.append(nn.Linear(hidden_features_dim, 1))

    def _rbf(self, dist):
        w = torch.exp(self.log_rbf_w)
        return torch.exp(-((dist.unsqueeze(-1) - self.rbf_c) ** 2) / (2 * w ** 2))

    def _lj_feat(self, dist):
        r = dist.clamp(min=self.lj_r_floor) / self.lj_sigma
        inv6 = (1.0 / r) ** 6
        inv12 = inv6 * inv6
        return torch.stack([torch.log1p(inv6), torch.log1p(inv12)], dim=-1)

    def _edge_feat(self, dist):
        if self.edge_feat == "rbf": return self._rbf(dist)
        if self.edge_feat == "dist2": return (dist ** 2).unsqueeze(-1)
        if self.edge_feat == "dist": return dist.unsqueeze(-1)
        if self.edge_feat == "lj": return self._lj_feat(dist)
        if self.edge_feat == "rbf_lj": return torch.cat([self._rbf(dist), self._lj_feat(dist)], dim=-1)
        return torch.cat([self._rbf(dist), (dist ** 2).unsqueeze(-1)], dim=-1)  # rbf_dist2 (used in the paper)

    def _time_feat(self, t):
        if self.time_embd == "sinusoidal": return self.t_mlp(sinusoidal(t, self.hidden_features_dim))
        return self.t_mlp(t.unsqueeze(-1))  # linear input (used in the paper)

    def forward(self, x, t, cond, L):
        """x: (B,N,3) positions, t: (B,) flow time, cond: (B,2) = (T*, rho*), L: box length. Returns v: (B,N,3).

        Computed in a rearranged but mathematically equivalent form (same parameters):
          - the first linear layer of each edge MLP, W [h_i, h_j, e_ij] + b, is split as
            (W_i h_i + b) + (W_j h)_j + W_e e_ij: the node terms are computed once per particle and gathered, so the
            (B,N,k,2*dim+n_edge) concatenation is never formed;
          - the geometry (d_ij, |d_ij|, edge features) is computed once per call, since x is fixed within a call;
          - neighbour rows are gathered with index_select (whole rows; on CPU much faster than t[bidx, idx]);
          - without autograd, W_e e_ij is accumulated in place into the gathered W_j h_j by the matrix product;
          - scalar_weight and msg_gate are evaluated with one matrix product with two outputs; in the last layer the
            node update (msg_gate, update_feat) is skipped, since it does not affect v, and the gate column is
            replaced by zeros (a one-column product runs as a single-threaded matrix-vector product in MKL);
          - without autograd (sampling), activations and the gate product are applied in place, the matrix products
            run as row-chunked batched GEMMs on CPU (ROW_GEMM), and the edge computations can run in blocks of
            EGNN_BLOCK["particles"] particles, so that their temporaries stay in cache.
        Particles and configurations are flattened to B*N rows; edges of particle r are rows r*k ... r*k + k-1."""
        B, N, _ = x.shape
        BN, D = B * N, self.hidden_features_dim
        inplace = not torch.is_grad_enabled()
        idx = build_knn(x, L, self.k)  # (B,N,k) neighbours
        kk = idx.shape[-1]
        flat = (idx + N * torch.arange(B, device=x.device).view(B, 1, 1)).reshape(-1)   # rows of (B*N, .) tensors

        # geometry, fixed within one call
        d = x.reshape(BN, 1, 3) - x.reshape(BN, 3).index_select(0, flat).view(BN, kk, 3)   # (B*N,k,3)
        d = d - L * torch.round(d / L)                          # minimum image
        dist = torch.linalg.norm(d, dim=-1)                     # (B*N,k)
        direction = d / (dist.unsqueeze(-1) + 1.0)              # (x_i - x_j) / (d_ij + 1)
        ef = self._edge_feat(dist).reshape(BN * kk, -1)         # (B*N*k, n_edge)

        temb = self._time_feat(t)      # (B, dim)
        cemb = self.c_mlp(cond)        # (B, dim)

        # identical initial features for all particles: embedding of flow time + thermodynamic state
        g = (temb + cemb).unsqueeze(1)                          # (B,1,dim)
        h = self.node0(torch.cat([g, torch.zeros_like(g)], dim=-1)).expand(B, N, D).reshape(BN, D)

        blk = EGNN_BLOCK["particles"] if inplace else 0
        blocks = [(s, min(s + blk, BN)) for s in range(0, BN, blk)] if 0 < blk < BN else [(0, BN)]

        v = torch.zeros_like(x).reshape(BN, 3)  # velocity accumulator
        for l in range(self.n_mp):
            lin1 = self.edge_msg[l][0]
            last = l == self.n_mp - 1

            # node terms of the first edge layer, for all particles: W_i h_i + b and W_j h_j
            if inplace:
                h_i = _rows_mm(h, lin1.weight[:, :D].T).add_(lin1.bias)     # (B*N, dim)
                h_j = _rows_mm(h, lin1.weight[:, D:2 * D].T)                 # (B*N, dim), rows gathered per edge
            else:
                h_i = torch.addmm(lin1.bias, h, lin1.weight[:, :D].T)
                h_j = torch.mm(h, lin1.weight[:, D:2 * D].T)

            # scalar_weight and msg_gate in one product with two outputs. The node update of the last layer does not
            # affect v, so its gate is not needed there: a zero column keeps the product at two outputs.
            w_s, b_s = self.scalar_weight[l].weight, self.scalar_weight[l].bias
            w_g, b_g = ((torch.zeros_like(w_s), torch.zeros_like(b_s)) if last
                        else (self.msg_gate[l].weight, self.msg_gate[l].bias))
            w_h, b_h = torch.cat([w_s, w_g], dim=0), torch.cat([b_s, b_g], dim=0)

            if len(blocks) == 1:
                dv, m_agg = self._edge_block(l, 0, BN, h_i, h_j, flat, ef, direction, w_h, b_h, last, inplace)
            else:
                dv = v.new_empty(BN, 3)
                m_agg = None if last else h.new_empty(BN, D)
                for s, e in blocks:
                    dv_b, m_b = self._edge_block(l, s, e, h_i, h_j, flat, ef, direction, w_h, b_h, last, inplace)
                    dv[s:e] = dv_b
                    if not last:
                        m_agg[s:e] = m_b
            v = v + dv

            if not last:  # residual node update
                u = torch.cat([h, m_agg], dim=-1)
                if inplace:  # update_feat = Linear, LayerNorm, SiLU, Linear, with row-chunked GEMMs
                    lin_a, norm, act, lin_b = self.update_feat[l]
                    h = h + _linear(act(norm(_linear(u, lin_a, True))), lin_b, True)
                else:
                    h = h + self.update_feat[l](u)

            if self.substract_mean_v:  # zero-mean projection, per configuration
                v = (v.view(B, N, 3) - v.view(B, N, 3).mean(dim=1, keepdim=True)).reshape(BN, 3)

        return v.view(B, N, 3)

    def _edge_block(self, l, s, e, h_i, h_j, flat, ef, direction, w_h, b_h, last, inplace):
        """Edge MLP of layer l for the particles (rows) s:e. Returns their velocity contribution (e-s, 3) and,
        unless last, their gated message sums (e-s, dim)."""
        F_ = torch.nn.functional
        D, kk = h_i.shape[1], direction.shape[1]
        lin1, lin2 = self.edge_msg[l][0], self.edge_msg[l][2]
        W_e = lin1.weight[:, 2 * D:].T                          # (n_edge, dim)
        pre = h_j.index_select(0, flat[s * kk:e * kk])          # ((e-s)*k, dim) W_j h_j, new tensor
        if inplace:
            pre = _rows_mm(ef[s * kk:e * kk], W_e, out=pre, accumulate=True)
            pre = pre.view(e - s, kk, D).add_(h_i[s:e].unsqueeze(1))
            m = F_.silu(_linear(F_.silu(pre, inplace=True), lin2, True), inplace=True)    # (e-s, k, dim) messages
            heads = _rows_mm(m.view(-1, D), w_h.T).add_(b_h).view(e - s, kk, -1)          # (e-s, k, 2)
        else:
            pre = torch.addmm(pre, ef[s * kk:e * kk], W_e).view(e - s, kk, D) + h_i[s:e].unsqueeze(1)
            m = F_.silu(lin2(F_.silu(pre)))
            heads = F_.linear(m, w_h, b_h)

        # equivariant velocity contribution: scalar weight times (x_i - x_j) / (d_ij + 1)
        dv = (heads[..., :1] * direction[s:e]).sum(dim=1)
        if last:
            return dv, None
        gate = torch.sigmoid(heads[..., 1:])
        return dv, (m.mul_(gate) if inplace else gate * m).sum(dim=1)


# ======================================================================================================================
# Conditional flow-matching wrapper
# ======================================================================================================================
class ConditionalFlowMatch(nn.Module):
    def __init__(self, dim=96, cond_in=2, n_mp=4, k=24, n_rbf=16, rbf_max=2.5, edge_feat="rbf",
                 time_embd="sinusoidal", learnable_rbf=False, subtract_mean_v=False, lj_r_floor=0.4, lj_sigma=1.0,
                 coupling="independent", hungarian_block=32,
                 solver="euler", energy_weight=0.0, rollout_steps=6, energy_every=4, energy_k=12,
                 energy_r_floor=0.75, energy_r_cut=1.0, energy_warmup_epochs=0,
                 rdf_weight=0.0, rdf_k=40, rdf_r_max=2.0, rdf_n_bins=40, rdf_bin_sigma=0.04, rdf_warmup_epochs=0,
                 three_body_weight=0.0, three_body_k=10, three_body_r_max=2.0, three_body_n_bins=10,
                 three_body_n_anchors=20, three_body_bin_sigma=0.1, three_body_anchor_sigma=0.1, three_body_warmup_epochs=0,
                 force_mean_weight=0.0, force_w1_weight=0.0, force_k=12, force_r_cut=2.5, force_r_floor=0.75,
                 force_n_q=64, force_warmup_epochs=0,
                 tconf_ratio_weight=0.0, tconf_sep_weight=0.0, tconf_k=64, tconf_target="cond",
                 tconf_start_epoch=0, tconf_warmup_epochs=0,
                 contact_rdf_weight=0.0, contact_rdf_k=24, contact_r_min=0.8, contact_r_max=1.5,
                 contact_n_bins=120, contact_bin_sigma=0.008,
                 tconf_r_clamp=0.6, tconf_huber=0.0, smooth_floor=False):

        super().__init__()

        self.velocity_field = EGNNField(hidden_features_dim=dim, cond_in=cond_in, n_mp=n_mp, k=k, n_rbf=n_rbf, rbf_max=rbf_max,
                                        edge_feat=edge_feat, time_embd=time_embd, learn_rbf=learnable_rbf,
                                        substract_mean_v=subtract_mean_v,
                                        lj_r_floor=lj_r_floor, lj_sigma=lj_sigma)

        assert coupling in ("independent", "ot", "hungarian")  # "hungarian" = block-local Hungarian, see ot_align
        assert solver in ("euler", "rk4")

        self._epoch = 0
        self.coupling = coupling
        self.hungarian_block = int(hungarian_block)
        self.solver = solver
        self.subtract_mean_v = subtract_mean_v

        # Differentiable rollout shared by all auxiliary losses, evaluated every `energy_every` loss calls
        self.rollout_steps = int(rollout_steps)
        self.energy_every = max(1, int(energy_every))

        # Short-range repulsion (L_E)
        self.energy_weight = float(energy_weight)
        self.energy_k = int(energy_k)
        self.energy_r_floor = float(energy_r_floor)
        self.energy_r_cut = float(energy_r_cut)
        self.energy_warmup_epochs = int(energy_warmup_epochs)

        # g(r) matching (L_g)
        self.rdf_weight = float(rdf_weight)
        self.rdf_k = int(rdf_k)
        self.rdf_r_max = float(rdf_r_max)
        self.rdf_n_bins = int(rdf_n_bins)
        self.rdf_bin_sigma = float(rdf_bin_sigma)
        self.rdf_warmup_epochs = int(rdf_warmup_epochs)

        # Sliced three-body matching (L_3b)
        self.three_body_weight = float(three_body_weight)
        self.three_body_k = int(three_body_k)
        self.three_body_r_max = float(three_body_r_max)
        self.three_body_n_bins = int(three_body_n_bins)
        self.three_body_n_anchors = int(three_body_n_anchors)
        self.three_body_bin_sigma = float(three_body_bin_sigma)
        self.three_body_anchor_sigma = float(three_body_anchor_sigma)
        self.three_body_warmup_epochs = int(three_body_warmup_epochs)

        # Force-magnitude matching: RMS (L_FRMS) and distribution shape (L_W1)
        self.force_mean_weight = float(force_mean_weight)
        self.force_w1_weight = float(force_w1_weight)
        self.force_k = int(force_k)
        self.force_r_cut = float(force_r_cut)
        self.force_r_floor = float(force_r_floor)
        self.force_n_q = int(force_n_q)
        self.force_warmup_epochs = int(force_warmup_epochs)

        # Configurational temperature (L_Tconf)
        #   ratio term: (log T_conf_gen - log T_target)^2, or a Huber penalty with delta = tconf_huber
        #   sep term (optional): (log <|F|^2>_gen/ref)^2 + (log <lap U>_gen/ref)^2
        self.tconf_ratio_weight = float(tconf_ratio_weight)
        self.tconf_sep_weight = float(tconf_sep_weight)
        self.tconf_k = int(tconf_k)
        assert tconf_target in ("cond", "ref")
        self.tconf_target = tconf_target          # target: conditioning T* ('cond') or T_conf of the reference ('ref')
        self.tconf_start_epoch = int(tconf_start_epoch)
        self.tconf_warmup_epochs = int(tconf_warmup_epochs)
        self.tconf_r_clamp = float(tconf_r_clamp)
        self.tconf_huber = float(tconf_huber)

        # Optional fine-binned g(r) loss in the contact region (not used in the paper: weight 0)
        self.contact_rdf_weight = float(contact_rdf_weight)
        self.contact_rdf_k = int(contact_rdf_k)
        self.contact_r_min, self.contact_r_max = float(contact_r_min), float(contact_r_max)
        self.contact_n_bins, self.contact_bin_sigma = int(contact_n_bins), float(contact_bin_sigma)

        SMOOTH_FLOOR["on"] = bool(smooth_floor)

        self._loss_calls = 0

    # ---- warm-up schedules w_a(n) -----------------------------------------------------------------------------------
    def _tconf_ramp_now(self):
        # 0 before tconf_start_epoch, then linear to 1 over tconf_warmup_epochs
        if self._epoch < self.tconf_start_epoch:
            return 0.0
        if self.tconf_warmup_epochs <= 0:
            return 1.0
        return min(1.0, (self._epoch - self.tconf_start_epoch + 1) / float(self.tconf_warmup_epochs))

    def set_epoch(self, epoch):
        self._epoch = int(epoch)

    def _energy_weight_now(self):
        if self.energy_warmup_epochs <= 0:
            return self.energy_weight
        ramp = min(1.0, self._epoch / float(self.energy_warmup_epochs))
        return self.energy_weight * ramp

    def _rdf_weight_now(self):
        if self.rdf_warmup_epochs <= 0:
            return self.rdf_weight
        ramp = min(1.0, self._epoch / float(self.rdf_warmup_epochs))
        return self.rdf_weight * ramp

    def _three_body_weight_now(self):
        if self.three_body_warmup_epochs <= 0:
            return self.three_body_weight
        ramp = min(1.0, self._epoch / float(self.three_body_warmup_epochs))
        return self.three_body_weight * ramp

    def _force_ramp_now(self):
        if self.force_warmup_epochs <= 0:
            return 1.0
        return min(1.0, self._epoch / float(self.force_warmup_epochs))

    def _sample_prior(self, B, N, L, device, dtype=torch.float32, cond=None):
        return uniform_prior(B, N, L, device, dtype)

    # ---- training loss ----------------------------------------------------------------------------------------------
    def loss(self, x1_frac, cond, L):
        """x1_frac: (B,N,3) reference positions in fractional coordinates [0,1), cond: (B,2), L: box length.
        Returns the total loss and a dict with the individual terms and their current weights."""
        x1 = x1_frac * L
        B, N, _ = x1.shape
        x0 = self._sample_prior(B, N, L, x1.device, x1.dtype, cond=cond)  # prior sample

        if self.coupling != "independent":
            with torch.no_grad():
                mode = "hungarian" if self.coupling == "hungarian" else "sort"
                x1 = ot_align(x0, x1, L, mode=mode, block_size=self.hungarian_block)

        t = torch.rand(B, device=x1.device)
        u = x1 - x0                              # target velocity
        u = u - L * torch.round(u / L)           # minimum image
        xt = (x0 + t[:, None, None] * u) % L     # straight-line interpolation, wrapped into the box

        if self.subtract_mean_v: u = u - u.mean(dim=1, keepdim=True)  # remove global translation

        v = self.velocity_field(xt, t, cond, L)
        fm_loss = ((v - u) ** 2).mean()          # flow-matching loss

        # ---- auxiliary physics losses on a shared differentiable rollout --------------------------------------------
        aux_loss = x1.new_zeros(())
        rdf_loss = x1.new_zeros(())
        tb_loss = x1.new_zeros(())
        force_mean_loss = x1.new_zeros(())
        force_w1_loss = x1.new_zeros(())
        w = self._energy_weight_now()
        rw = self._rdf_weight_now()
        tbw = self._three_body_weight_now()
        framp = self._force_ramp_now()
        fmw = self.force_mean_weight * framp
        fw1w = self.force_w1_weight * framp
        tramp = self._tconf_ramp_now()
        trw = self.tconf_ratio_weight * tramp
        tsw = self.tconf_sep_weight * tramp
        tconf_ratio_loss = x1.new_zeros(())
        tconf_sep_loss = x1.new_zeros(())
        tconf_ratio_val = x1.new_zeros(())
        crw = self.contact_rdf_weight * tramp
        contact_loss = x1.new_zeros(())
        due = self.training and (self._loss_calls % self.energy_every == 0)
        if not self.training:
            due = True
        self._loss_calls += int(self.training)

        if (w > 0.0 or rw > 0.0 or tbw > 0.0 or fmw > 0.0 or fw1w > 0.0 or trw > 0.0 or tsw > 0.0 or crw > 0.0) and due:
            x0_e = self._sample_prior(B, N, L, x1.device, x1.dtype, cond=cond)
            x_gen = self._integrate(x0_e, cond, L, self.rollout_steps, solver=self.solver)

            if w > 0.0:
                aux_loss = repulsive_penalty(x_gen, L, k=self.energy_k, r_floor=self.energy_r_floor, r_cut=self.energy_r_cut)
                if ENERGY_MATCH["on"]:
                    with torch.no_grad():
                        p_ref = repulsive_penalty(x1, L, k=self.energy_k, r_floor=self.energy_r_floor, r_cut=self.energy_r_cut)
                    rel = (aux_loss - p_ref) / p_ref.clamp(min=1e-3)
                    aux_loss = torch.nn.functional.smooth_l1_loss(rel, torch.zeros_like(rel), beta=ENERGY_MATCH["beta"])

            if rw > 0.0:
                with torch.no_grad():
                    _, g_ref = soft_rdf_from_knn(x1, L, k=self.rdf_k, r_max=self.rdf_r_max, n_bins=self.rdf_n_bins, bin_sigma=self.rdf_bin_sigma)
                _, g_gen = soft_rdf_from_knn(x_gen, L, k=self.rdf_k, r_max=self.rdf_r_max, n_bins=self.rdf_n_bins, bin_sigma=self.rdf_bin_sigma)
                rdf_loss = ((g_gen - g_ref) ** 2).mean()
                if SK["w"] > 0:
                    with torch.no_grad():
                        s_ref = sk_shells(x1, L, SK["kmax"])
                    s_gen = sk_shells(x_gen, L, SK["kmax"])
                    rdf_loss = rdf_loss + (SK["w"] / max(self.rdf_weight, 1e-12)) * ((torch.log(s_gen + 1e-4) - torch.log(s_ref + 1e-4)) ** 2).mean()

            if tbw > 0.0:
                with torch.no_grad():
                    r12_ref, r13_ref, r23_ref = get_3body_triples(x1, L, k=self.three_body_k)
                    n_triples = r12_ref.shape[1]
                    # random anchors, different for every batch element and call
                    anchor_idx = torch.stack([torch.randperm(n_triples, device=x1.device)[:self.three_body_n_anchors] for _ in range(B)])
                    bidx2 = torch.arange(B, device=x1.device).unsqueeze(1)
                    anchors = torch.stack([r12_ref[bidx2, anchor_idx], r13_ref[bidx2, anchor_idx]], dim=-1)  # (B,M,2)
                    prof_ref, _ = soft_sliced_3body(r12_ref, r13_ref, r23_ref, anchors,
                                                    n_bins=self.three_body_n_bins, r_max=self.three_body_r_max,
                                                    bin_sigma=self.three_body_bin_sigma,
                                                    anchor_sigma=self.three_body_anchor_sigma)

                r12_gen, r13_gen, r23_gen = get_3body_triples(x_gen, L, k=self.three_body_k)
                prof_gen, _ = soft_sliced_3body(r12_gen, r13_gen, r23_gen, anchors,
                                                n_bins=self.three_body_n_bins, r_max=self.three_body_r_max,
                                                bin_sigma=self.three_body_bin_sigma,
                                                anchor_sigma=self.three_body_anchor_sigma)
                tb_loss = ((prof_gen - prof_ref) ** 2).mean()

            if fmw > 0.0 or fw1w > 0.0:
                with torch.no_grad():
                    F_ref = soft_force_from_knn(x1, L, k=self.force_k, r_cut=self.force_r_cut, r_floor=self.force_r_floor)
                F_gen = soft_force_from_knn(x_gen, L, k=self.force_k, r_cut=self.force_r_cut, r_floor=self.force_r_floor)

                if fmw > 0.0:
                    rms_ref = torch.sqrt((F_ref ** 2).mean())
                    rms_gen = torch.sqrt((F_gen ** 2).mean())
                    force_mean_loss = torch.nn.functional.smooth_l1_loss(rms_gen, rms_ref)
                if fw1w > 0.0:
                    force_w1_loss = _sorted_quantile_w1(F_gen.reshape(-1), F_ref.reshape(-1), n_q=self.force_n_q)

            if crw > 0.0:
                kw = dict(k=self.contact_rdf_k, r_max=self.contact_r_max, n_bins=self.contact_n_bins,
                          bin_sigma=self.contact_bin_sigma)
                with torch.no_grad():
                    rc_, gc_ref = soft_rdf_from_knn(x1, L, **kw)
                _, gc_gen = soft_rdf_from_knn(x_gen, L, **kw)
                sel = rc_ >= self.contact_r_min
                contact_loss = ((gc_gen[:, sel] - gc_ref[:, sel]) ** 2).mean()

            if trw > 0.0 or tsw > 0.0 or not self.training:
                f2_gen, lap_gen, _ = lj_tconf_terms(x_gen, L, k=self.tconf_k, r_clamp=self.tconf_r_clamp)
                tc_gen = f2_gen / lap_gen                                   # per-sample T_conf (B,)
                tconf_ratio_val = (tc_gen / cond[:, 0]).mean().detach()
                with torch.no_grad():
                    f2_ref, lap_ref, _ = lj_tconf_terms(x1, L, k=self.tconf_k, r_clamp=self.tconf_r_clamp)
                if self.tconf_target == "cond":
                    t_target = cond[:, 0]
                else:
                    t_target = f2_ref / lap_ref
                dlog = torch.log(tc_gen) - torch.log(t_target)
                if self.tconf_huber > 0.0:
                    tconf_ratio_loss = torch.nn.functional.huber_loss(dlog, torch.zeros_like(dlog), delta=self.tconf_huber)
                else:
                    tconf_ratio_loss = (dlog ** 2).mean()
                tconf_sep_loss = ((torch.log(f2_gen / f2_ref)) ** 2 + (torch.log(lap_gen / lap_ref)) ** 2).mean()

        # Potential-energy matching (L_U). Its weight follows either the g(r) warm-up ('rdf') or the T_conf ramp
        # ('tconf', used in the paper), so it never reaches full weight before the structural terms.
        umatch_loss = x1.new_zeros(())
        if UMATCH["w"] > 0.0 and due and (self.rdf_weight <= 0 or rw > 0) and (UMATCH["ramp"] != "tconf" or tramp > 0):
            if UMATCH["ramp"] == "tconf":
                ramp = tramp
            else:
                ramp = rw / self.rdf_weight if self.rdf_weight > 0 else 1.0
            u_gen = lj_energy_per_particle(x_gen, L)
            with torch.no_grad():
                u_ref = lj_energy_per_particle(x1, L)
            umatch_loss = ramp * torch.nn.functional.smooth_l1_loss(u_gen, u_ref, beta=UMATCH["beta"])

        total = (fm_loss + UMATCH["w"] * umatch_loss + w * aux_loss + rw * rdf_loss + tbw * tb_loss
                 + fmw * force_mean_loss + fw1w * force_w1_loss
                 + trw * tconf_ratio_loss + tsw * tconf_sep_loss + crw * contact_loss)

        return total, {"fm": fm_loss.detach(), "energy": aux_loss.detach(), "rdf": rdf_loss.detach(),
                       "three_body": tb_loss.detach(), "force_mean": force_mean_loss.detach(),
                       "force_w1": force_w1_loss.detach(), "energy_w": w, "rdf_w": rw, "three_body_w": tbw,
                       "force_mean_w": fmw, "force_w1_w": fw1w,
                       "tconf_ratio": tconf_ratio_loss.detach(), "tconf_sep": tconf_sep_loss.detach(),
                       "tconf_ratio_value": tconf_ratio_val, "tconf_w": trw, "tconf_sep_w": tsw,
                       "contact_rdf": contact_loss.detach(), "contact_rdf_w": crw, "umatch": umatch_loss.detach()}

    # ---- ODE integration and sampling -------------------------------------------------------------------------------
    def _integrate(self, x, cond, L, steps, solver=None):
        """Integrate the velocity field from t = 0 to t = 1, wrapping positions into the box after every step."""
        dt = 1.0 / steps
        B = x.shape[0]
        solv = solver or self.solver

        def field(xx, tval):
            t = torch.full((B,), tval, device=x.device)
            return self.velocity_field(xx, t, cond, L)

        for s in range(steps):
            t0 = s * dt
            if solv == "euler":
                k1 = field(x, t0)
                x = (x + dt * k1) % L
            else:  # rk4
                k1 = field(x, t0)
                k2 = field((x + 0.5 * dt * k1) % L, t0 + 0.5 * dt)
                k3 = field((x + 0.5 * dt * k2) % L, t0 + 0.5 * dt)
                k4 = field((x + dt * k3) % L, t0 + dt)
                x = (x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)) % L
        return x

    @torch.no_grad()
    def sample(self, N, cond, L, n_samples=1, steps=10, device=None, solver=None):
        """Generate n_samples configurations of N particles at cond = (T*, rho*) in a box of length L.
        The paper uses steps=10 with the Euler solver. Returns fractional coordinates in [0,1), shape (n_samples,N,3)."""
        device = device or next(self.parameters()).device
        cond = torch.as_tensor(cond, dtype=torch.float32, device=device)
        if cond.dim() == 1:
            cond = cond.unsqueeze(0).expand(n_samples, -1)
        if solver is not None:
            assert solver in ("euler", "rk4")
        x = self._sample_prior(cond.shape[0], N, L, device)
        # Particles are interchangeable: integrate them in Morton (Z-curve) order, so that neighbours are close in
        # memory (faster k-d tree build, queries and neighbour gathers), and restore the original order at the end.
        perm = torch.stack([torch.argsort(_morton_code((x[b] / L) % 1.0)) for b in range(x.shape[0])])
        perm = perm.unsqueeze(-1).expand(-1, -1, 3)
        x = self._integrate(torch.gather(x, 1, perm), cond, L, steps, solver=solver)
        x = torch.empty_like(x).scatter_(1, perm, x)
        return (x / L) % 1.0


def build_fm(cfg):
    """Build a ConditionalFlowMatch model from a config dict (as saved in config.json by run.py)."""
    ENERGY_MATCH["on"] = bool(cfg.get("energy_match", False))
    UMATCH["w"] = float(cfg.get("u_weight", 0.0))
    UMATCH["ramp"] = str(cfg.get("u_ramp", "rdf"))
    SK["w"] = float(cfg.get("sk_weight", 0.0))
    SK["kmax"] = float(cfg.get("sk_kmax", 2.0))
    return ConditionalFlowMatch(
        dim=cfg.get("dim", 96),
        cond_in=cfg.get("cond_in", 2),
        n_mp=cfg.get("n_mp", 4),
        k=cfg.get("knn_k", 24),
        n_rbf=cfg.get("n_rbf", 16),
        rbf_max=cfg.get("rbf_max", 2.5),
        edge_feat=cfg.get("edge_feat", "rbf"),
        time_embd=cfg.get("time_embed", "sinusoidal"),
        learnable_rbf=cfg.get("learnable_rbf", False),
        subtract_mean_v=cfg.get("subtract_mean_velocity", False),
        lj_r_floor=cfg.get("lj_r_floor", 0.4),
        lj_sigma=cfg.get("lj_sigma", 1.0),
        coupling=cfg.get("coupling", "independent"),
        hungarian_block=cfg.get("hungarian_block", 32),
        solver=cfg.get("solver", "euler"),
        energy_weight=cfg.get("energy_weight", 0.0),
        rollout_steps=cfg.get("rollout_steps", 6),
        energy_every=cfg.get("energy_every", 4),
        energy_k=cfg.get("energy_k", 12),
        energy_r_floor=cfg.get("energy_r_floor", 0.75),
        energy_r_cut=cfg.get("energy_r_cut", 1.0),
        energy_warmup_epochs=cfg.get("energy_warmup_epochs", 0),
        rdf_weight=cfg.get("rdf_weight", 0.0),
        rdf_k=cfg.get("rdf_k", 40),
        rdf_r_max=cfg.get("rdf_r_max", 2.0),
        rdf_n_bins=cfg.get("rdf_n_bins", 40),
        rdf_bin_sigma=cfg.get("rdf_bin_sigma", 0.04),
        rdf_warmup_epochs=cfg.get("rdf_warmup_epochs", 0),
        three_body_weight=cfg.get("three_body_weight", 0.0),
        three_body_k=cfg.get("three_body_k", 10),
        three_body_r_max=cfg.get("three_body_r_max", 1.6),
        three_body_n_bins=cfg.get("three_body_n_bins", 10),
        three_body_n_anchors=cfg.get("three_body_n_anchors", 20),
        three_body_bin_sigma=cfg.get("three_body_bin_sigma", 0.1),
        three_body_anchor_sigma=cfg.get("three_body_anchor_sigma", 0.1),
        three_body_warmup_epochs=cfg.get("three_body_warmup_epochs", 0),
        force_mean_weight=cfg.get("force_mean_weight", 0.0),
        force_w1_weight=cfg.get("force_w1_weight", 0.0),
        force_k=cfg.get("force_k", 12),
        force_r_cut=cfg.get("force_r_cut", 2.5),
        force_r_floor=cfg.get("force_r_floor", 0.75),
        force_n_q=cfg.get("force_n_q", 64),
        force_warmup_epochs=cfg.get("force_warmup_epochs", 0),
        tconf_ratio_weight=cfg.get("tconf_ratio_weight", 0.0),
        tconf_sep_weight=cfg.get("tconf_sep_weight", 0.0),
        tconf_k=cfg.get("tconf_k", 64),
        tconf_target=cfg.get("tconf_target", "cond"),
        tconf_start_epoch=cfg.get("tconf_start_epoch", 0),
        tconf_warmup_epochs=cfg.get("tconf_warmup_epochs", 0),
        contact_rdf_weight=cfg.get("contact_rdf_weight", 0.0),
        contact_rdf_k=cfg.get("contact_rdf_k", 24),
        contact_r_min=cfg.get("contact_r_min", 0.8),
        contact_r_max=cfg.get("contact_r_max", 1.5),
        contact_n_bins=cfg.get("contact_n_bins", 120),
        contact_bin_sigma=cfg.get("contact_bin_sigma", 0.008),
        tconf_r_clamp=cfg.get("tconf_r_clamp", 0.6),
        tconf_huber=cfg.get("tconf_huber", 0.0),
        smooth_floor=cfg.get("smooth_floor", False),
    )
