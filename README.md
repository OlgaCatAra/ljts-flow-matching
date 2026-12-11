# ljts-flow-matching

Conditional flow matching for accelerating molecular dynamics equilibration of truncated and shifted Lennard–Jones (LJTS) fluids.

The model generates near-equilibrium particle configurations of homogeneous LJTS liquid, vapour and supercritical regions, conditioned on the reduced temperature and density. 

---

## Contents

- [Overview](#overview)
- [Repository layout](#repository-layout)
- [Training](#training)
- [Training objective](#training-objective)
  - [Flow-matching loss](#flow-matching-loss)
  - [Auxiliary physics losses](#auxiliary-physics-losses)
  - [Warm-up schedule](#warm-up-schedule)

---

## Overview

| Item | Value |
|---|---|
| Potential | LJTS, reduced units ($\varepsilon=\sigma=m=1$), cutoff $r_c = 2.5\sigma$ |
| Condition | $\mathbf{c} = (T^{\ast}, \rho^{\ast})$ |
| Base distribution | uniform in the periodic box $[0,L)^{3N}$, $L=(N/\rho^{\ast})^{1/3}$ |
| Velocity field | periodic, E(3)-style equivariant graph neural network (EGNN) on a $k$-NN graph |
| Particle coupling | block-local Hungarian assignment on Morton-sorted particles |
| Sampler | 10 explicit (forward) Euler steps from $t=0$ to $t=1$, positions wrapped after each step |
| Training data | MD configurations (ls1 mardyn) at 420 state points \in [0.7, 10]$, $\rho^{\ast} \in [0.04, 0.98]$, 10 configurations per state point, $N \gtrsim 5\,000$ |
| Data split | 70 / 15 / 15 % by state point |

## Repository layout

```
.
├── train_model.sh          # SLURM script with the exact training command used
├── run.py
├── fm_model_phys.py
├── extra.py
├── dataset.py
└── data/
└── checkpoints/
    ├── model_490.pt        # trained model (epoch 490, selected by physics metrics)
    ├── config.json         # model and loss configuration of the checkpoint
    ├── mean.npy            # normalisation statistics of the conditioning variables
    └── std.npy

```

## Training

The model was trained with

```bash
sbatch train_model.sh
```

The data, statistics and output folders can be changed through environment variables:

```bash
DATA_DIR=/path/to/data STATS_DIR=checkpoints OUT_DIR=runs/my_model sbatch train_model.sh
```

## Training objective

### Flow-matching loss

With $t\sim\mathcal{U}(0,1)$, the minimum-image displacement $\mathbf{u}=\mathrm{mi}(\mathbf{x}_1-\mathbf{x}_0)$ and the interpolant $\mathbf{x}_t = (\mathbf{x}_0 + t\,\mathbf{u}) \bmod L$, the target velocity is made zero-mean,

```math
\tilde{\mathbf{u}}_i = \mathbf{u}_i - \frac{1}{N}\sum_{j=1}^{N}\mathbf{u}_j ,
```

and the conditional flow-matching loss is

```math
\mathcal{L}_{\mathrm{FM}} = \mathbb{E}_{t,\mathbf{x}_0,\mathbf{x}_1}\left[\frac{1}{3N}\left\|\mathbf{v}_\theta(\mathbf{x}_t,t,\mathbf{c},L) - \tilde{\mathbf{u}}\right\|_F^2\right].
```

### Auxiliary physics losses

The flow-matching loss only supervises the instantaneous velocity field. To constrain the physics of the *generated* configurations, auxiliary losses are evaluated on samples produced by a differentiable rollout from the uniform prior, using the same 10-step Euler sampler as at inference. All auxiliary terms share one rollout, and gradients flow back through it. To limit the cost, the rollout and the auxiliary losses are computed once every 4 loss evaluations (`--energy_every 4`); the flow-matching loss is computed at every step.

The total loss is

```math
\mathcal{L} = \mathcal{L}_{\mathrm{FM}}
 + w_5(n)\left[\lambda_E\mathcal{L}_E + \lambda_g\mathcal{L}_g\right]
 + w_{15}(n)\left[\lambda_{3b}\mathcal{L}_{3b} + \lambda_{F}\mathcal{L}_{F_\mathrm{RMS}} + \lambda_{W}\mathcal{L}_{W_1} + \lambda_T\mathcal{L}_{T_\mathrm{conf}} + \lambda_U\mathcal{L}_U\right],
```

where $w_m(n)$ is a linear warm-up over $m$ epochs (see [below](#warm-up-schedule)). In the following, hats denote quantities of the generated configuration and "ref" the MD reference configuration at the same state point. $\mathcal{N}_k(i)$ is the set of the $k$ nearest periodic neighbours of particle $i$, and $r_{ij}$ the minimum-image distance.

#### 1. Short-range repulsion $\mathcal{L}_E$

Penalises overlapping pairs through the repulsive part of the LJ potential:

```math
\mathcal{L}_E = \frac{1}{N}\sum_i\sum_{j\in\mathcal{N}_{k_E}(i)} \mathbf{1}\!\left[\hat r_{ij} < r_E\right]\,\bar r_{ij}^{\,-12},
\qquad \bar r_{ij} = \max(\hat r_{ij}, r_f),
```

with $k_E=5$, $r_E=1.0\sigma$ and $r_f=0.75\sigma$. This term has no reference value; it is minimised. Because of the clamp at $r_f$, pairs closer than $0.75\sigma$ contribute a constant and receive no gradient from this term.

#### 2. Radial distribution function $\mathcal{L}_g$

A differentiable, soft-binned $g(r)$ with Gaussian kernels of width $s$ on $B$ bins in $[0, r_{\max}]$:

```math
\hat g_b = \frac{\sum_i\sum_{j\in\mathcal{N}_k(i)}\exp\!\left[-\tfrac12\left((\hat r_{ij}-r_b)/s\right)^2\right]}{N\rho\,\tfrac{4\pi}{3}\left(r_{b+1}^3 - r_b^3\right)},
\qquad
\mathcal{L}_g = \frac{1}{B}\sum_{b=1}^{B}\left(\hat g_b - g_b^{\mathrm{ref}}\right)^2 ,
```

with $k=50$, $B=40$, $r_{\max}=2.5\sigma$ and $s=0.03\sigma$. $g^{\mathrm{ref}}$ is computed in the same way on the reference configuration.

#### 3. Three-body correlations $\mathcal{L}_{3b}$

$g(r)$ cannot distinguish configurations with the same pair distances but different bond angles. For each particle $i$ and each pair $\{j,k\}$ of its $k_{3b}=15$ nearest neighbours, a triple $(r_{12}, r_{13}, r_{23}) = (r_{ij}, r_{ik}, r_{jk})$ is formed (both orderings of $r_{12}, r_{13}$ are used). $M=20$ triples of the reference configuration are drawn at random as anchors $a$. For each anchor, the distribution of the third side $r_{23}$, which fixes the angle at particle $i$, is accumulated on $B_{3b}=25$ bins with centres $c_b$ in $[0, 1.6\sigma]$:

```math
P_{ab} = \sum_\tau
\exp\!\left[-\frac{(r_{12}^\tau - r_{12}^a)^2 + (r_{13}^\tau - r_{13}^a)^2}{2\sigma_a^2}\right]
\exp\!\left[-\frac{(r_{23}^\tau - c_b)^2}{2\sigma_b^2}\right],
\qquad
\tilde P_{ab} = \frac{B_{3b}\,P_{ab}}{\sum_{b'}P_{ab'}} ,
```

with $\sigma_a = \sigma_b = 0.03\sigma$. The normalisation keeps only the shape of the conditional distribution. The same anchors are used for the generated and the reference configuration:

```math
\mathcal{L}_{3b} = \frac{1}{M B_{3b}}\sum_{a=1}^{M}\sum_{b=1}^{B_{3b}}\left(\hat{\tilde P}_{ab} - \tilde P_{ab}^{\mathrm{ref}}\right)^2 .
```

#### 4. Forces $\mathcal{L}_{F_\mathrm{RMS}}$ and $\mathcal{L}_{W_1}$

The LJ force on particle $i$ from its $k_F=15$ nearest neighbours is

```math
\mathbf{F}_i = \sum_{j\in\mathcal{N}_{k_F}(i)} \mathbf{1}\!\left[r_{ij} < r_c\right]\frac{48\,\bar r_{ij}^{-12} - 24\,\bar r_{ij}^{-6}}{\bar r_{ij}^{2}}\,(\mathbf{r}_i - \mathbf{r}_j),
\qquad \bar r_{ij} = \max(r_{ij}, 0.75\sigma),
```

with $r_c = 2.5\sigma$. The distance floor of $0.75\sigma$ (a pair force about 8 times the largest pair force in the reference data) leaves physical pairs untouched and keeps the gradient bounded. Two terms are used. With $\mathrm{rms}F = \sqrt{N^{-1}\sum_i |\mathbf{F}_i|^2}$ and the smooth-$L_1$ (Huber) function $h_\beta$ with $\beta = 1$,

```math
\mathcal{L}_{F_\mathrm{RMS}} = h_1\!\left(\mathrm{rms}\hat F - \mathrm{rms}F^{\mathrm{ref}}\right),
\qquad
\mathcal{L}_{W_1} = \frac{1}{Q}\sum_{q=1}^{Q}\left|\hat F_{(q)} - F^{\mathrm{ref}}_{(q)}\right| ,
```

where $F_{(q)}$ are $Q=64$ equally spaced quantiles of the distribution of $|\mathbf{F}_i|$. $\mathcal{L}_{W_1}$ is a sorted-quantile approximation of the Wasserstein-1 distance and is sensitive to the shape of the distribution, for example its high-force tail.

#### 5. Configurational temperature $\mathcal{L}_{T_\mathrm{conf}}$

The configurational temperature (Rugh 1997; Butler et al. 1998; Jepps et al. 2000)

```math
T_\mathrm{conf} = \frac{\sum_i |\nabla_i U|^2}{\sum_i \nabla_i^2 U} = \frac{\sum_i |\mathbf{F}_i|^2}{\sum_i \nabla_i^2 U}
```

equals the kinetic temperature for a Boltzmann-distributed configuration. For the truncated potential the force is discontinuous at $r_c$, so $\nabla^2 U$ contains a $\delta$-shell, approximated by a shell of width $\Delta = 0.05\sigma$:

```math
\sum_i \nabla_i^2 U \approx \sum_i\sum_{j\neq i}\mathbf{1}\!\left[r_{ij} \lt r_c\right]\left(528\,r_{ij}^{-14} - 120\,r_{ij}^{-8}\right) - u'(r_c)\,\frac{n_\mathrm{shell}}{\Delta},
```

with $n_\mathrm{shell} = \sum_{i,j}\mathbf{1}[r_c-\Delta \le r_{ij} \lt r_c]$ and $u'(r_c) = -48\,r_c^{-13} + 24\,r_c^{-7} \gt 0$. $k=64$ neighbours are used so that the sphere of radius $r_c$ is covered at the densities considered. The target is the conditioning temperature $T^{\ast}$, and the loss is a Huber function with threshold $\delta = 0.1$ on the log-ratio:

```math
\mathcal{L}_{T_\mathrm{conf}} = h_{0.1}\!\left(\ln\hat T_\mathrm{conf} - \ln T^{\ast}\right).
```

For a small relative error $\epsilon = \hat T_\mathrm{conf}/T^{\ast} - 1$ this is quadratic in $\epsilon$; for large errors it grows linearly, so the gradient stays bounded.

#### 6. Potential energy $\mathcal{L}_U$

```math
\hat U/N = \frac{1}{2N}\sum_i\sum_{j\in\mathcal{N}_{64}(i)} u_\mathrm{LJTS}(\hat r_{ij}),
\qquad
\mathcal{L}_U = h_{\beta}\!\left(\hat U/N - U^{\mathrm{ref}}/N\right), \quad \beta = 0.02 ,
```

where, for all Huber terms above,

```math
h_\beta(z) = \begin{cases} z^2/(2\beta), & |z| < \beta, \\ |z| - \beta/2, & \text{otherwise.} \end{cases}
```

### Warm-up schedule

All auxiliary terms are active from the first epoch and are ramped up linearly, $w_m(n) = \min(1, n/m)$ for epoch $n = 1, 2, \dots$:

| Terms | Warm-up |
|---|---|
| $\mathcal{L}_E$, $\mathcal{L}_g$ | 5 epochs |
| $\mathcal{L}_{3b}$, $\mathcal{L}_{F_\mathrm{RMS}}$, $\mathcal{L}_{W_1}$, $\mathcal{L}_{T_\mathrm{conf}}$, $\mathcal{L}_U$ | 15 epochs ($\mathcal{L}_U$ follows the $T_\mathrm{conf}$ ramp) |

The flow-matching term therefore dominates at the start. The coarse terms (overlaps and $g(r)$) come in first, and the terms on angles, forces and energetics follow. Switching all terms on at full weight from the start led to unstable training.
