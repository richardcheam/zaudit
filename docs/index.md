# zaudit

**CPU-first, simulator-free, architecture-agnostic diagnostics for self-supervised representations and latent world models.**

`zaudit` audits cached representation, rollout, and counterfactual branch arrays in `float64` using strictly `numpy` and `scipy` (with optional `matplotlib` plotting under `[viz]`). Every diagnostic is a **scoped instrument** paired with explicit numerical guards and blind-spot caveats—never collapsed into a single universal quality score. PyTorch and JAX tensors are accepted transparently via duck-typing without importing either library.

## Install

```bash
pip install zaudit           # core: numpy + scipy only
pip install "zaudit[viz]"    # + optional matplotlib Checkpoint X-Ray plots
```

## Tier A Quickstart (Geometry & Rollouts)

```python
import numpy as np
from zaudit import audit_embeddings, audit_rollout, plot_audit

rng = np.random.default_rng(0)
H = rng.standard_normal((512, 64))  # [N, d_H] static embeddings
static_rep = audit_embeddings(H, seed=0)

Z = rng.standard_normal((32, 24, 64))  # [E, T, d] latent trajectories
Z_pred = Z[:, 1:11, :] + 0.1 * rng.standard_normal((32, 10, 64))
A = rng.standard_normal((32, 23, 4))  # [E, T-1, d_a] optional actions
rep = audit_rollout(Z, Z_pred, A=A, n_boot=500, seed=0)
print(rep.to_markdown())
plot_audit(rep, save_path="xray.png")  # requires zaudit[viz]
```

## Tier B Quickstart (Pure-Array Counterfactual Branches)

```python
import numpy as np
from zaudit import audit_branches, plot_branches

rng = np.random.default_rng(0)
S, K, d = 32, 16, 64
Z_real = rng.standard_normal((S, K, d))  # [S, K, d] same-start branches
Z_pred = Z_real + 0.25 * rng.standard_normal((S, K, d))
Z_goal = rng.standard_normal((S, d))
C_real = np.sum((Z_real - Z_goal[:, None, :]) ** 2, axis=-1)

b_rep = audit_branches(
    Z_pred_branches=Z_pred, Z_real_branches=Z_real, Z_goal=Z_goal, C_real=C_real, seed=0
)
plot_branches(b_rep, save_path="tier_b_xray.png")
```

## CLI One-Liner

```bash
zaudit audit dump.npz --compare other.npz --surprise-scale quantile --plot xray.png
```

## Checkpoint X-Ray (Public World Model)

![zaudit Public Checkpoint X-Ray](xray_public_bench.png)

Each 2×2 Checkpoint X-Ray pairs four orthogonal views (here overlaying `quentinll/lewm-pusht` clean vs. action-shuffled rollouts):

1. **Top-left — Eigenspectrum:** Log–log centered covariance eigenvalues for backbone $H$ (dashed) and projector $Z$ (solid), annotated with `erank`, `PR`, `NESum`, power-law slope $\alpha_{\text{ReQ}}$, and active guard badges (`sliced`, `informational_only`, `numerical_floor`).
2. **Top-right — Norms, Hubness & Intrinsic Dim:** Embedding norm density alongside $\text{TwoNN}/\text{erank}$, nearest-to-median cosine distance ratio `r1_to_median_dist`, and `dead_feature_fraction`.
3. **Bottom-left — Rollout $\operatorname{drift}(h)$:** Persistence-normalized open-loop drift with episode-level 95% bootstrap ribbons against the $1.0$ copy-last-state baseline and Ridge IDM $R^2$ summary.
4. **Bottom-right — Surprise Calibration:** Standardized held-out surprise $s_t$ with $\tau_{\text{wake}}$ / $\tau_{\text{switch}}$ thresholds, within-model `r_disc_exceedance`, and `nominal_fpr_wake`.

```{toctree}
:maxdepth: 2
:caption: User Guide

geometry
rollout
counterfactual
flags_and_calibration
api
```
