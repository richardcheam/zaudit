# zaudit

[![CI](https://github.com/richardcheam/zaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/richardcheam/zaudit/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg)](https://richardcheam.github.io/zaudit/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**CPU-first, simulator-free, architecture-agnostic diagnostics for self-supervised representations and latent world models.**

`zaudit` audits cached representation and rollout arrays in `float64` with zero GPU, training-loop, or simulator dependencies. Every metric is a **scoped instrument** paired with guard badges and explicit blind-spot caveats—never collapsed into a single universal quality score.

## Install

```bash
pip install zaudit           # core: numpy + scipy only
pip install "zaudit[viz]"    # + optional matplotlib Checkpoint X-Ray plots
```

## Quickstart

```python
import numpy as np
from zaudit import audit_embeddings, audit_rollout, plot_audit

rng = np.random.default_rng(0)
H = rng.standard_normal((512, 64))  # [N, d_H] static embeddings
static_report = audit_embeddings(H, seed=0)

Z = rng.standard_normal((32, 24, 64))  # [E, T, d] latent trajectories
Z_pred = Z[:, 1:11, :] + 0.1 * rng.standard_normal((32, 10, 64))
A = rng.standard_normal((32, 23, 4))  # [E, T-1, d_a] optional actions
report = audit_rollout(Z, Z_pred, A=A, n_boot=500, seed=0)
print(report.to_markdown())
plot_audit(report, save_path="xray.png")  # requires zaudit[viz]
```

**CLI** (auto-detects 2D embeddings, 3D rollouts, or Tier B counterfactual `.npz` dumps):

```bash
zaudit audit path/to/dump.npz --surprise-scale quantile --persistence 1 --json report.json --plot xray.png
```

PyTorch and JAX tensors are accepted directly via duck-typing (`.detach().cpu().numpy()` / `np.asarray`)—no manual conversion or library import required.

## Checkpoint X-Ray (Real Public World Model)

![zaudit Public Checkpoint X-Ray](docs/xray_public_bench.png)

## Public Reference Calibration

Verified on ungated public Hugging Face checkpoints via [`examples/public_bench/`](examples/public_bench/README.md) (strict `< 500 MB` per-artifact cap, zero training, zero simulators; full table in [CALIBRATION_REPORT.md](examples/public_bench/CALIBRATION_REPORT.md)):

| Checkpoint | `f_U` | `F_exc` | `F_tr` | `erank` | `r1/med` | `drift` | `r_disc` | `[ERROR]` Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `facebook/dinov2-small` (`N=1024`) | 0.869 | 0.550 | — | 80.0 | 0.279 | — | — | None |
| `openai/clip-vit-base-patch32` (`N=1024`) | 0.475 | 0.303 | — | 60.4 | 0.273 | — | — | None *(cone `DEGRADED` warning)* |
| `DavidSunok/SADL` (`lewm/pusht`, `E=32`) | 0.986 | 0.446 | 0.496 | 27.8 | 0.238 | — | — | None |
| `DavidSunok/SADL` (`intact/pusht`, `E=32`) | 0.989 | 0.485 | 0.585 | 32.6 | 0.239 | — | — | None |
| `quentinll/lewm-pusht` (clean, `E=32, H=8`) | 0.983 | 0.588 | 0.571 | 49.5 | 0.471 | **0.320** | **140.0×** | None |
| `quentinll/lewm-pusht` (action-shuffled) | 0.983 | 0.588 | 0.571 | 49.5 | 0.471 | **1.078** | **14.6×** | `WORSE_THAN_COPY`, `REGRESSION_VS_BASE` |

*Note: On `lewm_pusht_clean` (`E=32, H=8`), the observational `[z_t, z_{t+1}]` Ridge IDM probe is underdetermined (`2d > N_train`, reporting `IDM R² = -21.38 / -23.92`, flagged `IDM_UNDERDETERMINED`); dynamics are validated via open-loop `drift` (`0.320 → 1.078`) and within-model `r_disc` (`140.0× → 14.6×`).*

## Two-Tier Architecture

- **Tier A — Zero-Friction Geometry & Rollouts (`audit_embeddings`, `audit_rollout`):** Runs on standard cached arrays (`H`, `Z`, `Z_pred`, optional `A`, `Z_pred_base`, `surprise_scores`, `regime_labels`) with dense `[E, T, d]` + `valid_mask` or ragged `Sequence[ArrayLike]` episodes, paired baseline drift deltas (`Z_pred_base`), and `surprise_scale` in `{"std", "mad", "quantile"}`.
- **Tier B — Opt-In Pure-Array Counterfactual & Decision Audits (`audit_branches`):** Simulator-free audits on cached same-start branch rollouts and planner cost tables:
  - `branch_decompose`: exact center/response MSE orthogonality and scale–direction $(Q, g, c)$.
  - `pcse_oracle_audit`: matched-candidate $P/C/S/E$ oracle Spearman & elite physical cost (`MSE_DECISION_INVERSION`, `ENCODER_METRIC_FAILURE`).
  - `plan_real_spearman`: single-/multi-stage Spearman, Kendall $\tau_a$, soft-margin rate $p$ ($\tau_a \ge q(2p-1)$), and tie guards (`TIE_DOMINATED_REAL_COSTS`, `ELITE_SATURATION`).
  - `action_nuisance_ratio`: action spread vs. nuisance drift ($D_{\text{act}}, D_{\text{nuis}}, Q_{A/N}, C_\rho, C_{\text{Top1}}$, `NUISANCE_DOMINATED_DYNAMICS`).
  - `plot_branches`: optional 2×2 Tier B Counterfactual X-Ray (`plot_audit` auto-dispatches on Tier B reports).

## Supported Model Families

| Model Family | Typical Inputs | Key `zaudit` Instruments |
| --- | --- | --- |
| **JEPA / LeWM / OF-JEPA+ / WakeJEPA** | `H`, `Z`, `Z_pred`, `A`, `Z_pred_1step` | `f_U`/`F_exc`/`F_tr`, Rényi spectrum, `drift(h)` + bootstrap CI, Ridge IDM `R²` gap, `r_disc`, switch calibration |
| **Passive Video WMs (V-JEPA 2)** | `Z`, `Z_pred` (`A=None`) | Geometry suite + `drift(h)` + within-model `r_disc` (action probes skipped cleanly) |
| **DreamerV3 / RSSM** | `Z`, `surprise_scores`, `regime_labels` | External KL/surprise standardization, `nominal_fpr_wake`, exact Mann–Whitney `switch_auroc`, 0-indexed `mean_detection_delay` |
| **Sparse / Non-Negative (LpWM, ReLU)** | `H` or `Z` (`>= 0`) | `active_fraction`, `dead_feature_fraction`, auto-gated `gaussianity_informational_only` |
| **Contrastive / Vision (CLIP, DINOv2)** | Unit-norm `H`, optional projector `Z` | `is_unit_norm`, `F_tr(H, Z)`, cosine `TwoNN`, `r1_to_median_dist` (`CLUSTER_COLLAPSE`), `hubness_skew` |

## Epistemic Caveats & Scope Boundaries

- **No single universal quality score:** Scale-invariant spectral ranks (`erank`, `pr`, `nesum`, `alpha_req`) are blind to shared-mean or scale collapse and are gated to `NaN` (JSON `null`) when `f_U < 1e-6`; always read alongside `f_U` and `F_exc`.
- **TwoNN vs. discrete clusters:** Cosine `TwoNN` is locally scale-invariant and can stay high on tight isotropic $d$-D Gaussian blobs around discrete modes; `zaudit` pairs `two_nn_to_erank` (`NONLINEAR_MODE_COLLAPSE`) with `r1_to_median_dist` (`CLUSTER_COLLAPSE < 0.05`, calibrated for 0% FP on isotropic Gaussians).
- **Observational probes:** Episode-split Ridge IDM probes can be confounded by state–action inertia in passive rollouts.
- **Within-model surprise:** Counterfactual surprise ratios (`r_disc`, `r_act`) are strictly within-model; never compare raw magnitudes across architectures. For heavy-tailed nominal streams use `surprise_scale="mad"`; for zero-inflated / right-skewed streams use `surprise_scale="quantile"` (`quantile_ref=0.95` with automatic `q99`/`std` fallback).
- **Gaussianity auto-gate:** Gaussian KL (`kl_full`, `kl_diag`, `kl_gap`) is marked `informational_only` on unit-norm, constant-norm (LayerNorm/RMSNorm $\sqrt{d}$ spheres), non-negative, sparse, or small-sample ($N < 5d$) spaces, and thin-QR sliced (`sliced=True`) when $N < 2d$.
- **Trajectory-aware geometry & multi-regime switches:** `audit_rollout` computes cosine kNN cross-episode (preventing temporal-neighbor false `CLUSTER_COLLAPSE`), downgrades `NONLINEAR_MODE_COLLAPSE` to `info` on spread-out low-DoF manifolds (`r1_to_median_dist >= 0.10`), and supports integer multi-phase `regime_labels` (`0 = nominal`, `1, 2, ... = shifted`), `t = 0` shift onsets, and return-to-nominal `recovery_rate`.
- **Scope discipline (v0.2.0):** Both Tier A and Tier B stay 100% simulator-free, CPU-only, and pure-array (`numpy` + `scipy` core); UMAP/t-SNE scatter plots, BCa bootstrap, and HTML dashboards remain intentionally out of scope.

## Provenance

`zaudit` grew out of the empirical failure-mode study in [embedding-diagnostics](https://github.com/richardcheam/embedding-diagnostics), which documented how scale-invariant rank diagnostics invert under shared-mean collapse and motivated a reusable, epistemically disciplined diagnostic library.

## License

MIT — see [LICENSE](LICENSE).
