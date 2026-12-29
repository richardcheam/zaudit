# zaudit

**CPU-first, simulator-free, architecture-agnostic diagnostics for self-supervised representations and latent world models** (JEPA, LeWM, OF-JEPA+, WakeJEPA, V-JEPA 2, DreamerV3, LpWM, CLIP, DINOv2).

`zaudit` audits cached representation arrays (`H`, `Z`, `Z_pred`, optional `A`, `surprise_scores`, `regime_labels`) in `float64` with zero GPU, training-loop, or simulator dependencies. Every diagnostic is a **scoped instrument** paired with explicit guard badges and blind-spot caveats—never collapsed into a single universal quality score.

## Install

```bash
pip install zaudit           # core: numpy + scipy only
pip install "zaudit[viz]"    # + matplotlib Checkpoint X-Ray plots
```

## Quickstart

```python
import numpy as np
from zaudit import audit_rollout, plot_audit

rng = np.random.default_rng(0)
Z = rng.standard_normal((32, 24, 64))         # [E, T, d] encoded trajectories
Z_pred = Z[:, 1:11, :] + 0.1 * rng.standard_normal((32, 10, 64))
A = rng.standard_normal((32, 23, 4))          # [E, T-1, d_a] optional actions

report = audit_rollout(Z, Z_pred, A=A, n_boot=500, seed=0)
print(report.to_markdown())
plot_audit(report, save_path="xray.png")      # requires zaudit[viz]
```

Torch and JAX tensors are accepted transparently via duck-typing without importing either library.

## Checkpoint X-Ray

![zaudit Checkpoint X-Ray](docs/xray_demo.png)

## What `zaudit` v0.1.0 Measures (Tier A)

- **Auto-Profile (`profile_geometry`)**: norm distribution (`norm_cv`, `zero_norm_fraction`), unit-norm and non-negativity detection, sparsity (`active_fraction`), and `dead_feature_fraction`.
- **Supply–Demand & Transmission (`SADL`)**: centered-energy fraction `f_U` (`COLLAPSED` / `DEGRADED` / `numerical_floor` guards), spectral excitation `F_exc`, and backbone-to-projector transmission `F_tr(H, Z)`.
- **Rényi Spectral Profile**: centered `erank` ($\alpha=1$), `pr` ($\alpha=2$), `nesum` ($\alpha=\infty$), power-law decay `alpha_req` (all gated to `NaN` when `f_U < 1e-6`), plus uncentered `rankme`.
- **Non-Linear Mode Collapse & Hubness**: chunked exact cosine `TwoNN` intrinsic dimension (`two_nn_to_erank` catching simplex mode collapse), `r1_to_median_dist` (catching tight isotropic $d$-D blobs around discrete modes where `TwoNN` remains high), and reverse-$k$NN `hubness_skew`.
- **Gaussianity Lens**: full vs. diagonal Gaussian KL (`kl_full`, `kl_diag`, `kl_gap`) with deterministic thin-QR slicing when $N < 2d$ and automatic informational-only gating on unit-norm/non-negative/sparse embeddings.
- **Latent Rollout Diagnostics (`audit_rollout`)**:
  - Persistence-normalized open-loop `drift(h)` with episode-level percentile cluster bootstrap 95% CIs (`WORSE_THAN_COPY`).
  - Episode-split SVD-GCV Ridge IDM probes (`r2_idm_real` vs `r2_idm_pred`, `action_mse_gain`, `ACTION_BLIND_PREDICTOR`).
  - Within-model counterfactual surprise ratios (`r_disc_median`, `r_disc_exceedance`, optional `r_act_*`).
  - Streaming surprise & switch calibration (`nominal_fpr_wake`, `SURPRISE_FPR_DRIFT`, exact Mann–Whitney `switch_auroc`, `mean_detection_delay`, `detection_rate`).

## Epistemic Caveats & Scope Boundaries

- **No single quality score**: `erank`/`pr`/`nesum` are scale-invariant and blind to shared-mean or scale collapse; always read them alongside `f_U` and `F_exc`.
- **Observational probes**: Ridge IDM probes can be confounded by state–action inertia in passive rollouts.
- **Within-model surprise**: Counterfactual surprise ratios (`r_disc`, `r_act`) are strictly within-model; never compare raw magnitudes across architectures.
- **Gaussianity auto-gate**: Gaussian KL is informational only on unit-norm, non-negative, or sparse spaces.
- **Tier A freeze (v0.1.0)**: Simulator-backed counterfactual branching, task oracles, CEM-stage probes, UMAP/t-SNE scatter plots, BCa bootstrap, and HTML dashboards are intentionally out of scope for v0.1.0.

## License

MIT — see [LICENSE](LICENSE).
