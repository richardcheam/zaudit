# Diagnostic Flags & Public Reference Calibration

## 1. Complete Diagnostic Flags Reference

Every flag emitted by `zaudit v0.2.1` across `geometry.py`, `rollout.py`, and `counterfactual.py`:

### `[ERROR]` Flags

| Flag | Module | Exact Trigger Condition | Guards & Action |
| --- | --- | --- | --- |
| `COLLAPSED` | `geometry` | $f_U < 0.05$ | Gates spectral ranks to `NaN` if $f_U < 10^{-6}$; inspect shared-mean / variance collapse |
| `CORRELATED_COLLAPSE` | `geometry` | `kl_gap > 0.5` | Suppressed when `gaussianity_informational_only` (`is_unit_norm`, `is_constant_norm`, `is_nonnegative`, sparse, `sliced`, or $N < 5d$) |
| `NONLINEAR_MODE_COLLAPSE` | `geometry` | `two_nn_to_erank < 0.25` and `erank >= 4.0` (when not continuous low-DoF) | Downgraded to `[INFO]` when `r1_to_median_dist >= 0.10` or ($f_U > 0.80$, `dead_feature_fraction == 0`, `r1_to_median_dist >= 0.04`) |
| `CLUSTER_COLLAPSE` | `geometry` | `r1_to_median_dist < 0.02` and `erank >= 4.0` | Cross-episode kNN in `audit_rollout` removes temporal-neighbor artifacts; $[0.02, 0.05)$ emits `[WARNING]` |
| `WORSE_THAN_COPY` | `rollout` | $\max_h \operatorname{drift}(h) \ge 1.0$ | Predictor loses to trivial copy-last-state persistence baseline |
| `REGRESSION_VS_BASE` | `rollout` | Paired 95% CI lower bound of `delta_drift_mean` $> 0$ | Statistically worse open-loop drift than `Z_pred_base` |
| `ACTION_BLIND_PREDICTOR` | `rollout` | `r2_idm_real >= 0.3` and `r2_idm_real - r2_idm_pred >= 0.25` | Disarmed when `r2_idm_real < 0` (`IDM_UNDERDETERMINED`) |
| `RESPONSE_WORSE_THAN_ZERO` | `counterfactual` | `response_q >= 1.0` | Predicted action responses have higher MSE than predicting zero response |
| `RESPONSE_DIRECTION_ROTATION` | `counterfactual` | `response_gain >= 0.7` and `response_cosine < 0.5` | Healthy response amplitude but rotated action directions |
| `MSE_DECISION_INVERSION` | `counterfactual` | `center_mse_share > 0.5`, `s_minus_c_spearman > 0.05`, 95% CI $> 0$ | Latent MSE is center-dominated while planning decisions depend on response fidelity |
| `ENCODER_METRIC_FAILURE` | `counterfactual` | `spearman_E < 0.2` with `defined_pair_fraction_E >= 0.5` | Ground-truth encoder distances do not align with physical cost |
| `NUISANCE_DOMINATED_DYNAMICS` | `counterfactual` | `q_a_n < 2.0` or `c_top1 < 0.7` | Visual/nuisance drift overwhelms action separation |

### `[WARNING]` Flags

| Flag | Module | Exact Trigger Condition | Guards & Action |
| --- | --- | --- | --- |
| `DEGRADED` | `geometry` | $0.05 \le f_U < 0.50$ | Expected on narrow-cone contrastive encoders (e.g., CLIP); investigate if unintended |
| `CLUSTER_COLLAPSE` | `geometry` | $0.02 \le \text{r1\_to\_median\_dist} < 0.05$ and `erank >= 4.0` | Soft warning for tight clusters or small-$E$ trajectories |
| `HIGH_HUBNESS` | `geometry` | `hubness_skew > 2.0` | Reverse $k$-NN concentration in cosine space |
| `SURPRISE_FPR_DRIFT` | `rollout` | `nominal_fpr_wake > 0.15` | Held-out nominal surprise drifted above calibration baseline |
| `HEAVY_TAILED_SURPRISE_BASELINE` | `rollout` | `surprise_scale == "std"` and $\sigma_{\text{nom}} / \sigma_{\text{MAD}} > 2.5$ | Switch to `surprise_scale="mad"` or `"quantile"` |
| `ZERO_INFLATED_SURPRISE_BASELINE` | `rollout` | `zero_fraction_nom >= 0.30` (on `std`/`mad` or degenerate `quantile`) | Uses `abs(cal_nom) <= eps`; switch to `surprise_scale="quantile"` |
| `DEGENERATE_SURPRISE_BASELINE` | `rollout` | `surprise_scale == "quantile"` falls through to `std_fallback` | Zero quantile spread through `q99`; inspect constant/clamped surprise stream |
| `LATE_HORIZON_DIVERGENCE` | `rollout` | $H \ge 3$, $\Delta\operatorname{drift}(H) > 0$, slope $> 0$, slope or last CI $> 0$ | Model matches baseline early but diverges at longer horizons |
| `RESPONSE_SHRINKAGE` | `counterfactual` | `response_gain < 0.5` and (`response_cosine > 0.2` or `NaN`) | Action responses are attenuated toward the pool mean |
| `TIE_DOMINATED_REAL_COSTS` | `counterfactual` | `defined_pair_fraction < 0.8` or $q < \text{tie\_threshold}$ | Sparse/tied physical costs limit rank discrimination |
| `ELITE_SATURATION` | `counterfactual` | `spearman_random >= 0.3` and `spearman_elite < 0.1` | Coarse ranking holds globally but saturates among elite candidates |

### `[INFO]` Flags

| Flag | Module | Exact Trigger Condition | Meaning |
| --- | --- | --- | --- |
| `NONLINEAR_MODE_COLLAPSE` | `geometry` | `two_nn_to_erank < 0.25` on continuous low-DoF manifold ($\text{r1/med} \ge 0.04$, $f_U > 0.80$, `dead_feature_fraction == 0`, or $\text{r1/med} \ge 0.10$) | Informational note: true physical manifold DoF is lower than ambient `erank` |
| `IDM_UNDERDETERMINED` | `rollout` | $2 d_Z > N_{\text{train}}$ or `r2_idm_real < 0` | Ridge IDM probe is underdetermined; rely on `r_act` via `Z_pred_action_swap` |

---

## 2. Public Reference Calibration

Reproduced from `examples/public_bench/CALIBRATION_REPORT.md` using `examples/public_bench/run_all.py` on ungated public Hugging Face checkpoints (strict `< 500 MB` per-artifact download cap, zero training, zero simulators):

| Benchmark | Checkpoint (`rev`) | $f_U$ | $F_{\text{exc}}$ | $F_{\text{tr}}$ | `erank` | $\alpha_{\text{ReQ}}$ | `TwoNN` | `r1/med` | `hub_skew` | $\operatorname{drift}$ | $R_{\text{disc}}$ | IDM $R^2$ (r/p) | Flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dinov2_small` | `facebook/dinov2-small` (`ed25f3a31f01`) | 0.869 | 0.550 | — | 79.984 | 1.624 | 10.633 | 0.279 | 1.664 | — | — | — / — | `info:NONLINEAR_MODE_COLLAPSE` |
| `dinov2_small_degraded_offset` | `facebook/dinov2-small (offset collapse)` (`ed25f3a31f01`) | 0.000 | 0.000 | — | NaN | NaN | 10.656 | 0.283 | 1.652 | — | — | — / — | `error:COLLAPSED` |
| `clip_vit_b32` | `openai/clip-vit-base-patch32` (`3d74acf9a28c`) | 0.475 | 0.303 | — | 60.372 | 1.887 | 11.157 | 0.273 | 1.910 | — | — | — / — | `warning:DEGRADED`, `info:NONLINEAR_MODE_COLLAPSE` |
| `sadl_lewm_pusht` | `DavidSunok/SADL (lewm/single_task/seed3072/pusht)` (`d44b6a05eeeb`) | 0.986 | 0.446 | 0.496 | 27.753 | 5.443 | 5.981 | 0.238 | 0.290 | — | — | — / — | `info:NONLINEAR_MODE_COLLAPSE` |
| `sadl_intact_pusht` | `DavidSunok/SADL (intact/single_task/seed3072/pusht)` (`d44b6a05eeeb`) | 0.989 | 0.485 | 0.585 | 32.554 | 5.183 | 5.662 | 0.239 | 0.187 | — | — | — / — | `info:NONLINEAR_MODE_COLLAPSE` |
| `sadl_bn_collapse_probe` | `DavidSunok/SADL (controlled BN shared-mean collapse)` (`d44b6a05eeeb`) | 1.000 | 0.527 | 0.837 | 37.796 | 3.682 | 8.166 | 0.306 | 0.254 | — | — | — / — | `error:COLLAPSED` (`[H]`), `info:NONLINEAR_MODE_COLLAPSE` |
| `lewm_pusht_clean` | `quentinll/lewm-pusht (official 18M, clean)` (`22b330c28c27`) | 0.983 | 0.588 | 0.571 | 49.485 | 6.152 | 8.888 | 0.471 | 0.292 | **0.320** | **140.042** | -21.377 / -23.920 | `info:NONLINEAR_MODE_COLLAPSE` |
| `lewm_pusht_action_shuffled` | `quentinll/lewm-pusht (action-shuffled degradation)` (`22b330c28c27`) | 0.983 | 0.588 | 0.571 | 49.485 | 6.152 | 8.888 | 0.471 | 0.292 | **1.078** | **14.628** | -21.377 / -40.373 | `info:NONLINEAR_MODE_COLLAPSE`, `error:WORSE_THAN_COPY`, `error:REGRESSION_VS_BASE` |

*Note: On `lewm_pusht_clean` ($E = 32, H = 8$), the observational $[z_t, z_{t+1}]$ Ridge IDM probe is underdetermined ($2d > N_{\text{train}}$, flagged `IDM_UNDERDETERMINED` in `v0.2.1`); dynamics are validated via open-loop $\operatorname{drift}$ ($0.320 \to 1.078$) and within-model $R_{\text{disc}}$ ($140.0\times \to 14.6\times$). See `examples/public_bench/README.md` in the repository to reproduce.*
