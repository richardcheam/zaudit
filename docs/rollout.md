# Tier A: Rollout Dynamics & Streaming Surprise

World-model trajectory auditing is implemented in `zaudit.rollout.audit_rollout`. It accepts dense arrays of shape $[E, T, d]$ (with optional boolean `valid_mask` of shape $[E, T]$) or ragged `Sequence[ArrayLike]` of per-episode $[T_e, d]$ arrays, zero-padded internally so padded entries never contaminate BLAS operations or denominators.

## 1. Persistence-Normalized Multi-Horizon Drift

For open-loop predictions `Z_pred` of horizon $h = 1, \dots, H$ started from $Z[:, 0]$, persistence-normalized drift compares prediction error against the trivial copy-last-state baseline:

$$
\operatorname{drift}(h) = \frac{\frac{1}{|E_h|}\sum_{e \in E_h} \|\hat{Z}_{e, h-1} - Z_{e, h}\|_2}{\frac{1}{|E_h|}\sum_{e \in E_h} \|Z_{e, 0} - Z_{e, h}\|_2 + \varepsilon}
$$ (eq-drift)

where $E_h$ is the set of episodes valid at both $t = 0$ and $t = h$ (`valid_episodes_by_h`). Any horizon with $\operatorname{drift}(h) \ge 1.0$ triggers `[ERROR] WORSE_THAN_COPY`. Uncertainty is estimated via vectorized **episode-level percentile cluster bootstrap** (`n_boot = 1000` default) resampling whole episodes with replacement.

### Decoupled `surprise_mask` vs. `valid_mask`

Masking warmup steps via `valid_mask[:, :k] = False` invalidates the $t = 0$ rollout anchor in {eq}`eq-drift` (yielding `NaN` with zero `RuntimeWarning`s and an explicit caveat). To exclude warmup steps strictly from surprise calibration while keeping $\operatorname{drift}(h)$ intact, pass `surprise_mask` (dense $[E, T_s]$ or ragged sequence) instead.

## 2. Paired Baseline Comparison (`Z_pred_base`)

When a baseline rollout `Z_pred_base` is provided on the same episodes and horizons, `zaudit` computes paired contrasts using shared episode bootstrap draws:

$$
\Delta\operatorname{drift}(h) = \operatorname{drift}(h) - \operatorname{drift}_{\text{base}}(h), \quad
\text{slope}_{\Delta} = \Delta\operatorname{drift}(H) - \Delta\operatorname{drift}(1)
$$ (eq-paired-delta)

alongside `mse_rel_improvement` $= 1 - \text{MSE}_{\text{pred}} / (\text{MSE}_{\text{base}} + \varepsilon)$ and `episode_win_rate`.

- **`[ERROR] REGRESSION_VS_BASE`** fires when the paired 95% CI lower bound for `delta_drift_mean` exceeds $0$.
- **`[WARNING] LATE_HORIZON_DIVERGENCE`** ($H \ge 3$) fires when $\Delta\operatorname{drift}(H) > 0$, $\text{slope}_{\Delta} > 0$, and either the slope or final-horizon 95% CI lower bound exceeds $0$—catching models that look neutral early but diverge at longer horizons.

## 3. Action-Sensitivity Probes & Within-Model Surprise Ratios

### Observational Ridge IDM Probes (`A` provided, $E \ge 6$)

Episodes are deterministically split 70/30 into train and validation sets, features and targets are standardized on train only, and Ridge $\alpha \in \operatorname{logspace}(10^{-3}, 10^{8}, 12)$ is selected via closed-form SVD GCV:

- **Real vs. Imagined IDM $R^2$:** Fit $a_t \sim [z_t, z_{t+1} - z_t]$ (`r2_idm_real`) and $a_t \sim [z_t, \hat{z}_{t+1} - z_t]$ (`r2_idm_pred`). Flag `[ERROR] ACTION_BLIND_PREDICTOR` if `r2_idm_real >= 0.3` and `r2_idm_real - r2_idm_pred >= 0.25`.
- **Action-Forecasting Gain:** `action_mse_gain` $= 1 - \text{MSE}(\Delta z_t \sim [z_t, a_t]) / (\text{MSE}(\Delta z_t \sim z_t) + \varepsilon)$.
- **Underdetermined Guard:** When $2 d_Z > N_{\text{train}}$ or `r2_idm_real < 0`, `zaudit` emits `[INFO] IDM_UNDERDETERMINED` and keeps `ACTION_BLIND_PREDICTOR` disarmed, directing users to `r_act` via `Z_pred_action_swap`.

> **Caveat:** Observational Ridge probes can be confounded by state–action inertia in passive rollouts.

### Within-Model Counterfactual Surprise Ratios (`arXiv:2608.17542v1`)

From matched 1-step predictions $\hat{z}_{e,t}$ with normal error $e_{\text{norm}}(e, t) = \|\hat{z}_{e,t} - Z_{e,t+1}\|_2^2$ and cyclic episode-shifted target $e_{\text{disc}}(e, t) = \|\hat{z}_{e,t} - Z_{(e + \lfloor E/2 \rfloor) \bmod E,\, t+1}\|_2^2$:

$$
R_{\text{disc}} = \operatorname{median}\!\left(\frac{e_{\text{disc}}}{e_{\text{norm}} + \varepsilon}\right), \quad
\text{exceedance}_{\text{disc}} = \operatorname{mean}(e_{\text{disc}} > e_{\text{norm}})
$$ (eq-r-disc)

If `Z_pred_action_swap` is provided, $R_{\text{act}}$ and `r_act_exceedance` are computed identically. These ratios are strictly **within-model**; never compare raw magnitudes across architectures.

## 4. Streaming Surprise Calibration & Multi-Regime Switches

Surprise scores come from `surprise_scores`, else 1-step Euclidean error $\|Z_{:, 1:} - Z_{\text{pred,1step}}\|_2$, else a strict **$h = 1$-only** fallback from `Z_pred[:, 0:1]` (never pooling growing horizons $h = 2, \dots, H$ into nominal calibration).

Calibration statistics are fit strictly on valid nominal ($r = 0$) calibration episodes (`calib_episodes` or first half of episodes), standardizing held-out steps as $s_t = (\text{score}_t - c) / (s + \varepsilon)$:

| `surprise_scale` | Center $c$ | Scale $s$ | Best For & Fallback Chain |
| --- | --- | --- | --- |
| `"std"` *(default)* | $\mu_{\text{nom}}$ | $\sigma_{\text{nom}}$ | Near-Gaussian residuals; warns `HEAVY_TAILED_SURPRISE_BASELINE` if $\sigma_{\text{nom}} / \sigma_{\text{MAD}} > 2.5$ |
| `"mad"` | $\operatorname{median}_{\text{nom}}$ | $1.4826022185 \cdot \text{MAD}$ | Heavy-tailed / contact-spike streams; falls back to `iqr_fallback` then `std_fallback` |
| `"quantile"` | $q_{0.50}$ | $\frac{q_{\text{ref}} - q_{0.50}}{\Phi^{-1}(\text{quantile\_ref})}$ | Zero-inflated / right-skewed streams; falls back to `quantile_q99_fallback` then `std_fallback` (`DEGENERATE_SURPRISE_BASELINE`) |

$$
\sigma_{\text{quantile}} = \frac{q_{\text{ref}} - q_{0.50}}{\Phi^{-1}(\text{quantile\_ref})}
$$ (eq-quantile-sigma)

- **Breakdown-point guidance for `quantile_ref`:** The default `quantile_ref = 0.95` is Gaussian-consistent and immune to up to 5% upper-tail spikes. On streams with $> 3\text{--}4\%$ extreme spike contamination, set `quantile_ref = 0.90` for a 10% upper-tail breakdown point.
- **Zero-inflation check:** `zero_fraction_nom` $= \operatorname{mean}(|\text{cal\_nom}| \le \varepsilon)$ uses exact absolute magnitude so signed $N(0, 1)$ streams never trigger false `ZERO_INFLATED_SURPRISE_BASELINE` warnings.
- **Multi-regime transitions:** `regime_labels` accepts integer regime IDs ($0$ = nominal, $1, 2, \dots$ = shifted phases). `zaudit` computes `nominal_fpr_wake` ($\ge \tau_{\text{wake}}$, flagging `SURPRISE_FPR_DRIFT` above $0.15$), exact Mann–Whitney `switch_auroc` ($r = 0$ vs. $r \ne 0$), 0-indexed `mean_detection_delay` (minimum `persistence - 1`, supporting $t = 0$ onsets), per-transition-pair `detection_rate_by_transition` (e.g., `"0->1"`, `"1->2"`), and return-to-nominal `recovery_rate` for $k \to 0$ transitions.
