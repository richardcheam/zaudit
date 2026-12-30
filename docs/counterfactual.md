# Tier B: Pure-Array Counterfactual & Planning Audits

Tier B lives in the isolated module `zaudit.counterfactual` (unified entry point `audit_branches`, optional plotting via `plot_branches`). Every audit operates purely on cached `float64` arrays with **zero simulator imports**, using start-level percentile cluster bootstrap 95% CIs (`n_boot = 1000`).

## 1. Same-Start Branch Decomposition (`branch_decompose`)

Given predicted and true same-start counterfactual branches $Z_{\text{pred}}, Z_{\text{real}} \in \mathbb{R}^{S \times K \times d}$ ($K \ge 2$), let $\bar{p}_s = \frac{1}{K}\sum_k Z_{\text{pred}}[s, k]$, $\bar{z}_s = \frac{1}{K}\sum_k Z_{\text{real}}[s, k]$, and centered action-response matrices $\hat{R}_s = Z_{\text{pred}}[s] - \bar{p}_s$, $R_s = Z_{\text{real}}[s] - \bar{z}_s$ (`arXiv:2610.05550v1`).

Per start $s$, total MSE splits with exact Pythagorean orthogonality:

$$
\text{MSE}_{\text{total}, s} = \underbrace{\|\bar{p}_s - \bar{z}_s\|_2^2}_{\text{MSE}_{\text{center}, s}} + \underbrace{\frac{1}{K}\sum_{k=1}^K \|\hat{R}_{s,k} - R_{s,k}\|_2^2}_{\text{MSE}_{\text{response}, s}}
$$ (eq-branch-mse)

Whenever $\|R_s\|_F > \varepsilon$, define response gain $g_s = \|\hat{R}_s\|_F / \|R_s\|_F$ and (when $\|\hat{R}_s\|_F > \varepsilon$) direction cosine $c_s = \langle \hat{R}_s, R_s \rangle_F / (\|\hat{R}_s\|_F \|R_s\|_F)$—never imputing direction on zero response. The normalized response error $Q_s = \|\hat{R}_s - R_s\|_F^2 / \|R_s\|_F^2$ satisfies the exact scale–direction identity:

$$
Q_s = \underbrace{(1 - c_s^2)}_{\text{direction floor}} + \underbrace{(g_s - c_s)^2}_{\text{amplitude excess}}
$$ (eq-branch-q)

> **Caveat:** The direction floor $(1 - c^2)$ is a monotone lower bound on $Q$ only when $c \ge 0$.

Flags: `RESPONSE_WORSE_THAN_ZERO` ($Q \ge 1.0$), `RESPONSE_SHRINKAGE` ($g < 0.5$ and $c > 0.2$ or `NaN`), and `RESPONSE_DIRECTION_ROTATION` ($g \ge 0.7$ and $c < 0.5$).

## 2. Matched-Candidate $P/C/S/E$ Oracle Audit (`pcse_oracle_audit`)

Given `Z_pred`, `Z_real`, goal latents `Z_goal` ($[S, d]$ or $[d]$), and ground-truth physical costs `C_real` ($[S, K]$, lower is better), `zaudit` constructs four matched-candidate modes per start (`arXiv:2610.05550v1`):

- **$P$ (Predictor):** $Z_{\text{pred}}$
- **$C$ (Center-repaired):** $Z_{\text{pred}} - \bar{p}_s + \bar{z}_s$
- **$S$ (Response-repaired):** $Z_{\text{real}} - \bar{z}_s + \bar{p}_s$
- **$E$ (Encoder oracle):** $Z_{\text{real}}$

Scoring candidates by squared Euclidean latent distance $c_M[s, k] = \|M[s, k] - Z_{\text{goal}}[s]\|_2^2$, `pcse_oracle_audit` reports midrank Spearman $\rho_M$ vs. `C_real`, elite physical cost over the top-$k$ candidates (stable mergesort tie-breaking), and paired start-level contrasts `s_minus_c_spearman`, `s_minus_c_elite_cost`, and `e_minus_p_spearman`.

- **`[ERROR] MSE_DECISION_INVERSION`:** `center_mse_share > 0.5` yet `s_minus_c_spearman > 0.05` with 95% CI $> 0$ (latent MSE is dominated by center shift while decision quality is governed by action responses).
- **`[ERROR] ENCODER_METRIC_FAILURE`:** `spearman_E < 0.2` (with `defined_pair_fraction_E >= 0.5`).

> **Caveat:** Oracle mode $S$ imports candidate-wise true responses while $C$ imports a single pool-mean vector; their oracle information budgets differ.

## 3. Plan-vs-Real Alignment & Soft-Margin Bound (`plan_real_spearman`)

For single-stage `(C_lat, C_real)` or multi-stage `stages={"random": ..., "mid": ..., "elite": ...}` ($[S, N]$ per stage), `zaudit` computes per-start midrank Spearman $\rho$, exact Kendall's $\tau_a$ (ties contribute $0$), distinct-pair fraction $q = \operatorname{mean}(c_{\text{real}}[i] \ne c_{\text{real}}[j])$, and the soft-margin concordance rate $p$ (`arXiv:2608.18746v1`, Corollary 1):

$$
\kappa = \frac{\sum_i c_{\text{lat}, i} c_{\text{real}, i}}{\sum_i c_{\text{real}, i}^2 + \varepsilon}, \quad
\eta_i = |c_{\text{lat}, i} - \kappa c_{\text{real}, i}|, \quad
p = \operatorname{mean}_{c_{\text{real}, i} < c_{\text{real}, j}}\!\Big(\kappa (c_{\text{real}, j} - c_{\text{real}, i}) > \eta_i + \eta_j\Big)
$$ (eq-soft-margin)

Every start satisfies the deterministic Corollary 1 lower bound:

$$
\tau_a \ge q \, (2p - 1)
$$ (eq-corollary1)

Flags: `TIE_DOMINATED_REAL_COSTS` (`defined_pair_fraction < 0.8` or $q < \text{tie\_threshold}$) and `ELITE_SATURATION` (`spearman_random >= 0.3` and `spearman_elite < 0.1`).

## 4. Action-to-Nuisance Transition Ratio (`action_nuisance_ratio`)

Given clean candidate transition deltas `dZ_clean` ($[S, M, d]$, $M \ge 2$) and nuisance-perturbed repeats `dZ_noisy` ($[S, R, M, d]$ or $[S, M, d]$, `arXiv:2610.03587v2`):

$$
D_{\text{act}}(s) = \operatorname{mean}_{i < j} \|\Delta z^{\text{clean}}_{s,i} - \Delta z^{\text{clean}}_{s,j}\|_2, \quad
D_{\text{nuis}}(s, r) = \operatorname{mean}_k \|\Delta z^{\text{noisy}}_{s,r,k} - \Delta z^{\text{clean}}_{s,k}\|_2, \quad
Q_{A/N}(s, r) = \frac{D_{\text{act}}(s)}{D_{\text{nuis}}(s, r) + \varepsilon}
$$ (eq-qan)

Also reports pairwise distance Spearman $C_\rho$, Top-1 action-norm argmax preservation $C_{\text{Top1}}$, and `nuisance_flip_rate` (fraction with $D_{\text{nuis}} / D_{\text{act}} > 0.5$ and Top-1 flip). Fires `[ERROR] NUISANCE_DOMINATED_DYNAMICS` if $Q_{A/N} < 2.0$ or $C_{\text{Top1}} < 0.7$.
