# Tier A: Representation Geometry

Static and trajectory-level representation geometry is implemented in `zaudit.geometry` (`profile_geometry` and `audit_embeddings`, and invoked automatically on `Z` and optional `H` inside `audit_rollout`). All linear algebra runs in `np.float64` with $\varepsilon = 10^{-12}$.

## 1. Auto-Profile (`profile_geometry`)

Given an embedding matrix $U \in \mathbb{R}^{N \times d_U}$ with row norms $r_i = \|u_i\|_2$, `zaudit` first profiles scale, non-negativity, and sparsity:

- `norm_cv` $= \operatorname{std}(r) / (\operatorname{mean}(r) + \varepsilon)$ and `zero_norm_fraction` $= \operatorname{mean}(r \le \varepsilon)$.
- `is_unit_norm`: `norm_cv < 1e-3` and $|\operatorname{mean}(r) - 1.0| < 10^{-2}$ (contrastive hyperspheres such as CLIP).
- `is_constant_norm`: `norm_cv < 1e-2` and $\operatorname{mean}(r) > 10^{-6}$ (catches LayerNorm / RMSNorm $\sqrt{d}$ spheres).
- `is_nonnegative`: $\min(U) \ge -10^{-6}$; `active_fraction` $= \operatorname{mean}(|U| > 10^{-6})$.
- `dead_feature_fraction`: fraction of columns $j$ with $\max_i u_{ij} \le 0$ if `is_nonnegative`, else $\max_i |u_{ij}| \le 10^{-6}$.

## 2. Supply–Demand Geometry (SADL)

Following SADL (`arXiv:2611.21596v1`), let $\mu_U = \frac{1}{N}\sum_{i=1}^N u_i$, $U_c = U - \mu_U$, $\Sigma_U = \frac{1}{N} U_c^\top U_c$, and per-coordinate raw energy $e_U = \max\!\left(\frac{\|U\|_F^2}{N d_U}, \varepsilon\right)$.

### Centered-Energy Fraction ($f_U$)

$$
f_U = \operatorname{clip}\!\left(\frac{\operatorname{tr}(\Sigma_U)}{d_U \, e_U},\; 0,\; 1\right)
$$ (eq-f-u)

$f_U \in [0, 1]$ measures the fraction of total representation energy carried by centered variance rather than a shared mean offset. Guards:

- `COLLAPSED` (`[ERROR]`) if $f_U < 0.05$; `DEGRADED` (`[WARNING]`) if $0.05 \le f_U < 0.50$.
- `numerical_floor = True` if $f_U < 10^{-6}$, which gates all centered scale-invariant spectral ranks to `NaN` so isotropic floating-point noise cannot masquerade as high rank.

### Spectral Excitation ($F_{\text{exc}}$)

With $m_U = \min(d_U, N - 1)$ and positive scale $\gamma > 0$ (default $\gamma = 1.0$):

$$
F_{\text{exc}}(U) = \frac{\log\det\!\left(I + \frac{\gamma}{e_U}\Sigma_U\right)}{m_U \log\!\left(1 + \gamma \frac{d_U}{m_U}\right)}
$$ (eq-f-exc)

Evaluated via `eigvalsh` on the smaller of $U_c^\top U_c / N$ or $U_c U_c^\top / N$. Unlike pure rank ratios, {eq}`eq-f-exc` drops smoothly to $0$ under both dimensional collapse and shared-mean collapse.

### Backbone-to-Projector Transmission ($F_{\text{tr}}$)

When both backbone $H \in \mathbb{R}^{N \times d_H}$ and projector endpoint $Z \in \mathbb{R}^{N \times d_Z}$ are provided, let $\Sigma_{HZ} = \frac{1}{N} H_c^\top Z_c$, $\tau_U = \max(\operatorname{tr}(\Sigma_U)/d_U, \varepsilon)$, and $A_U = \Sigma_U + \rho \tau_U I$ ($\rho = 10^{-3}$). From the top $m = \min(d_H, d_Z, N - 1)$ singular values $s_1, \dots, s_m$ of $K = A_H^{-1/2} \Sigma_{HZ} A_Z^{-1/2}$:

$$
F_{\text{tr}}(H, Z) = \frac{1}{m} \sum_{i=1}^{m} \frac{\log(1 + \gamma s_i^2)}{\log(1 + \gamma)}
$$ (eq-f-tr)

## 3. Rényi Spectral Profile & Decay Exponent

From positive centered covariance eigenvalues $\lambda_1 \ge \dots \ge \lambda_k > \varepsilon$ with $q_i = \lambda_i / \sum_j \lambda_j$ (all gated to `NaN` when `numerical_floor = True`):

$$
\text{erank} = \exp\!\left(-\sum_{i=1}^k q_i \log q_i\right), \quad
\text{PR} = \frac{1}{\sum_{i=1}^k q_i^2}, \quad
\text{NESum} = \frac{\sum_{i=1}^k \lambda_i}{\lambda_1}
$$ (eq-renyi)

- **`rankme`** operates on the *uncentered* singular values $\sigma_i$ of $U$ ($p_i = \sigma_i / \sum_j \sigma_j + 10^{-7}$, $\exp(-\sum p_i \log p_i)$) for continuity with Garrido et al. (ICML 2023). A large mean offset collapses `rankme` toward $1$ even when centered `PR` stays high.
- **`alpha_req`** is the negative OLS slope of $\log \lambda_i$ vs. $\log i$ across the $[10\%, 90\%]$ positive rank band (falling back to all positive modes when $k < 10$).

> **Blind spot:** Scale-invariant spectral ranks in {eq}`eq-renyi` are blind to shared-mean and scale shrinkage; always read them alongside $f_U$ ({eq}`eq-f-u`) and $F_{\text{exc}}$ ({eq}`eq-f-exc`).

## 4. Local Manifold & Hubness Geometry

On up to `max_knn_samples = 4096` deterministically subsampled nonzero rows L2-normalized to the unit sphere, `zaudit` computes chunked exact cosine distances $d_{\cos}(u, v) = \operatorname{clip}(1 - \hat{u}^\top \hat{v}, 0, 2)$. Inside `audit_rollout` (when $E \ge 2$), same-episode pairs are masked to $+\infty$ so smooth temporal trajectories cannot create artificial nearest-neighbor collisions.

- **Cosine TwoNN (`two_nn_id`):** Using 1st and 2nd nearest-neighbor distances $(r_1, r_2)$ with $\mu_i = r_{2,i} / r_{1,i}$, drop the top 10% extreme ratios and fit origin-anchored OLS of $-\log(1 - F_{\text{emp}}(\mu))$ on $\log \mu$. Compare `two_nn_to_erank` $= \text{TwoNN} / \text{erank}$.
- **Nearest-to-Median Distance Ratio (`r1_to_median_dist`):**

$$
\text{r1\_to\_median\_dist} = \frac{\operatorname{median}(r_1)}{\operatorname{median}(d_{\cos,\text{pair}}) + \varepsilon}
$$ (eq-r1-med)

Because TwoNN is locally scale-invariant, tight isotropic $d$-dimensional blobs around discrete simplex vertices can preserve high `two_nn_id` while collapsing {eq}`eq-r1-med` toward $0$. `CLUSTER_COLLAPSE` fires `[ERROR]` for $< 0.02$ and `[WARNING]` for $[0.02, 0.05)$ (calibrated for 0% false positives across isotropic Gaussians $d \in \{8, 16, 64, 192\}$). Continuous low-DoF physical manifolds ($f_U > 0.80$, `dead_feature_fraction == 0`, `r1_to_median_dist >= 0.04`) downgrade `NONLINEAR_MODE_COLLAPSE` to `[INFO]`.

- **Hubness Skewness (`hubness_skew`):** Sample skewness of reverse $k$-NN counts $N_k(i)$ in cosine space; warns (`HIGH_HUBNESS`) above `2.0`.

## 5. Auto-Gated Gaussian KL Lens

When $N < 2 d_U$, $U$ is projected onto a deterministic thin-QR orthonormal slice $Q \in \mathbb{R}^{d_U \times d'}$ ($d' = \max(2, N // 2)$) and `sliced = True` is stamped. With $\varepsilon_{\text{kl}} = 10^{-4}$:

$$
\text{KL}_{\text{full}} = \frac{\|\mu\|_2^2 + \operatorname{tr}(\Sigma) - \log\det(\Sigma + \varepsilon_{\text{kl}} I) - d'}{2 d'}, \quad
\text{KL}_{\text{diag}} = \frac{\sum_j (\mu_j^2 + \Sigma_{jj} - \log(\Sigma_{jj} + \varepsilon_{\text{kl}}) - 1)}{2 d'}
$$ (eq-kl)

and `kl_gap` $= \text{KL}_{\text{full}} - \text{KL}_{\text{diag}}$. **Auto-gate:** `gaussianity_informational_only` is set to `True` (suppressing `CORRELATED_COLLAPSE`) whenever `is_unit_norm`, `is_constant_norm`, `is_nonnegative`, `active_fraction < 0.85`, `sliced`, or $N < 5 d_U$.
