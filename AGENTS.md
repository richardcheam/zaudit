# AGENTS.md — `zaudit` Repository Invariants

## Mission & Scope Boundary
- `zaudit` is a lean, CPU-first, simulator-free, architecture-agnostic Python diagnostic library for self-supervised representations and latent world models.
- **Tier A only (v0.1.0):** All audits operate purely on cached arrays (`H`, `Z`, `Z_pred`, optional `A`, `Z_pred_1step`, `Z_pred_action_swap`, `surprise_scores`, `regime_labels`).
- **Out of scope for v0.1.0:** Same-start counterfactual simulator branching (`Q/g/c`), `P/C/S/E` oracles, CEM-stage Spearman, `Q_{A/N}`, UMAP/t-SNE scatter plots, BCa bootstrap, and HTML dashboards.

## Hard Technical Invariants
1. **100% Local CPU & Pure Dependencies:**
   - Core runtime dependencies are strictly `numpy>=1.24` and `scipy>=1.10`.
   - `matplotlib>=3.8` is strictly optional under `[viz]`; importing `zaudit` without `matplotlib` must always succeed, and calling `plot_audit` without `matplotlib` must raise a clear `ImportError`.
   - Zero hard dependencies on `torch`, `jax`, `gymnasium`, or `mujoco`. Accept Torch/JAX/NumPy arrays transparently via duck-typing (`x.detach().cpu().numpy()` if available, else `np.asarray(x)`).
2. **`float64` Linear Algebra:**
   - All internal linear algebra (covariances, eigendecompositions, SVD, Ridge GCV, distances, KL) runs in `np.float64` with `eps = 1e-12`.
   - Scale-invariant spectral ratios (`erank`, `pr`, `nesum`, `alpha_req`) are gated to `NaN` when `f_U < 1e-6` (`numerical_floor=True`) so isotropic floating-point noise cannot masquerade as high rank.
3. **Epistemic Discipline:**
   - Every diagnostic is a scoped instrument with explicit blind-spot caveats. Never collapse diagnostics into a single universal quality score.
   - Always surface guard badges (`sliced`, `numerical_floor`, `informational_only`) and explicit caveats in reports and plots.
4. **Determinism & Performance:**
   - Fixed `seed` must produce bitwise-identical JSON reports.
   - `audit_rollout` on `E=64, T=64, H=20, d=192, d_a=4` (`N=4096`) must complete in `< 2.0s` (`n_boot=0`) and `< 3.0s` (`n_boot=1000`) on CPU.
5. **Verification:**
   - Run `uv run ruff check .` and `uv run pytest` in both core-only and `[viz]` environments before finalizing changes.
