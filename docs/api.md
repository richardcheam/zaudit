# Python API & CLI Reference

## Tier A: Geometry & Rollout Diagnostics

```{eval-rst}
.. autofunction:: zaudit.profile_geometry
.. autofunction:: zaudit.audit_embeddings
.. autofunction:: zaudit.audit_rollout
```

## Tier B: Pure-Array Counterfactual & Planning Audits

```{eval-rst}
.. autofunction:: zaudit.audit_branches
.. autofunction:: zaudit.branch_decompose
.. autofunction:: zaudit.pcse_oracle_audit
.. autofunction:: zaudit.plan_real_spearman
.. autofunction:: zaudit.action_nuisance_ratio
```

## Reporting & Optional Visualization

```{eval-rst}
.. autoclass:: zaudit.AuditReport
   :members:
.. autoclass:: zaudit.Flag
   :members:
.. autofunction:: zaudit.plot_audit
.. autofunction:: zaudit.plot_branches
```

## CLI Reference (`zaudit audit`)

```bash
zaudit audit path/to/dump.npz \
  [--compare other.npz] \
  [--json report.json] \
  [--plot xray.png] \
  [--n-boot 200] \
  [--surprise-scale {std,mad,quantile}] \
  [--tau-wake 2.0] \
  [--tau-switch 4.0] \
  [--persistence 3] \
  [--seed 0]
```

### `.npz` Auto-Detection Conventions

1. **Tier B Counterfactual (`audit_branches`):** Activated if any of `Z_pred_branches`, `Z_real_branches`, `C_lat`, or `dZ_clean` is present (also forwards optional `Z_goal`, `C_real`, `dZ_noisy`).
2. **Tier A Rollout (`audit_rollout`):** Activated if 3D `Z` (`[E, T, d]`) is present (forwards optional `Z_pred`, `H`, `A`, `Z_pred_1step`, `Z_pred_action_swap`, `Z_pred_base`, `surprise_scores`, `regime_labels`, `calib_episodes`, `valid_mask`).
3. **Tier A Static Geometry (`audit_embeddings`):** Activated if 2D `H` (with optional 2D `Z`) or 2D `Z` is present.
