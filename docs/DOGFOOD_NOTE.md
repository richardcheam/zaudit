# Local Dogfooding Note (`zaudit` v0.1.0)

## Scope & Artifacts Audited
Read-only inspection of sibling research repositories located two cached rollout `.npz` dumps from a WakeJEPA Ant control evaluation (`ant_default_combined.npz`, `T=302`, and `ant_wakejepa_combined.npz`, `T=258`). Both archives store streaming `surprise` scalars, `replanning` event flags, and RGB frames (no standalone cached latent `Z`/`H` arrays were present on disk).

Each rollout was split 50/50 into a calibration first half and a held-out second half and audited with `audit_rollout(..., surprise_scores=..., regime_labels=replanning, calib_episodes=[0], tau_wake=2.0, tau_switch=4.0, persistence=3)`.

## Findings

| Rollout | `mu_nom` | `sigma_nom` | `nominal_fpr_wake` | `switch_auroc` (vs `replanning`) | `detection_rate` (`tau_switch=4, p=3`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ant_default_combined` | `4.2955` | `5.3729` | `0.000` | `0.4916` | `0.000` |
| `ant_wakejepa_combined` | `0.4213` | `3.0937` | `0.000` | `0.6380` | `0.000` |

## Diagnostic Takeaway
- **Actionable signal beyond aggregate reward/MSE:** `zaudit` immediately separated the two controllers on surprise calibration: `ant_default_combined` had a high nominal surprise baseline (`mu_nom = 4.30`) and chance-level separation against replanning events (`switch_auroc = 0.492`), whereas `ant_wakejepa_combined` cut nominal surprise by ~10× (`mu_nom = 0.42`) and improved `switch_auroc` to `0.638`.
- **Threshold calibration insight:** Both rollouts had `detection_rate = 0.0` at `tau_switch = 4.0, persistence = 3` because heavy-tailed calibration spikes inflated `sigma_nom` (`3.09`–`5.37`), immediately pointing to robust/median-MAD scaling or lower `tau_switch` tuning for streaming triggers.
- **Limitation noted:** Because these cached archives lacked saved latent `Z`/`H` trajectories, representation-geometry audits on real JEPA/world-model latents remain to be run once latent dumps are logged; Tier A already surfaced actionable calibration diagnostics without needing simulator-backed Tier B (`v0.2`) yet.

## `v0.1.1` Robust MAD Addendum (`surprise_scale="std"` vs `"mad"`)

| Rollout | Scale | `center` | `scale` | `tail_inflation_ratio` | `nominal_fpr_wake` | `switch_auroc` | `detection_rate` | `mean_detection_delay` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ant_default_combined` | `std` | `4.2955` | `5.3729` | `3.48` | `0.000` | `0.4916` | `0.000` | `NaN` |
| `ant_default_combined` | `mad` | `3.4426` | `1.5420` | `3.48` | `0.000` | `0.4916` | `0.000` | `NaN` |
| `ant_wakejepa_combined` | `std` | `0.4213` | `3.0937` | `3.76` | `0.000` | `0.6380` | `0.000` | `NaN` |
| `ant_wakejepa_combined` | `mad` | `0.0000` | `0.8227` | `3.76` | `0.148` | `0.6380` | `0.500` | `26.0` |

Both traces automatically trigger `HEAVY_TAILED_SURPRISE_BASELINE` under `std` (`tail_inflation_ratio` 3.48–3.76). Switching to `surprise_scale="mad"` reduces the WakeJEPA calibration scale ~3.8× (`3.0937 -> 0.8227`), keeps `nominal_fpr_wake` below `0.15`, and recovers switch detection (`0.000 -> 0.500`, `mean_detection_delay = 26.0`) while leaving the chance-level default controller at `0.000`.
