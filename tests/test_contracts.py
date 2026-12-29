"""Contract tests: numerical guards, profiles, duck-typing, CLI, determinism, viz layout."""

from __future__ import annotations

import builtins
import json
import math
import sys
import warnings

import numpy as np
import pytest

from zaudit import (
    AuditReport,
    audit_branches,
    audit_embeddings,
    audit_rollout,
    plot_audit,
    plot_branches,
)
from zaudit.__main__ import main as cli_main


class _FakeTorchTensor:
    """Minimal duck-typed Torch tensor (detach -> cpu -> numpy)."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr.astype(np.float32)

    def detach(self) -> _FakeTorchTensor:
        return self

    def cpu(self) -> _FakeTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeJaxArray:
    """Minimal duck-typed JAX array (__array__)."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr.astype(np.float32)

    def __array__(self, dtype=None) -> np.ndarray:
        return np.asarray(self._arr, dtype=dtype)


def test_constant_array_numerical_floor_nan_in_python_and_null_in_json():
    """Constant array triggers numerical_floor=True, NaN in Python, and strict null in JSON."""
    H_const = np.full((128, 16), 5.0, dtype=np.float64)
    rep = audit_embeddings(H_const, seed=0)
    gH = rep.geometry["H"]

    assert gH["f_U"] < 1e-6
    assert gH["numerical_floor"] is True
    for key in ("erank", "pr", "nesum", "alpha_req"):
        assert math.isnan(gH[key])
    assert math.isfinite(gH["rankme"]) and gH["rankme"] < 1.5

    as_dict = rep.to_dict()
    parsed = json.loads(rep.to_json())
    for key in ("erank", "pr", "nesum", "alpha_req"):
        assert as_dict["geometry"]["H"][key] is None
        assert parsed["geometry"]["H"][key] is None
    assert rep.has_flag("COLLAPSED")


def test_rankme_vs_pr_separation_on_shifted_isotropic_cloud():
    """RankMe (uncentered) collapses on a far-off mean while centered PR stays high."""
    rng = np.random.default_rng(1)
    H = rng.standard_normal((512, 16)) + 50.0
    gH = audit_embeddings(H, seed=0).geometry["H"]
    assert gH["f_U"] < 0.05 and gH["numerical_floor"] is False
    assert gH["pr"] > 12.0 and gH["rankme"] < 2.0


def test_unit_norm_hypersphere_and_thin_qr_slicing():
    """Unit-norm CLIP/SimCLR-like spaces set informational_only; N < 2*d triggers slicing."""
    rng = np.random.default_rng(2)
    raw = rng.standard_normal((512, 16)) * 0.05 + 1.0
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    rep_u = audit_embeddings(unit, seed=0)
    assert rep_u.profile["H"]["is_unit_norm"] is True
    assert rep_u.geometry["H"]["gaussianity_informational_only"] is True
    assert not rep_u.has_flag("CORRELATED_COLLAPSE")

    rep_s = audit_embeddings(rng.standard_normal((20, 32)), seed=0)
    assert rep_s.geometry["H"]["sliced"] is True


def test_sparse_nonnegative_relu_profile_and_autogate():
    """Sparse ReLU (LpWM-like: ~50% active, 20% dead columns) is profiled and auto-gated."""
    rng = np.random.default_rng(202)
    H = np.maximum(rng.standard_normal((512, 20)), 0.0)
    H[:, :4] = 0.0  # 4/20 = 20% dead columns
    rep = audit_embeddings(H, seed=0)
    pH = rep.profile["H"]

    assert pH["is_nonnegative"] is True
    assert abs(pH["dead_feature_fraction"] - 0.20) < 1e-9
    assert 0.35 <= pH["active_fraction"] <= 0.45
    assert rep.geometry["H"]["gaussianity_informational_only"] is True
    assert not rep.has_flag("CORRELATED_COLLAPSE")


def test_passive_video_wm_and_external_surprise_scores():
    """A=None skips action probes; external surprise_scores calibrates without Z_pred_1step."""
    rng = np.random.default_rng(203)
    E, T, d = 16, 20, 12
    Z = rng.standard_normal((E, T, d))
    Z_pred = Z[:, 1:9, :] + 0.15 * rng.standard_normal((E, 8, d))

    rep_passive = audit_rollout(Z, Z_pred, A=None, n_boot=50, seed=0)
    assert "r2_idm_real" not in rep_passive.rollout
    assert "drift_mean" in rep_passive.rollout

    # External DreamerV3-style scalar KL surprise without Z_pred or Z_pred_1step
    scores = rng.normal(1.0, 0.2, size=(E, T - 1))
    regimes = np.zeros((E, T - 1), dtype=np.int64)
    regimes[8:, 10:] = 1
    scores[8:, 10:] = rng.normal(3.5, 0.2, size=(8, T - 1 - 10))
    rep_ext = audit_rollout(
        Z,
        surprise_scores=scores,
        regime_labels=regimes,
        calib_episodes=np.arange(8),
        n_boot=0,
        seed=0,
    )
    assert rep_ext.rollout["switch_auroc"] > 0.95
    assert math.isfinite(rep_ext.rollout["mean_detection_delay"])


def test_duck_typing_torch_and_jax():
    """Torch-like and JAX-like wrappers produce identical results to NumPy without imports."""
    rng = np.random.default_rng(3)
    H_np = rng.standard_normal((128, 12)).astype(np.float32)
    r_np = audit_embeddings(H_np, seed=7)
    r_th = audit_embeddings(_FakeTorchTensor(H_np), seed=7)
    r_jx = audit_embeddings(_FakeJaxArray(H_np), seed=7)
    assert r_np.to_json() == r_th.to_json() == r_jx.to_json()


def test_determinism_and_cli_smoke(tmp_path, capsys):
    """Identical seeds give bitwise-identical JSON; CLI audits both 2D and 3D .npz dumps."""
    rng = np.random.default_rng(4)
    E, T, d = 12, 16, 10
    Z = rng.standard_normal((E, T, d))
    Z_pred = Z[:, 1:7, :] + 0.1 * rng.standard_normal((E, 6, d))
    A = rng.standard_normal((E, T - 1, 3))
    Z_1step = Z[:, 1:, :] + 0.1 * rng.standard_normal((E, T - 1, d))
    Z_swap = Z[:, 1:7, :] + 0.5 * rng.standard_normal((E, 6, d))

    a1 = audit_rollout(
        Z, Z_pred, A=A, Z_pred_1step=Z_1step, Z_pred_action_swap=Z_swap, n_boot=200, seed=42
    )
    a2 = audit_rollout(
        Z, Z_pred, A=A, Z_pred_1step=Z_1step, Z_pred_action_swap=Z_swap, n_boot=200, seed=42
    )
    assert a1.to_json() == a2.to_json()
    assert "r_act_exceedance" in a1.rollout

    # CLI smoke test on 2D embedding dump and 3D rollout dump
    emb_npz = tmp_path / "emb.npz"
    np.savez(emb_npz, H=rng.standard_normal((64, 8)))
    emb_json = tmp_path / "emb.json"
    assert cli_main(["audit", str(emb_npz), "--json", str(emb_json)]) == 0
    assert emb_json.exists() and "# zaudit Report" in capsys.readouterr().out

    roll_npz = tmp_path / "roll.npz"
    np.savez(roll_npz, Z=Z, Z_pred=Z_pred, A=A)
    roll_json = tmp_path / "roll.json"
    assert (
        cli_main(
            [
                "audit",
                str(roll_npz),
                "--json",
                str(roll_json),
                "--n-boot",
                "20",
                "--surprise-scale",
                "mad",
                "--tau-wake",
                "2.5",
                "--tau-switch",
                "3.5",
                "--persistence",
                "1",
            ]
        )
        == 0
    )
    parsed = json.loads(roll_json.read_text(encoding="utf-8"))
    assert "drift_mean" in parsed["rollout"]
    assert parsed["rollout"]["surprise_scale_requested"] == "mad"
    assert parsed["rollout"]["surprise_scale_used"] == "mad"
    assert parsed["rollout"]["persistence"] == 1
    assert parsed["rollout"]["tau_wake"] == 2.5
    assert parsed["rollout"]["tau_switch"] == 3.5


def test_zero_mad_fallbacks_and_invalid_surprise_scale():
    """Zero-MAD triggers iqr/std fallback cleanly; invalid surprise_scale raises ValueError."""
    rng = np.random.default_rng(204)
    E, T, d = 10, 20, 6
    Z = rng.standard_normal((E, T, d))

    # Case A: >50% zeros so MAD == 0, but upper quartile > 0 so IQR > 0 -> iqr_fallback
    scores_iqr = np.zeros((E, T - 1), dtype=np.float64)
    scores_iqr[:, -6:] = 2.0  # 6/19 (~31.6%) non-zero -> median=0, MAD=0, p75=2.0
    rep_iqr = audit_rollout(Z, surprise_scores=scores_iqr, surprise_scale="mad", n_boot=0, seed=0)
    assert rep_iqr.rollout["surprise_scale_used"] == "iqr_fallback"
    assert math.isnan(rep_iqr.rollout["tail_inflation_ratio"])
    assert np.all(np.isfinite(rep_iqr.curves["s_t_example"]))
    assert any("iqr_fallback" in c for c in rep_iqr.caveats)

    # Case B: strictly constant stream -> MAD == 0 and IQR == 0 -> std_fallback (finite s_t)
    scores_const = np.full((E, T - 1), 1.5, dtype=np.float64)
    rep_const = audit_rollout(
        Z, surprise_scores=scores_const, surprise_scale="mad", n_boot=0, seed=0
    )
    assert rep_const.rollout["surprise_scale_used"] == "std_fallback"
    assert np.all(np.isfinite(rep_const.curves["s_t_example"]))
    assert any("std_fallback" in c for c in rep_const.caveats)

    # Case C: invalid surprise_scale raises ValueError
    with pytest.raises(ValueError, match="surprise_scale"):
        audit_rollout(Z, surprise_scores=scores_const, surprise_scale="bad", n_boot=0)  # type: ignore[arg-type]


def test_cross_episode_knn_and_layernorm_autogate():
    """Smooth trajectories avoid false CLUSTER_COLLAPSE; LayerNorm sqrt(d) sphere auto-gates KL."""
    rng = np.random.default_rng(205)
    # 1. Smooth multi-episode random walk: tiny within-episode steps, distinct episodes
    E, T, d = 24, 15, 16
    Z = np.zeros((E, T, d), dtype=np.float64)
    Z[:, 0] = rng.standard_normal((E, d))
    for t in range(T - 1):
        Z[:, t + 1] = Z[:, t] + 0.01 * rng.standard_normal((E, d))
    rep_roll = audit_rollout(Z, n_boot=0, seed=0)
    assert rep_roll.geometry["Z"]["r1_to_median_dist"] > 0.15
    assert not rep_roll.has_flag("CLUSTER_COLLAPSE")

    # 2. LayerNorm constant-radius sphere (norm = sqrt(d), not 1.0) auto-gates Gaussian KL
    raw = rng.standard_normal((512, 32)) * 0.1 + 1.0
    ln = raw / np.linalg.norm(raw, axis=1, keepdims=True) * math.sqrt(32.0)
    rep_ln = audit_embeddings(ln, seed=0)
    assert rep_ln.profile["H"]["is_constant_norm"] is True
    assert rep_ln.profile["H"]["is_unit_norm"] is False
    assert rep_ln.geometry["H"]["gaussianity_informational_only"] is True
    assert not rep_ln.has_flag("CORRELATED_COLLAPSE")


def test_multiregime_integer_switches_and_t0_onset():
    """Integer regime_labels (0 -> 1 -> 2 -> 0) and t0=0 onsets are scored cleanly."""
    rng = np.random.default_rng(206)
    E, T, d = 16, 40, 8
    Z = rng.standard_normal((E, T, d))

    # Multi-phase 0 -> 1 -> 2 -> 0 on held-out episodes (8..15)
    scores = rng.normal(0.5, 0.15, size=(E, T - 1))
    regimes = np.zeros((E, T - 1), dtype=np.int64)
    regimes[8:, 10:18] = 1
    regimes[8:, 18:28] = 2
    scores[8:, 10:28] = rng.normal(3.0, 0.2, size=(8, 18))
    rep = audit_rollout(
        Z,
        surprise_scores=scores,
        regime_labels=regimes,
        calib_episodes=np.arange(8),
        tau_wake=2.0,
        tau_switch=4.0,
        persistence=3,
        n_boot=0,
        seed=0,
    )
    r = rep.rollout
    assert r["n_regime_transitions"] == 16  # 8 episodes * (0->1 and 1->2)
    assert r["detection_rate"] == 1.0
    assert r["n_return_to_nominal"] == 8
    assert r["recovery_rate"] == 1.0
    assert r["switch_auroc"] > 0.99

    # t0 = 0 shift onset (impulse at step 0 with persistence=1)
    scores0 = rng.normal(0.5, 0.15, size=(E, T - 1))
    reg0 = np.zeros((E, T - 1), dtype=np.int64)
    reg0[8:, 0] = 1
    scores0[8:, 0] = 5.0
    rep0 = audit_rollout(
        Z,
        surprise_scores=scores0,
        regime_labels=reg0,
        calib_episodes=np.arange(8),
        persistence=1,
        n_boot=0,
        seed=0,
    )
    assert rep0.rollout["n_regime_transitions"] == 8
    assert rep0.rollout["detection_rate"] == 1.0
    assert rep0.rollout["mean_detection_delay"] == 0.0


def test_ragged_vs_valid_mask_parity_and_dense_equivalence():
    """Ragged list[ndarray] matches padded+valid_mask bitwise, and equal lengths match dense."""
    rng = np.random.default_rng(207)
    E, d, d_a = 12, 10, 3
    lens = [8, 12, 10, 14, 9, 11, 13, 10, 12, 8, 14, 10]
    T_max = max(lens)

    Z_list = [rng.standard_normal((L, d)) for L in lens]
    A_list = [rng.standard_normal((L - 1, d_a)) for L in lens]
    Zp_list = [
        z[1 : min(6, len(z))] + 0.1 * rng.standard_normal((min(5, len(z) - 1), d)) for z in Z_list
    ]

    Z_pad = np.zeros((E, T_max, d))
    A_pad = np.zeros((E, T_max - 1, d_a))
    Zp_pad = np.zeros((E, 5, d))
    vm = np.zeros((E, T_max), dtype=bool)
    for i, L in enumerate(lens):
        Z_pad[i, :L] = Z_list[i]
        A_pad[i, : L - 1] = A_list[i]
        Zp_pad[i, : Zp_list[i].shape[0]] = Zp_list[i]
        vm[i, :L] = True

    r_rag = audit_rollout(Z_list, Zp_list, A=A_list, n_boot=100, seed=7)
    r_pad = audit_rollout(Z_pad, Zp_pad, A=A_pad, valid_mask=vm, n_boot=100, seed=7)
    assert r_rag.to_json() == r_pad.to_json()
    assert r_rag.rollout["min_episode_len"] == 8
    assert r_rag.rollout["max_episode_len"] == 14
    assert r_rag.rollout["valid_step_fraction"] < 1.0

    # Equal-length ragged list matches dense array on core metrics
    Z_eq = rng.standard_normal((E, 10, d))
    Zp_eq = Z_eq[:, 1:6, :] + 0.1 * rng.standard_normal((E, 5, d))
    r_dense = audit_rollout(Z_eq, Zp_eq, n_boot=100, seed=7)
    r_eq = audit_rollout(
        [Z_eq[i] for i in range(E)], [Zp_eq[i] for i in range(E)], n_boot=100, seed=7
    )
    assert abs(r_dense.rollout["drift_mean"] - r_eq.rollout["drift_mean"]) < 1e-12
    assert abs(r_dense.geometry["Z"]["erank"] - r_eq.geometry["Z"]["erank"]) < 1e-12


def test_paired_z_pred_base_improvement_and_regression():
    """Paired Z_pred_base reports win-rate/delta CI and flags REGRESSION_VS_BASE when worse."""
    rng = np.random.default_rng(208)
    E, T, d, H = 20, 14, 12, 8
    Z = np.cumsum(rng.standard_normal((E, T, d)) * 0.4, axis=1)
    Z_good = Z[:, 1 : 1 + H, :] + 0.05 * rng.standard_normal((E, H, d))
    Z_bad = Z[:, 1 : 1 + H, :] + 0.35 * rng.standard_normal((E, H, d))

    rep_imp = audit_rollout(Z, Z_good, Z_pred_base=Z_bad, n_boot=200, seed=0)
    assert rep_imp.rollout["delta_drift_mean"] < 0.0
    assert rep_imp.rollout["episode_win_rate"] == 1.0
    assert rep_imp.rollout["mse_rel_improvement"] > 0.5
    assert not rep_imp.has_flag("REGRESSION_VS_BASE")

    rep_reg = audit_rollout(Z, Z_bad, Z_pred_base=Z_good, n_boot=200, seed=0)
    assert rep_reg.rollout["delta_drift_mean"] > 0.0
    assert rep_reg.ci_95["delta_drift_mean"][0] > 0.0
    assert rep_reg.rollout["episode_win_rate"] == 0.0
    assert rep_reg.has_flag("REGRESSION_VS_BASE")


def test_quantile_fallback_chain_and_cli_tier_b(tmp_path, capsys):
    """Quantile scale falls back to q99/std; CLI handles --surprise-scale quantile & Tier B."""
    rng = np.random.default_rng(209)
    E, T, d = 10, 30, 6
    Z = rng.standard_normal((E, T, d))

    # 97% exact zeros, 3% at 2.0 -> q95 == 0, q99 == 2.0 -> quantile_q99_fallback
    s_q99 = np.zeros((E, T - 1), dtype=np.float64)
    s_q99[:, -1] = 2.0  # 1/29 = 3.4% > 1%
    rep_q99 = audit_rollout(
        Z, surprise_scores=s_q99, surprise_scale="quantile", quantile_ref=0.95, n_boot=0, seed=0
    )
    assert rep_q99.rollout["surprise_scale_used"] == "quantile_q99_fallback"
    assert np.all(np.isfinite(rep_q99.curves["s_t_example"]))

    # Strictly constant -> std_fallback
    s_const = np.ones((E, T - 1), dtype=np.float64)
    rep_st = audit_rollout(Z, surprise_scores=s_const, surprise_scale="quantile", n_boot=0, seed=0)
    assert rep_st.rollout["surprise_scale_used"] == "std_fallback"
    assert rep_st.has_flag("DEGENERATE_SURPRISE_BASELINE")

    # CLI --surprise-scale quantile
    npz_q = tmp_path / "q.npz"
    np.savez(npz_q, Z=Z, surprise_scores=s_q99)
    out_q = tmp_path / "q.json"
    assert (
        cli_main(["audit", str(npz_q), "--surprise-scale", "quantile", "--json", str(out_q)]) == 0
    )
    assert json.loads(out_q.read_text())["rollout"]["surprise_scale_requested"] == "quantile"

    # CLI Tier B auto-detection
    S, K = 16, 12
    zp = rng.standard_normal((S, K, d))
    zr = zp + 0.2 * rng.standard_normal((S, K, d))
    npz_b = tmp_path / "tier_b.npz"
    np.savez(npz_b, Z_pred_branches=zp, Z_real_branches=zr)
    out_b = tmp_path / "tier_b.json"
    assert cli_main(["audit", str(npz_b), "--n-boot", "20", "--json", str(out_b)]) == 0
    assert "branch_decompose" in json.loads(out_b.read_text())["counterfactual"]
    assert "Counterfactual (Tier B)" in capsys.readouterr().out


def test_v021_signed_stream_and_degenerate_quantile():
    """Fix 1: Signed N(0,1) has zero_fraction_nom==0; all-zero quantile fires degenerate flags."""
    rng = np.random.default_rng(211)
    E, T, d = 16, 30, 8
    Z = rng.standard_normal((E, T, d))
    signed = rng.standard_normal((E, T - 1))
    rep_signed = audit_rollout(Z, surprise_scores=signed, surprise_scale="std", n_boot=0, seed=0)
    assert rep_signed.rollout["zero_fraction_nom"] == 0.0
    assert not rep_signed.has_flag("ZERO_INFLATED_SURPRISE_BASELINE")

    zeros = np.zeros((E, T - 1), dtype=np.float64)
    rep_deg = audit_rollout(Z, surprise_scores=zeros, surprise_scale="quantile", n_boot=0, seed=0)
    assert rep_deg.rollout["surprise_scale_used"] == "std_fallback"
    assert rep_deg.has_flag("DEGENERATE_SURPRISE_BASELINE")
    assert rep_deg.has_flag("ZERO_INFLATED_SURPRISE_BASELINE")


def test_v021_1step_fallback_no_multihorizon_pooling():
    """Fix 2: Fallback surprise without Z_pred_1step uses h=1 only (no heavy-tail inflation)."""
    rng = np.random.default_rng(212)
    E, T, d = 24, 10, 12
    Z = np.cumsum(rng.standard_normal((E, T, d)) * 0.3, axis=1)
    # Multi-step Z_pred with H == T-1 whose error grows sharply with horizon h=1..9
    noise_scale = np.linspace(0.05, 2.5, T - 1)[None, :, None]
    Z_pred = Z[:, 1:, :] + noise_scale * rng.standard_normal((E, T - 1, d))

    rep_auto = audit_rollout(Z, Z_pred, n_boot=0, seed=0)
    rep_h1 = audit_rollout(Z, Z_pred, Z_pred_1step=Z_pred[:, 0:1, :], n_boot=0, seed=0)
    assert abs(rep_auto.rollout["mu_nom"] - rep_h1.rollout["mu_nom"]) < 1e-12
    assert abs(rep_auto.rollout["sigma_nom"] - rep_h1.rollout["sigma_nom"]) < 1e-12
    assert not rep_auto.has_flag("HEAVY_TAILED_SURPRISE_BASELINE")
    assert any("h=1 only" in c for c in rep_auto.caveats)


def test_v021_surprise_mask_and_zero_warning_empty_drift():
    """Fix 3: surprise_mask keeps drift(h) intact; empty valid_mask[:,0] emits zero warnings."""
    rng = np.random.default_rng(213)
    E, T, d, H = 16, 20, 8, 6
    Z = np.cumsum(rng.standard_normal((E, T, d)) * 0.4, axis=1)
    Z_pred = Z[:, 1 : 1 + H, :] + 0.1 * rng.standard_normal((E, H, d))
    scores = rng.normal(1.0, 0.2, size=(E, T - 1))
    scores[:, :5] = 0.0  # Warmup zeros

    sm = np.ones((E, T - 1), dtype=bool)
    sm[:, :5] = False
    rep_sm = audit_rollout(Z, Z_pred, surprise_scores=scores, surprise_mask=sm, n_boot=50, seed=0)
    assert rep_sm.rollout["zero_fraction_nom"] == 0.0
    assert math.isfinite(rep_sm.rollout["drift_mean"]) and rep_sm.rollout["drift_mean"] < 0.5

    # Prefix-masked valid_mask[:, :5] = False must emit zero RuntimeWarnings
    vm = np.ones((E, T), dtype=bool)
    vm[:, :5] = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_empty = audit_rollout(Z, Z_pred, valid_mask=vm, n_boot=50, seed=0)
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warns) == 0
    assert math.isnan(rep_empty.rollout["drift_mean"])
    assert any("surprise_mask" in c for c in rep_empty.caveats)


def test_v021_low_dof_small_e_no_error_flags():
    """Fix 4: Healthy low-DoF continuous trajectory (r1/med ~ 0.045) fires zero [ERROR] flags."""
    rng = np.random.default_rng(214)
    E, T, d = 12, 16, 48
    # Smooth 4-DoF nonlinear embedding (high f_U, 0 dead features, moderate cross-ep r1/med)
    latent4 = np.cumsum(rng.standard_normal((E, T, 4)) * 0.25, axis=1)
    W = rng.standard_normal((4, d))
    Z = np.tanh(latent4 @ W) + 0.12 * rng.standard_normal((E, T, d))
    rep = audit_rollout(Z, n_boot=0, seed=0)
    errors = [f for f in rep.flags if f.severity == "error"]
    assert len(errors) == 0


def test_v021_per_transition_breakdown_and_late_horizon_divergence():
    """Fix 5: Per-transition breakdown isolates 0->1 vs 1->2; late divergence fires warning."""
    rng = np.random.default_rng(215)
    E, T, d = 16, 36, 8
    Z = np.cumsum(rng.standard_normal((E, T, d)) * 0.4, axis=1)

    # 0 -> 1 spikes (detected), 1 -> 2 is silent (missed), 2 -> 0 returns
    scores = rng.normal(0.5, 0.1, size=(E, T - 1))
    regimes = np.zeros((E, T - 1), dtype=np.int64)
    regimes[8:, 8:16] = 1
    regimes[8:, 16:26] = 2
    scores[8:, 8:16] = rng.normal(3.0, 0.15, size=(8, 8))  # 0->1 detected
    scores[8:, 16:26] = rng.normal(0.5, 0.1, size=(8, 10))  # 1->2 silent
    rep_tr = audit_rollout(
        Z,
        surprise_scores=scores,
        regime_labels=regimes,
        calib_episodes=np.arange(8),
        persistence=3,
        n_boot=0,
        seed=0,
    )
    by_tr = rep_tr.rollout["detection_rate_by_transition"]
    assert by_tr["0->1"]["detection_rate"] == 1.0
    assert by_tr["1->2"]["detection_rate"] == 0.0
    assert "Transitions:" in rep_tr.to_markdown()

    # Late-horizon divergence: slightly better at h=1..3, worse at h=6..8, mean delta near 0
    H = 8
    base_err = np.full((1, H, 1), 0.25)
    pred_err = np.linspace(0.20, 0.40, H)[None, :, None]
    eps_dir = rng.standard_normal((E, H, d))
    eps_dir /= np.linalg.norm(eps_dir, axis=-1, keepdims=True)
    Z_base = Z[:, 1 : 1 + H, :] + base_err * eps_dir
    Z_pred = Z[:, 1 : 1 + H, :] + pred_err * eps_dir
    rep_div = audit_rollout(Z, Z_pred, Z_pred_base=Z_base, n_boot=200, seed=0)
    assert rep_div.rollout["delta_drift_slope"] > 0.0
    assert rep_div.has_flag("LATE_HORIZON_DIVERGENCE")


def test_v021_underdetermined_idm_flag():
    """Fix 6: 2*d_Z > N_train fires [INFO] IDM_UNDERDETERMINED without false ACTION_BLIND."""
    rng = np.random.default_rng(216)
    E, T, d, d_a = 8, 6, 40, 4  # N_train = 5 * 5 = 25 < 2 * d = 80
    Z = rng.standard_normal((E, T, d))
    A = rng.standard_normal((E, T - 1, d_a))
    Z_pred = Z[:, 1:4, :] + 0.2 * rng.standard_normal((E, 3, d))
    rep = audit_rollout(Z, Z_pred, A=A, n_boot=0, seed=0)
    assert any(f.code == "IDM_UNDERDETERMINED" and f.severity == "info" for f in rep.flags)
    assert not rep.has_flag("ACTION_BLIND_PREDICTOR")


def test_validation_errors():
    """Invalid shapes or non-finite arrays raise ValueError."""
    with pytest.raises(ValueError):
        audit_embeddings(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        audit_embeddings(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        audit_rollout(np.zeros((4, 1, 8)))


def test_plot_audit_missing_matplotlib_raises_clean_importerror(monkeypatch):
    """When matplotlib is unavailable, plot_audit raises an actionable ImportError."""
    rep = audit_embeddings(np.random.default_rng(5).standard_normal((64, 8)), seed=0)
    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    monkeypatch.delitem(sys.modules, "matplotlib", raising=False)
    monkeypatch.delitem(sys.modules, "matplotlib.pyplot", raising=False)

    with pytest.raises(ImportError, match=r'pip install "zaudit\[viz\]"'):
        plot_audit(rep)


def test_plot_audit_layout_and_overlap_audit(tmp_path):
    """Automated viz.py layout check: non-empty PNG, guard badges, zero title/legend overlap."""
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(6)

    # Static 1x2 with active guard badges (sliced + informational_only)
    unit_small = rng.standard_normal((20, 32))
    unit_small /= np.linalg.norm(unit_small, axis=1, keepdims=True)
    rep_static = audit_embeddings(unit_small, seed=0)
    out1 = tmp_path / "static.png"
    fig1 = plot_audit(rep_static, save_path=out1)
    assert out1.exists() and out1.stat().st_size > 1000
    assert "H:sliced" in fig1.axes[0].get_title()
    assert "H:informational_only" in fig1.axes[0].get_title()

    # Rollout 2x2 overlay + automated bounding-box overlap check
    Z = rng.standard_normal((12, 16, 8))
    Z_pred = Z[:, 1:9, :] + 0.2 * rng.standard_normal((12, 8, 8))
    rep_a = audit_rollout(Z, Z_pred, n_boot=50, seed=0)
    rep_b = audit_rollout(Z, Z_pred + 0.5, n_boot=50, seed=0)
    out2 = tmp_path / "rollout.png"
    fig2 = plot_audit(rep_a, compare=rep_b, labels=("Healthy", "Drifting"), save_path=out2)
    assert out2.exists() and out2.stat().st_size > 1000
    assert isinstance(rep_a, AuditReport)

    fig2.canvas.draw()
    renderer = fig2.canvas.get_renderer()
    fig_box = fig2.bbox
    title_boxes = [ax.title.get_window_extent(renderer) for ax in fig2.axes]
    leg_boxes = [ax.get_legend().get_window_extent(renderer) for ax in fig2.axes if ax.get_legend()]
    for tb in title_boxes:
        assert tb.x0 >= fig_box.x0 - 2 and tb.x1 <= fig_box.x1 + 2
        assert tb.y0 >= fig_box.y0 - 2 and tb.y1 <= fig_box.y1 + 2
    for i, t1 in enumerate(title_boxes):
        for t2 in title_boxes[i + 1 :]:
            assert not t1.overlaps(t2), f"Panel titles overlap: {t1} vs {t2}"
    for tb, lb in zip(title_boxes, leg_boxes, strict=True):
        assert not tb.overlaps(lb), f"Panel title overlaps legend: {tb} vs {lb}"


def test_plot_branches_layout_and_overlap_audit(tmp_path):
    """Automated Tier B plot_branches bbox overlap check (and plot_audit auto-dispatch)."""
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(210)
    S, K, d = 24, 16, 12
    zr = rng.standard_normal((S, K, d))
    zp = zr + 0.25 * rng.standard_normal((S, K, d))
    zg = rng.standard_normal((S, d))
    cr = np.sum((zr - zg[:, None, :]) ** 2, axis=-1)
    cl = np.sum((zp - zg[:, None, :]) ** 2, axis=-1)
    dc = rng.standard_normal((S, 8, d))
    dn = dc[:, None, :, :] + 0.4 * rng.standard_normal((S, 2, 8, d))

    rep = audit_branches(
        Z_pred_branches=zp,
        Z_real_branches=zr,
        Z_goal=zg,
        C_real=cr,
        stages={"random": (cl, cr), "elite": (cl[:, :8], cr[:, :8])},
        dZ_clean=dc,
        dZ_noisy=dn,
        top_k=6,
        n_boot=50,
        seed=0,
    )
    out = tmp_path / "branches.png"
    fig = plot_audit(rep, save_path=out)  # tests auto-dispatch to plot_branches
    assert out.exists() and out.stat().st_size > 1000

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_box = fig.bbox
    title_boxes = [ax.title.get_window_extent(renderer) for ax in fig.axes]
    for tb in title_boxes:
        assert tb.x0 >= fig_box.x0 - 2 and tb.x1 <= fig_box.x1 + 2
        assert tb.y0 >= fig_box.y0 - 2 and tb.y1 <= fig_box.y1 + 2
    for i, t1 in enumerate(title_boxes):
        for t2 in title_boxes[i + 1 :]:
            assert not t1.overlaps(t2), f"Tier B panel titles overlap: {t1} vs {t2}"
    for ax in fig.axes:
        if ax.get_legend() is not None:
            assert not ax.title.get_window_extent(renderer).overlaps(
                ax.get_legend().get_window_extent(renderer)
            )
    assert plot_branches(rep) is not None
