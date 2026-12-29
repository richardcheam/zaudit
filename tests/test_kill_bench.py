"""Synthetic ground-truth pathology kill-test suite (Cases 1, 2, 3a, 3b, 4, 5; < 5s CPU)."""

from __future__ import annotations

import time

import numpy as np

from zaudit import (
    action_nuisance_ratio,
    audit_branches,
    audit_embeddings,
    audit_rollout,
    branch_decompose,
    pcse_oracle_audit,
    plan_real_spearman,
)


def _regular_simplex_vertices(d: int) -> np.ndarray:
    """Return (d + 1, d) centered regular simplex vertices with isotropic covariance."""
    eye = np.eye(d + 1, dtype=np.float64)
    centered = eye - eye.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    verts = centered @ vt[:d].T
    cov_scale = np.sqrt(np.mean(np.sum(verts**2, axis=1)) / d)
    return verts / cov_scale


def test_kill_1_bn_projector_shared_mean_collapse():
    """H has >99.9% energy in shared offset; BN projector Z looks isotropic."""
    rng = np.random.default_rng(101)
    H = 100.0 + 0.1 * rng.standard_normal((512, 32))
    Z = (H - H.mean(axis=0)) / (H.std(axis=0) + 1e-12)

    report = audit_embeddings(H, Z, seed=0)
    gH, gZ = report.geometry["H"], report.geometry["Z"]

    assert gH["f_U"] < 0.01
    assert gH["F_exc"] < 0.05
    assert report.has_flag("COLLAPSED")
    assert any(f.code == "COLLAPSED" and "[H]" in f.message for f in report.flags)
    assert gZ["erank"] > 20.0
    assert gZ["f_U"] > 0.99
    assert 0.0 <= report.geometry["F_tr"] <= 1.0 + 1e-6


def test_kill_2_correlated_gaussian_collapse():
    """Unit-variance marginals with strong off-diagonal correlation trigger kl_gap."""
    rng = np.random.default_rng(102)
    N, d = 1024, 16
    cov = np.full((d, d), 0.95, dtype=np.float64)
    np.fill_diagonal(cov, 1.0)
    H = rng.standard_normal((N, d)) @ np.linalg.cholesky(cov).T

    report = audit_embeddings(H, seed=0)
    gH = report.geometry["H"]

    assert not gH["gaussianity_informational_only"]
    assert gH["kl_diag"] < 0.05
    assert gH["kl_gap"] > 0.5
    assert report.has_flag("CORRELATED_COLLAPSE")


def test_kill_3a_manifold_simplex_mode_collapse():
    """1D tangential jitter around d+1 simplex vertices fools F_exc/erank, caught by TwoNN."""
    rng = np.random.default_rng(103)
    d = 16
    verts = _regular_simplex_vertices(d)
    tangents = rng.standard_normal((d + 1, d))
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    H = np.vstack(
        [
            verts[k : k + 1] + 0.02 * rng.uniform(-1.0, 1.0, (60, 1)) * tangents[k : k + 1]
            for k in range(d + 1)
        ]
    )

    report = audit_embeddings(H, seed=0)
    gH = report.geometry["H"]

    assert gH["F_exc"] > 0.85
    assert gH["erank"] > 12.0
    assert gH["two_nn_to_erank"] < 0.25
    assert gH["r1_to_median_dist"] < 0.05
    assert report.has_flag("NONLINEAR_MODE_COLLAPSE")
    assert any(f.code == "NONLINEAR_MODE_COLLAPSE" and f.severity == "error" for f in report.flags)


def test_kill_3b_isotropic_cluster_simplex_collapse():
    """Tight isotropic blobs (sigma=1e-3) fool F_exc/erank/TwoNN; caught by CLUSTER_COLLAPSE."""
    rng = np.random.default_rng(1031)
    d = 16
    verts = _regular_simplex_vertices(d)
    blobs = np.vstack(
        [verts[k : k + 1] + 1e-3 * rng.standard_normal((60, d)) for k in range(d + 1)]
    )

    rep_blobs = audit_embeddings(blobs, seed=0)
    gb = rep_blobs.geometry["H"]

    assert gb["F_exc"] > 0.85
    assert gb["erank"] > 12.0
    assert gb["two_nn_to_erank"] >= 0.25
    assert not rep_blobs.has_flag("NONLINEAR_MODE_COLLAPSE")
    assert gb["r1_to_median_dist"] < 0.05
    assert rep_blobs.has_flag("CLUSTER_COLLAPSE")

    # 0% false positives on healthy isotropic Gaussians across dimensions
    for dim in (8, 16, 64, 192):
        iso = np.random.default_rng(dim).standard_normal((512, dim))
        rep_iso = audit_embeddings(iso, seed=0)
        assert not rep_iso.has_flag("CLUSTER_COLLAPSE")


def test_kill_4_inertial_action_blind_predictor():
    """Predictor copying z_t + tiny noise fails both drift(h) and Ridge IDM R^2 gap."""
    rng = np.random.default_rng(104)
    E, T, d, d_a, H_len = 32, 24, 16, 4, 10
    B = rng.standard_normal((d_a, d)) * 0.5
    A = rng.standard_normal((E, T - 1, d_a))
    Z = np.zeros((E, T, d), dtype=np.float64)
    Z[:, 0] = rng.standard_normal((E, d))
    for t in range(T - 1):
        Z[:, t + 1] = 0.85 * Z[:, t] + A[:, t] @ B + 0.05 * rng.standard_normal((E, d))

    Z_pred = np.repeat(Z[:, 0:1, :], H_len, axis=1) + 1e-3 * rng.standard_normal((E, H_len, d))
    Z_pred_1step = Z[:, :-1, :] + 1e-3 * rng.standard_normal((E, T - 1, d))

    report = audit_rollout(Z, Z_pred, A=A, Z_pred_1step=Z_pred_1step, n_boot=200, seed=0)
    r = report.rollout

    assert r["drift_mean"] >= 0.95
    assert report.has_flag("WORSE_THAN_COPY")
    assert r["r2_idm_real"] >= 0.5
    assert r["r2_idm_pred"] < 0.15
    assert r["idm_r2_gap"] >= 0.25
    assert report.has_flag("ACTION_BLIND_PREDICTOR")


def test_kill_5_drifting_vs_clean_switch_surprise_stream():
    """Drifting nominal stream triggers SURPRISE_FPR_DRIFT; clean switch has high AUROC."""
    rng = np.random.default_rng(105)
    E, T, d = 20, 40, 8
    Z = rng.standard_normal((E, T, d))

    drift_scores = np.zeros((E, T - 1), dtype=np.float64)
    drift_scores[:10] = rng.normal(1.0, 0.2, size=(10, T - 1))
    drift_scores[10:] = rng.normal(2.2, 0.2, size=(10, T - 1))
    rep_drift = audit_rollout(
        Z, surprise_scores=drift_scores, calib_episodes=np.arange(10), n_boot=0, seed=0
    )
    assert rep_drift.rollout["nominal_fpr_wake"] > 0.15
    assert rep_drift.has_flag("SURPRISE_FPR_DRIFT")

    clean_scores = rng.normal(1.0, 0.2, size=(E, T - 1))
    regimes = np.zeros((E, T - 1), dtype=np.int64)
    regimes[10:, 20:] = 1
    clean_scores[10:, 20:] = rng.normal(3.0, 0.2, size=(10, T - 1 - 20))
    rep_switch = audit_rollout(
        Z,
        surprise_scores=clean_scores,
        regime_labels=regimes,
        calib_episodes=np.arange(10),
        tau_wake=2.0,
        tau_switch=4.0,
        persistence=3,
        n_boot=0,
        seed=0,
    )
    assert not rep_switch.has_flag("SURPRISE_FPR_DRIFT")
    assert rep_switch.rollout["switch_auroc"] > 0.90
    assert np.isfinite(rep_switch.rollout["mean_detection_delay"])
    assert rep_switch.rollout["mean_detection_delay"] >= 2.0  # 0-indexed min = persistence - 1
    assert rep_switch.rollout["detection_rate"] > 0.90


def test_kill_5c_heavy_tailed_nominal_spike_blinding():
    """Transient nominal spikes blind std calibration; surprise_scale='mad' recovers detection."""
    rng = np.random.default_rng(1053)
    E, T, d = 24, 50, 8
    Z = rng.standard_normal((E, T, d))
    scores = rng.normal(0.4, 0.15, size=(E, T - 1))
    # Inject 5% transient contact spikes across nominal steps
    spike_mask = rng.random((E, T - 1)) < 0.05
    scores[spike_mask] = 20.0

    # Sustained regime shift on held-out episodes (12..23) for the final 15 steps
    regimes = np.zeros((E, T - 1), dtype=np.int64)
    shift_start = (T - 1) - 15
    regimes[12:, shift_start:] = 1
    scores[12:, shift_start:] = rng.normal(2.5, 0.2, size=(12, 15))

    rep_std = audit_rollout(
        Z,
        surprise_scores=scores,
        regime_labels=regimes,
        calib_episodes=np.arange(12),
        tau_wake=2.0,
        tau_switch=4.0,
        persistence=3,
        surprise_scale="std",
        n_boot=0,
        seed=0,
    )
    assert rep_std.has_flag("HEAVY_TAILED_SURPRISE_BASELINE")
    assert rep_std.rollout["tail_inflation_ratio"] > 2.5
    assert rep_std.rollout["detection_rate"] < 0.2

    rep_mad = audit_rollout(
        Z,
        surprise_scores=scores,
        regime_labels=regimes,
        calib_episodes=np.arange(12),
        tau_wake=2.0,
        tau_switch=4.0,
        persistence=3,
        surprise_scale="mad",
        n_boot=0,
        seed=0,
    )
    assert rep_mad.rollout["surprise_scale_used"] == "mad"
    assert rep_mad.rollout["detection_rate"] >= 0.9
    assert np.isfinite(rep_mad.rollout["mean_detection_delay"])
    assert rep_mad.rollout["nominal_fpr_wake"] < 0.15


def test_kill_5d_zero_inflated_nominal_surprise():
    """65% exact-zero nominal steps + 5% spikes blind std/mad; quantile recovers detection."""
    rng = np.random.default_rng(1054)
    E, T, d = 24, 50, 8
    Z = rng.standard_normal((E, T, d))
    u = rng.random((E, T - 1))
    scores = np.where(u < 0.65, 0.0, np.where(u < 0.95, rng.uniform(0.05, 0.35, (E, T - 1)), 20.0))
    regimes = np.zeros((E, T - 1), dtype=np.int64)
    regimes[12:, -15:] = 1
    scores[12:, -15:] = rng.normal(2.0, 0.2, size=(12, 15))

    rep_std = audit_rollout(
        Z,
        surprise_scores=scores,
        regime_labels=regimes,
        calib_episodes=np.arange(12),
        surprise_scale="std",
        n_boot=0,
        seed=0,
    )
    rep_mad = audit_rollout(
        Z,
        surprise_scores=scores,
        regime_labels=regimes,
        calib_episodes=np.arange(12),
        surprise_scale="mad",
        n_boot=0,
        seed=0,
    )
    assert rep_std.has_flag("ZERO_INFLATED_SURPRISE_BASELINE")
    assert rep_mad.has_flag("ZERO_INFLATED_SURPRISE_BASELINE")
    assert rep_mad.rollout["surprise_scale_used"] == "iqr_fallback"

    rep_q = audit_rollout(
        Z,
        surprise_scores=scores,
        regime_labels=regimes,
        calib_episodes=np.arange(12),
        surprise_scale="quantile",
        quantile_ref=0.90,
        n_boot=0,
        seed=0,
    )
    assert rep_q.rollout["surprise_scale_used"] == "quantile"
    assert rep_q.rollout["detection_rate"] >= 0.90
    assert rep_q.rollout["nominal_fpr_wake"] < 0.15


def test_kill_6_direction_rotated_counterfactual_predictor():
    """Unit-gain (g~1.0) responses rotated ~78 deg (c~0.2) satisfy exact identities & fire flags."""
    rng = np.random.default_rng(106)
    S, K, d = 48, 16, 32
    center_r = rng.standard_normal((S, 1, d))
    center_p = center_r + 0.3 * rng.standard_normal((S, 1, d))
    R = rng.standard_normal((S, K, d))
    R -= R.mean(axis=1, keepdims=True)
    # Orthogonal component U_orth per start with matched Frobenius norm
    U = rng.standard_normal((S, K, d))
    U -= U.mean(axis=1, keepdims=True)
    for s in range(S):
        proj = np.sum(U[s] * R[s]) / (np.sum(R[s] * R[s]) + 1e-12)
        U[s] -= proj * R[s]
        U[s] *= np.linalg.norm(R[s]) / (np.linalg.norm(U[s]) + 1e-12)
    theta = np.arccos(0.2)  # ~78.5 deg
    R_hat = np.cos(theta) * R + np.sin(theta) * U
    Z_real = center_r + R
    Z_pred = center_p + R_hat

    res = branch_decompose(Z_pred, Z_real, n_boot=200, seed=0)
    assert abs(res["mse_total"] - (res["mse_center"] + res["mse_response"])) < 1e-10
    expected_q = res["direction_floor"] + res["amplitude_excess"]
    assert abs(res["response_q"] - expected_q) < 1e-10
    assert abs(res["response_gain"] - 1.0) < 1e-6
    assert abs(res["response_cosine"] - 0.2) < 1e-6
    codes = {f.code for f in res["flags"]}
    assert "RESPONSE_DIRECTION_ROTATION" in codes
    assert "RESPONSE_WORSE_THAN_ZERO" in codes


def test_kill_7_center_vs_response_decision_inversion():
    """Center error >75% MSE orthogonal to goal ranks; S beats C (MSE_DECISION_INVERSION)."""
    rng = np.random.default_rng(107)
    S, K, d = 40, 32, 16
    Z_goal = np.zeros((S, d), dtype=np.float64)
    Z_goal[:, 0] = 3.0  # Goal lies along axis 0
    z_bar = np.zeros((S, 1, d), dtype=np.float64)
    R = rng.standard_normal((S, K, d)) * 0.4
    R -= R.mean(axis=1, keepdims=True)
    Z_real = z_bar + R
    C_real = np.sum((Z_real - Z_goal[:, None, :]) ** 2, axis=-1)

    # Large center bias along orthogonal axis 1 (does not affect ranking of true responses!)
    p_bar = np.zeros((S, 1, d), dtype=np.float64)
    p_bar[:, :, 1] = 5.0
    # Predicted responses are mostly noise (poor direction alignment)
    R_hat = 0.1 * R + 0.4 * rng.standard_normal((S, K, d))
    R_hat -= R_hat.mean(axis=1, keepdims=True)
    Z_pred = p_bar + R_hat

    bd = branch_decompose(Z_pred, Z_real, n_boot=200, seed=0)
    pcse = pcse_oracle_audit(Z_pred, Z_real, Z_goal, C_real, top_k=8, n_boot=200, seed=0)
    assert bd["center_mse_share"] > 0.75
    assert pcse["s_minus_c_spearman"] > 0.2
    assert pcse["ci_95"]["s_minus_c_spearman"][0] > 0.0
    assert pcse["s_minus_c_elite_cost"] < 0.0
    assert any(f.code == "MSE_DECISION_INVERSION" for f in pcse["flags"])


def test_kill_8_contact_sparse_tie_collapse_and_corollary1_bound():
    """90% tied real costs + elite saturation fire flags and satisfy tau_a >= q*(2*p - 1)."""
    rng = np.random.default_rng(108)
    S, N = 32, 40
    # Random stage: strong correlation, 90% tied real costs
    c_real_rand = np.zeros((S, N), dtype=np.float64)
    c_real_rand[:, :4] = rng.uniform(1.0, 5.0, size=(S, 4))  # 90% exact zeros
    c_lat_rand = c_real_rand + 0.15 * rng.standard_normal((S, N))

    # Elite stage: saturated (uncorrelated noise)
    c_real_el = rng.uniform(0.0, 1.0, size=(S, N))
    c_lat_el = rng.standard_normal((S, N))

    res = plan_real_spearman(
        stages={"random": (c_lat_rand, c_real_rand), "elite": (c_lat_el, c_real_el)},
        tie_threshold=0.5,
        n_boot=200,
        seed=0,
    )
    codes = {f.code for f in res["flags"]}
    assert "TIE_DOMINATED_REAL_COSTS" in codes
    assert "ELITE_SATURATION" in codes
    for st in res["stages"].values():
        ps = st["per_start"]
        ok = np.isfinite(ps["soft_margin_rate"])
        lhs = ps["kendall_tau_a"][ok]
        rhs = ps["distinct_pair_frac_q"][ok] * (2.0 * ps["soft_margin_rate"][ok] - 1.0)
        assert np.all(lhs >= rhs - 1e-9)


def test_kill_9_nuisance_dominated_transition_flip():
    """Visual perturbation drift exceeding action spread triggers NUISANCE_DOMINATED_DYNAMICS."""
    rng = np.random.default_rng(109)
    S, R, M, d = 32, 4, 8, 16
    dZ_clean = 0.5 * rng.standard_normal((S, M, d))
    dZ_noisy = dZ_clean[:, None, :, :] + 1.5 * rng.standard_normal((S, R, M, d))

    res = action_nuisance_ratio(dZ_clean, dZ_noisy, n_boot=200, seed=0)
    assert res["q_a_n"] < 1.0
    assert res["c_top1"] < 0.5
    assert res["nuisance_flip_rate"] > 0.5
    assert any(f.code == "NUISANCE_DOMINATED_DYNAMICS" for f in res["flags"])

    # Also verify audit_branches wrapper aggregates cleanly
    rep = audit_branches(dZ_clean=dZ_clean, dZ_noisy=dZ_noisy, n_boot=50, seed=0)
    assert rep.has_flag("NUISANCE_DOMINATED_DYNAMICS")


def test_kill_suite_runtime_under_8s():
    """Guardrail: all kill tests combined (Cases 1..9) execute in < 8s on CPU."""
    t0 = time.perf_counter()
    test_kill_1_bn_projector_shared_mean_collapse()
    test_kill_2_correlated_gaussian_collapse()
    test_kill_3a_manifold_simplex_mode_collapse()
    test_kill_3b_isotropic_cluster_simplex_collapse()
    test_kill_4_inertial_action_blind_predictor()
    test_kill_5_drifting_vs_clean_switch_surprise_stream()
    test_kill_5c_heavy_tailed_nominal_spike_blinding()
    test_kill_5d_zero_inflated_nominal_surprise()
    test_kill_6_direction_rotated_counterfactual_predictor()
    test_kill_7_center_vs_response_decision_inversion()
    test_kill_8_contact_sparse_tie_collapse_and_corollary1_bound()
    test_kill_9_nuisance_dominated_transition_flip()
    assert time.perf_counter() - t0 < 8.0
