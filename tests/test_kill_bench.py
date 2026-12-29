"""Synthetic ground-truth pathology kill-test suite (Cases 1, 2, 3a, 3b, 4, 5; < 5s CPU)."""

from __future__ import annotations

import time

import numpy as np

from zaudit import audit_embeddings, audit_rollout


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


def test_kill_suite_runtime_under_5s():
    """Guardrail: all kill tests combined execute in < 5s on CPU."""
    t0 = time.perf_counter()
    test_kill_1_bn_projector_shared_mean_collapse()
    test_kill_2_correlated_gaussian_collapse()
    test_kill_3a_manifold_simplex_mode_collapse()
    test_kill_3b_isotropic_cluster_simplex_collapse()
    test_kill_4_inertial_action_blind_predictor()
    test_kill_5_drifting_vs_clean_switch_surprise_stream()
    test_kill_5c_heavy_tailed_nominal_spike_blinding()
    assert time.perf_counter() - t0 < 5.0
