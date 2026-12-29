"""5-case synthetic ground-truth pathology kill-test suite (< 5s CPU)."""

from __future__ import annotations

import time

import numpy as np

from zaudit import audit_embeddings, audit_rollout


def _regular_simplex_vertices(d: int) -> np.ndarray:
    """Return (d + 1, d) centered regular simplex vertices with isotropic covariance."""
    # Helmert-style construction: (d+1) orthonormal rows minus mean -> d columns
    eye = np.eye(d + 1, dtype=np.float64)
    centered = eye - eye.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    verts = centered @ vt[:d].T
    # Scale so covariance is I_d
    cov_scale = np.sqrt(np.mean(np.sum(verts**2, axis=1)) / d)
    return verts / cov_scale


def test_kill_1_bn_projector_shared_mean_collapse():
    """H has >99.9% energy in shared offset; BN projector Z looks isotropic."""
    rng = np.random.default_rng(101)
    H = 100.0 + 0.1 * rng.standard_normal((512, 32))
    Z = (H - H.mean(axis=0)) / (H.std(axis=0) + 1e-12)

    report = audit_embeddings(H, Z, seed=0)
    gH = report.geometry["H"]
    gZ = report.geometry["Z"]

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
    rho = 0.95
    cov = np.full((d, d), rho, dtype=np.float64)
    np.fill_diagonal(cov, 1.0)
    L = np.linalg.cholesky(cov)
    H = rng.standard_normal((N, d)) @ L.T

    report = audit_embeddings(H, seed=0)
    gH = report.geometry["H"]

    assert not gH["gaussianity_informational_only"]
    assert gH["kl_diag"] < 0.05
    assert gH["kl_gap"] > 0.5
    assert report.has_flag("CORRELATED_COLLAPSE")


def test_kill_3_nonlinear_simplex_mode_collapse():
    """Points tightly clustered around d+1 simplex vertices fool linear spectrum, not TwoNN."""
    rng = np.random.default_rng(103)
    d = 16
    verts = _regular_simplex_vertices(d)  # (17, 16)
    per_mode = 60
    # 1D local tangent jitter around each vertex so local ID ~ 1 while global Sigma ~ I_d
    tangents = rng.standard_normal((d + 1, d))
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    pts = []
    for k in range(d + 1):
        t = rng.uniform(-1.0, 1.0, size=(per_mode, 1))
        pts.append(verts[k : k + 1] + 0.02 * t * tangents[k : k + 1])
    H = np.vstack(pts)

    report = audit_embeddings(H, seed=0)
    gH = report.geometry["H"]

    assert gH["F_exc"] > 0.85
    assert gH["erank"] > 12.0
    assert gH["two_nn_to_erank"] < 0.25
    assert gH["r1_to_median_dist"] < 0.05
    assert report.has_flag("NONLINEAR_MODE_COLLAPSE")


def test_kill_3b_isotropic_simplex_blobs_caught_by_r1_to_median_dist():
    """Tight isotropic d-D Gaussian blobs around simplex vertices keep TwoNN high,
    but r1_to_median_dist collapses near zero compared to an isotropic Gaussian cloud."""
    rng = np.random.default_rng(1031)
    d = 16
    verts = _regular_simplex_vertices(d)
    blobs = np.vstack(
        [verts[k : k + 1] + 0.02 * rng.standard_normal((60, d)) for k in range(d + 1)]
    )
    iso = rng.standard_normal((blobs.shape[0], d))

    rep_blobs = audit_embeddings(blobs, seed=0)
    rep_iso = audit_embeddings(iso, seed=0)
    gb = rep_blobs.geometry["H"]
    gi = rep_iso.geometry["H"]

    assert gb["F_exc"] > 0.85
    assert gb["two_nn_to_erank"] >= 0.25
    assert not rep_blobs.has_flag("NONLINEAR_MODE_COLLAPSE")
    assert gb["r1_to_median_dist"] < 0.05
    assert gi["r1_to_median_dist"] > 0.25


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

    # Action-blind copy predictor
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

    # (a) Drifting nominal surprise stream
    drift_scores = np.zeros((E, T - 1), dtype=np.float64)
    drift_scores[:10] = rng.normal(1.0, 0.2, size=(10, T - 1))
    drift_scores[10:] = rng.normal(2.2, 0.2, size=(10, T - 1))
    rep_drift = audit_rollout(
        Z, surprise_scores=drift_scores, calib_episodes=np.arange(10), n_boot=0, seed=0
    )
    assert rep_drift.rollout["nominal_fpr_wake"] > 0.15
    assert rep_drift.has_flag("SURPRISE_FPR_DRIFT")

    # (b) Clean nominal -> shifted regime switch stream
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
    assert rep_switch.rollout["detection_rate"] > 0.90


def test_kill_suite_runtime_under_5s():
    """Guardrail: all 5 kill tests combined execute in < 5s on CPU."""
    t0 = time.perf_counter()
    test_kill_1_bn_projector_shared_mean_collapse()
    test_kill_2_correlated_gaussian_collapse()
    test_kill_3_nonlinear_simplex_mode_collapse()
    test_kill_4_inertial_action_blind_predictor()
    test_kill_5_drifting_vs_clean_switch_surprise_stream()
    assert time.perf_counter() - t0 < 5.0
