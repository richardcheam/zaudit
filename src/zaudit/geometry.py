"""Representation geometry diagnostics: SADL, Rényi spectrum, TwoNN, hubness, Gaussian KL."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ._utils import EPS, thin_qr_slice, to_float64
from .audit import AuditReport, Flag

CLUSTER_COLLAPSE_THRESHOLD = 0.05  # Calibrated for 0% FP on isotropic Gaussians (d=8..192, N<=4096)

GEOMETRY_CAVEATS = [
    "Scale-invariant spectral ranks (erank, PR, NESum) are blind to shared-mean or scale "
    "collapse and are gated to NaN when f_U < 1e-6; always read alongside f_U and F_exc.",
    "Cosine TwoNN is locally scale-invariant and can remain high on tight isotropic d-D blobs "
    "around discrete modes; read alongside r1_to_median_dist (CLUSTER_COLLAPSE < 0.05).",
    "Gaussianity KL diagnostics are informational only on unit-norm, non-negative, or sparse "
    "representations.",
]


def profile_geometry(U: Any) -> dict[str, Any]:
    """Auto-profile norm scale, non-negativity, sparsity, and dead features."""
    arr = to_float64(U, "U", ndim=2)
    norms = np.linalg.norm(arr, axis=1)
    norm_mean, norm_std = float(np.mean(norms)), float(np.std(norms))
    norm_cv = float(norm_std / (norm_mean + EPS))
    is_nonnegative = bool(np.min(arr) >= -1e-6)
    is_unit_norm = bool((norm_cv < 1e-3) and (abs(norm_mean - 1.0) < 1e-2))
    is_constant_norm = bool((norm_cv < 1e-2) and (norm_mean > 1e-6))
    dead = (
        float(np.mean(np.max(arr, axis=0) <= 0.0))
        if is_nonnegative
        else float(np.mean(np.max(np.abs(arr), axis=0) <= 1e-6))
    )
    return {
        "n_samples": int(arr.shape[0]),
        "dim": int(arr.shape[1]),
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "norm_cv": norm_cv,
        "zero_norm_fraction": float(np.mean(norms <= EPS)),
        "is_unit_norm": is_unit_norm,
        "is_constant_norm": is_constant_norm,
        "is_nonnegative": is_nonnegative,
        "active_fraction": float(np.mean(np.abs(arr) > 1e-6)),
        "dead_feature_fraction": dead,
    }


def _centered_eigvals(U_c: np.ndarray) -> np.ndarray:
    N, d = U_c.shape
    gram = (U_c.T @ U_c) / N if d <= N else (U_c @ U_c.T) / N
    return np.clip(np.linalg.eigvalsh(gram)[::-1], 0.0, None)


def _rankme(U: np.ndarray) -> float:
    sv = np.linalg.svd(U, compute_uv=False)
    total = float(sv.sum())
    if total <= 0.0:
        return 1.0
    p = sv / total + 1e-7
    return float(np.exp(-np.sum(p * np.log(p))))


def _alpha_req(pos: np.ndarray) -> float:
    k = pos.size
    if k < 2:
        return float("nan")
    idx = np.arange(int(np.floor(0.10 * k)), int(np.ceil(0.90 * k))) if k >= 10 else np.arange(k)
    x = np.log(idx.astype(np.float64) + 1.0)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    return (
        float("nan")
        if denom <= EPS
        else float(-np.dot(xc, np.log(pos[idx]) - np.log(pos[idx]).mean()) / denom)
    )


def _cosine_knn_metrics(
    U: np.ndarray,
    norms: np.ndarray,
    k_nn: int,
    max_knn_samples: int,
    seed: int,
    episode_ids: np.ndarray | None = None,
) -> tuple[float, float, float, np.ndarray]:
    """Chunked exact cosine kNN for TwoNN ID, r1_to_median_dist, and hubness skewness.

    When `episode_ids` is provided with >= 2 distinct episodes, same-episode neighbors are
    excluded so smooth trajectory temporal autocorrelation cannot trigger false cluster collapse.
    """
    nonzero = np.flatnonzero(norms > EPS)
    if nonzero.size < 3:
        return float("nan"), float("nan"), float("nan"), np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    sel = (
        np.sort(rng.choice(nonzero, size=max_knn_samples, replace=False))
        if nonzero.size > max_knn_samples
        else nonzero
    )
    X = U[sel] / norms[sel, None]
    M = X.shape[0]
    ep_sel = episode_ids[sel] if episode_ids is not None else None
    use_cross_ep = ep_sel is not None and np.unique(ep_sel).size >= 2
    max_other = int(M - np.max(np.bincount(ep_sel - ep_sel.min()))) if use_cross_ep else M - 1
    if max_other < 2:
        use_cross_ep = False
        max_other = M - 1

    k_eff = min(max(2, k_nn), max_other)
    r1, r2 = np.empty(M, dtype=np.float64), np.empty(M, dtype=np.float64)
    nk = np.zeros(M, dtype=np.int64)

    for i0 in range(0, M, 512):
        i1 = min(i0 + 512, M)
        dist = np.clip(1.0 - X[i0:i1] @ X.T, 0.0, 2.0)
        if use_cross_ep:
            dist[ep_sel[i0:i1, None] == ep_sel[None, :]] = np.inf
        else:
            rows = np.arange(i1 - i0)
            dist[rows, i0 + rows] = np.inf
        top_idx = np.argpartition(dist, k_eff - 1, axis=1)[:, :k_eff]
        top_d = np.take_along_axis(dist, top_idx, axis=1)
        s_d = np.sort(top_d, axis=1)
        r1[i0:i1], r2[i0:i1] = s_d[:, 0], s_d[:, 1]
        knn_idx = (
            np.take_along_axis(top_idx, np.argsort(top_d, axis=1)[:, :k_nn], axis=1)
            if k_nn < k_eff
            else top_idx
        )
        nk += np.bincount(knn_idx.ravel(), minlength=M)

    n_pairs = M * (M - 1) // 2
    if n_pairs <= 50_000 and not use_cross_ep:
        med_cos = float(np.median(np.clip(1.0 - X @ X.T, 0.0, 2.0)[np.triu_indices(M, k=1)]))
    else:
        p_i = rng.integers(0, M, size=50_000)
        p_j = (p_i + rng.integers(1, M, size=50_000)) % M
        if use_cross_ep:
            keep = ep_sel[p_i] != ep_sel[p_j]
            p_i, p_j = p_i[keep], p_j[keep]
        med_cos = float(np.median(np.clip(1.0 - np.sum(X[p_i] * X[p_j], axis=1), 0.0, 2.0)))
    r1_to_med = float(np.median(r1) / (med_cos + EPS))

    valid = (r1 > EPS) & np.isfinite(r1) & np.isfinite(r2) & (r2 >= r1)
    two_nn = float("nan")
    if int(np.sum(valid)) >= 3:
        mu = np.sort(r2[valid] / r1[valid])
        n_keep = int(np.floor(0.90 * mu.size))
        if n_keep >= 2:
            x = np.log(mu[:n_keep])
            y = -np.log(1.0 - np.arange(1, n_keep + 1, dtype=np.float64) / mu.size)
            denom = float(np.dot(x, x))
            two_nn = float(np.dot(x, y) / denom) if denom > EPS else 0.0

    hub_skew = 0.0 if float(np.std(nk)) <= EPS else float(stats.skew(nk))
    return two_nn, r1_to_med, hub_skew, nk


def _gaussian_kl(U: np.ndarray, prof: dict[str, Any], seed: int) -> dict[str, Any]:
    N, d = U.shape
    sliced = N < 2 * d
    d_p = min(d, max(2, N // 2)) if sliced else d
    U_g = thin_qr_slice(U, d_p, seed=seed) if sliced else U
    mu_g = U_g.mean(axis=0)
    U_gc = U_g - mu_g
    Sig = (U_gc.T @ U_gc) / N
    eig_g = np.clip(np.linalg.eigvalsh(Sig), 0.0, None)
    kl_full = float(
        0.5 * (np.dot(mu_g, mu_g) + np.trace(Sig) - np.sum(np.log(eig_g + 1e-4)) - d_p) / d_p
    )
    diag_g = np.clip(np.diag(Sig), 0.0, None)
    kl_diag = float(0.5 * np.sum(mu_g * mu_g + diag_g - np.log(diag_g + 1e-4) - 1.0) / d_p)
    return {
        "kl_full": kl_full,
        "kl_diag": kl_diag,
        "kl_gap": float(kl_full - kl_diag),
        "sliced": sliced,
        "gaussianity_informational_only": bool(
            prof["is_unit_norm"]
            or prof["is_constant_norm"]
            or prof["is_nonnegative"]
            or prof["active_fraction"] < 0.85
            or sliced
            or N < 5 * d
        ),
    }


def _transmission_f_tr(H_c: np.ndarray, Z_c: np.ndarray, gamma: float, rho: float) -> float:
    N, d_H, d_Z = H_c.shape[0], H_c.shape[1], Z_c.shape[1]
    Sig_H, Sig_Z, Sig_HZ = (H_c.T @ H_c) / N, (Z_c.T @ Z_c) / N, (H_c.T @ Z_c) / N
    tau_H, tau_Z = max(float(np.trace(Sig_H)) / d_H, EPS), max(float(np.trace(Sig_Z)) / d_Z, EPS)
    w_H, V_H = np.linalg.eigh(Sig_H + rho * tau_H * np.eye(d_H))
    w_Z, V_Z = np.linalg.eigh(Sig_Z + rho * tau_Z * np.eye(d_Z))
    inv_H = (V_H * (1.0 / np.sqrt(np.maximum(w_H, EPS)))) @ V_H.T
    inv_Z = (V_Z * (1.0 / np.sqrt(np.maximum(w_Z, EPS)))) @ V_Z.T
    s = np.linalg.svd(inv_H @ Sig_HZ @ inv_Z, compute_uv=False)[: min(d_H, d_Z, N - 1)]
    return float(np.mean(np.log1p(gamma * s * s)) / np.log1p(gamma))


def _audit_single_space(
    U: np.ndarray,
    label: str,
    *,
    gamma: float,
    k_nn: int,
    max_knn_samples: int,
    seed: int,
    episode_ids: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[Flag], dict[str, np.ndarray]]:
    N, d_U = U.shape
    if N < 2:
        raise ValueError(f"{label} must have at least 2 samples, got {N}")
    prof = profile_geometry(U)
    norms = np.linalg.norm(U, axis=1)
    U_c = U - U.mean(axis=0)
    e_U = max(float(np.sum(U * U)) / (N * d_U), EPS)
    f_U = float(np.clip((float(np.sum(U_c * U_c)) / N) / (d_U * e_U), 0.0, 1.0))
    num_floor = bool(f_U < 1e-6)
    eigvals = _centered_eigvals(U_c)
    m_U = min(d_U, N - 1)
    f_exc = float(np.sum(np.log1p(gamma * eigvals / e_U)) / (m_U * np.log1p(gamma * d_U / m_U)))

    rankme = _rankme(U)
    pos = eigvals[eigvals > EPS]
    if num_floor or pos.size == 0:
        erank = pr = nesum = alpha_req = float("nan")
    else:
        q = pos / pos.sum()
        erank = float(np.exp(-np.sum(q * np.log(q))))
        pr, nesum, alpha_req = (
            float(1.0 / np.sum(q * q)),
            float(pos.sum() / pos[0]),
            _alpha_req(pos),
        )

    two_nn, r1_med, hub_skew, nk = _cosine_knn_metrics(
        U, norms, k_nn, max_knn_samples, seed, episode_ids=episode_ids
    )
    two_nn_ratio = (
        float(two_nn / erank)
        if np.isfinite(two_nn) and np.isfinite(erank) and erank > EPS
        else float("nan")
    )
    gauss = _gaussian_kl(U, prof, seed)

    flags: list[Flag] = []
    if f_U < 0.05:
        flags.append(
            Flag("COLLAPSED", "error", f"[{label}] f_U={f_U:.4g} < 0.05 (collapsed variance).")
        )
    elif f_U < 0.50:
        flags.append(Flag("DEGRADED", "warning", f"[{label}] f_U={f_U:.4g} in [0.05, 0.50)."))
    if np.isfinite(two_nn_ratio) and two_nn_ratio < 0.25 and erank >= 4.0:
        is_healthy_low_dof = (
            f_U > 0.80
            and prof["dead_feature_fraction"] == 0.0
            and np.isfinite(r1_med)
            and r1_med >= 0.04
        ) or (np.isfinite(r1_med) and r1_med >= 0.10)
        sev = "info" if is_healthy_low_dof else "error"
        note = " (low-DoF continuous manifold expected)" if sev == "info" else ""
        flags.append(
            Flag(
                "NONLINEAR_MODE_COLLAPSE",
                sev,
                f"[{label}] two_nn_to_erank={two_nn_ratio:.3f} < 0.25{note}.",
            )
        )
    if (
        np.isfinite(r1_med)
        and np.isfinite(erank)
        and r1_med < CLUSTER_COLLAPSE_THRESHOLD
        and erank >= 4.0
    ):
        c_sev = "error" if r1_med < 0.02 else "warning"
        flags.append(
            Flag(
                "CLUSTER_COLLAPSE",
                c_sev,
                f"[{label}] r1_to_median_dist={r1_med:.4f} < {CLUSTER_COLLAPSE_THRESHOLD}.",
            )
        )
    if np.isfinite(hub_skew) and hub_skew > 2.0:
        flags.append(
            Flag("HIGH_HUBNESS", "warning", f"[{label}] hubness_skew={hub_skew:.2f} > 2.0.")
        )
    if not gauss["gaussianity_informational_only"] and gauss["kl_gap"] > 0.5:
        flags.append(
            Flag("CORRELATED_COLLAPSE", "error", f"[{label}] kl_gap={gauss['kl_gap']:.3f} > 0.5.")
        )

    metrics = {
        "e_U": e_U,
        "f_U": f_U,
        "F_exc": f_exc,
        "numerical_floor": num_floor,
        "erank": erank,
        "rankme": rankme,
        "pr": pr,
        "nesum": nesum,
        "alpha_req": alpha_req,
        "two_nn_id": two_nn,
        "two_nn_to_erank": two_nn_ratio,
        "r1_to_median_dist": r1_med,
        "hubness_skew": hub_skew,
        **gauss,
    }
    curves = {
        f"eigvals_{label}": eigvals,
        "norms": norms[: min(norms.size, max_knn_samples)],
        "hubness_counts": nk,
    }
    return prof, metrics, flags, curves


def audit_embeddings(
    H: Any,
    Z: Any | None = None,
    *,
    gamma: float = 1.0,
    rho: float = 1e-3,
    k_nn: int = 10,
    max_knn_samples: int = 4096,
    n_boot: int = 0,
    seed: int = 0,
) -> AuditReport:
    """Audit static representation geometry on H [N, d_H] and optional projector Z [N, d_Z]."""
    _ = n_boot
    H_arr = to_float64(H, "H", ndim=2)
    prof_H, geom_H, flags_H, curves_H = _audit_single_space(
        H_arr, "H", gamma=gamma, k_nn=k_nn, max_knn_samples=max_knn_samples, seed=seed
    )
    report = AuditReport(
        profile={"H": prof_H},
        geometry={"H": geom_H},
        flags=list(flags_H),
        caveats=list(GEOMETRY_CAVEATS),
        curves=dict(curves_H),
    )
    if Z is not None:
        Z_arr = to_float64(Z, "Z", ndim=2)
        if Z_arr.shape[0] != H_arr.shape[0]:
            raise ValueError(f"H and Z sample counts differ: {H_arr.shape[0]} vs {Z_arr.shape[0]}")
        prof_Z, geom_Z, flags_Z, curves_Z = _audit_single_space(
            Z_arr, "Z", gamma=gamma, k_nn=k_nn, max_knn_samples=max_knn_samples, seed=seed
        )
        report.profile["Z"], report.geometry["Z"] = prof_Z, geom_Z
        report.geometry["F_tr"] = _transmission_f_tr(
            H_arr - H_arr.mean(axis=0), Z_arr - Z_arr.mean(axis=0), gamma=gamma, rho=rho
        )
        report.flags.extend(flags_Z)
        report.curves.update(
            {
                "eigvals_Z": curves_Z["eigvals_Z"],
                "norms": curves_Z["norms"],
                "hubness_counts": curves_Z["hubness_counts"],
            }
        )
    return report
