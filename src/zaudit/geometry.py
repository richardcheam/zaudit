"""Representation geometry diagnostics: SADL, Rényi spectrum, TwoNN, hubness, Gaussian KL."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ._utils import EPS, thin_qr_slice, to_float64
from .audit import AuditReport, Flag

GEOMETRY_CAVEATS = [
    "Scale-invariant spectral ranks (erank, PR, NESum) are blind to shared-mean or scale "
    "collapse and are gated to NaN when f_U < 1e-6; always read alongside f_U and F_exc.",
    "Cosine TwoNN is locally scale-invariant and can remain high on tight isotropic d-D blobs "
    "around discrete modes; read alongside r1_to_median_dist (informational in v0.1.0).",
    "Gaussianity KL diagnostics are informational only on unit-norm, non-negative, or sparse "
    "representations.",
]


def profile_geometry(U: Any) -> dict[str, Any]:
    """Auto-profile norm scale, non-negativity, sparsity, and dead features."""
    arr = to_float64(U, "U", ndim=2)
    norms = np.linalg.norm(arr, axis=1)
    norm_mean = float(np.mean(norms))
    norm_std = float(np.std(norms))
    norm_cv = float(norm_std / (norm_mean + EPS))
    zero_norm_fraction = float(np.mean(norms <= EPS))
    is_unit_norm = bool((norm_cv < 1e-3) and (abs(norm_mean - 1.0) < 1e-2))
    is_nonnegative = bool(np.min(arr) >= -1e-6)
    active_fraction = float(np.mean(np.abs(arr) > 1e-6))
    if is_nonnegative:
        dead_feature_fraction = float(np.mean(np.max(arr, axis=0) <= 0.0))
    else:
        dead_feature_fraction = float(np.mean(np.max(np.abs(arr), axis=0) <= 1e-6))
    return {
        "n_samples": int(arr.shape[0]),
        "dim": int(arr.shape[1]),
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "norm_cv": norm_cv,
        "zero_norm_fraction": zero_norm_fraction,
        "is_unit_norm": is_unit_norm,
        "is_nonnegative": is_nonnegative,
        "active_fraction": active_fraction,
        "dead_feature_fraction": dead_feature_fraction,
    }


def _centered_eigvals(U_c: np.ndarray) -> np.ndarray:
    """Descending non-negative eigenvalues of (U_c.T @ U_c) / N via smaller Gram."""
    N, d = U_c.shape
    if d <= N:
        gram = (U_c.T @ U_c) / N
    else:
        gram = (U_c @ U_c.T) / N
    eigvals = np.linalg.eigvalsh(gram)[::-1]
    return np.clip(eigvals, 0.0, None)


def _rankme(U: np.ndarray) -> float:
    sv = np.linalg.svd(U, compute_uv=False)
    total = float(sv.sum())
    if total <= 0.0:
        return 1.0
    p = sv / total + 1e-7
    return float(np.exp(-np.sum(p * np.log(p))))


def _alpha_req(pos_eigvals: np.ndarray) -> float:
    k = pos_eigvals.size
    if k < 2:
        return float("nan")
    if k >= 10:
        lo = int(np.floor(0.10 * k))
        hi = int(np.ceil(0.90 * k))
        idx = np.arange(lo, hi)
    else:
        idx = np.arange(k)
    x = np.log(idx.astype(np.float64) + 1.0)
    y = np.log(pos_eigvals[idx])
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom <= EPS:
        return float("nan")
    return float(-np.dot(xc, y - y.mean()) / denom)


def _cosine_twonn_and_hubness(
    U: np.ndarray,
    norms: np.ndarray,
    k_nn: int,
    max_knn_samples: int,
    seed: int,
) -> tuple[float, float, float, np.ndarray]:
    """Chunked exact cosine kNN for TwoNN ID, r1/median distance ratio, and hubness skew."""
    nonzero = np.flatnonzero(norms > EPS)
    if nonzero.size < 3:
        return float("nan"), float("nan"), float("nan"), np.zeros(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    if nonzero.size > max_knn_samples:
        sel = np.sort(rng.choice(nonzero, size=max_knn_samples, replace=False))
    else:
        sel = nonzero

    X = U[sel] / norms[sel, None]
    M = X.shape[0]
    k_eff = min(max(2, k_nn), M - 1)
    r1 = np.empty(M, dtype=np.float64)
    r2 = np.empty(M, dtype=np.float64)
    nk = np.zeros(M, dtype=np.int64)

    chunk = 512
    for i0 in range(0, M, chunk):
        i1 = min(i0 + chunk, M)
        dist = np.clip(1.0 - X[i0:i1] @ X.T, 0.0, 2.0)
        rows = np.arange(i1 - i0)
        dist[rows, i0 + rows] = np.inf
        top_idx = np.argpartition(dist, k_eff - 1, axis=1)[:, :k_eff]
        top_d = np.take_along_axis(dist, top_idx, axis=1)
        top_d.sort(axis=1)
        r1[i0:i1] = top_d[:, 0]
        r2[i0:i1] = top_d[:, 1]
        if k_nn < k_eff:
            order = np.argsort(np.take_along_axis(dist, top_idx, axis=1), axis=1)[:, :k_nn]
            knn_idx = np.take_along_axis(top_idx, order, axis=1)
        else:
            knn_idx = top_idx
        nk += np.bincount(knn_idx.ravel(), minlength=M)

    if M <= 512:
        full_d = np.clip(1.0 - X @ X.T, 0.0, 2.0)
        med_pair = float(np.median(full_d[np.triu_indices(M, k=1)]))
    else:
        n_pairs = 65536
        p_i = rng.integers(0, M, size=n_pairs)
        p_j = (p_i + rng.integers(1, M, size=n_pairs)) % M
        pair_d = np.clip(1.0 - np.sum(X[p_i] * X[p_j], axis=1), 0.0, 2.0)
        med_pair = float(np.median(pair_d))
    r1_to_median_dist = float(np.median(r1) / (med_pair + EPS))

    valid = (r1 > EPS) & np.isfinite(r1) & np.isfinite(r2) & (r2 >= r1)
    two_nn_id = float("nan")
    if int(np.sum(valid)) >= 3:
        mu = np.sort(r2[valid] / r1[valid])
        n_total = mu.size
        n_keep = int(np.floor(0.90 * n_total))
        if n_keep >= 2:
            f_emp = np.arange(1, n_keep + 1, dtype=np.float64) / n_total
            x = np.log(mu[:n_keep])
            y = -np.log(1.0 - f_emp)
            denom = float(np.dot(x, x))
            if denom > EPS:
                two_nn_id = float(np.dot(x, y) / denom)
            else:
                two_nn_id = 0.0

    hubness_skew = 0.0 if float(np.std(nk)) <= EPS else float(stats.skew(nk))
    return two_nn_id, r1_to_median_dist, hubness_skew, nk


def _gaussian_kl(U: np.ndarray, profile: dict[str, Any], seed: int) -> dict[str, Any]:
    N, d = U.shape
    if N < 2 * d:
        d_prime = min(d, max(2, N // 2))
        U_g = thin_qr_slice(U, d_prime, seed=seed)
        sliced = True
    else:
        U_g = U
        d_prime = d
        sliced = False

    eps_kl = 1e-4
    mu_g = U_g.mean(axis=0)
    U_gc = U_g - mu_g
    Sigma_g = (U_gc.T @ U_gc) / N
    eig_g = np.clip(np.linalg.eigvalsh(Sigma_g), 0.0, None)
    logdet_g = float(np.sum(np.log(eig_g + eps_kl)))
    kl_full = float(0.5 * (np.dot(mu_g, mu_g) + np.trace(Sigma_g) - logdet_g - d_prime) / d_prime)
    diag_g = np.clip(np.diag(Sigma_g), 0.0, None)
    kl_diag = float(0.5 * np.sum(mu_g * mu_g + diag_g - np.log(diag_g + eps_kl) - 1.0) / d_prime)
    kl_gap = float(kl_full - kl_diag)
    info_only = bool(
        profile["is_unit_norm"] or profile["is_nonnegative"] or profile["active_fraction"] < 0.85
    )
    return {
        "kl_full": kl_full,
        "kl_diag": kl_diag,
        "kl_gap": kl_gap,
        "sliced": sliced,
        "gaussianity_informational_only": info_only,
    }


def _transmission_f_tr(H_c: np.ndarray, Z_c: np.ndarray, gamma: float, rho: float) -> float:
    N, d_H = H_c.shape
    d_Z = Z_c.shape[1]
    Sigma_H = (H_c.T @ H_c) / N
    Sigma_Z = (Z_c.T @ Z_c) / N
    Sigma_HZ = (H_c.T @ Z_c) / N
    tau_H = max(float(np.trace(Sigma_H)) / d_H, EPS)
    tau_Z = max(float(np.trace(Sigma_Z)) / d_Z, EPS)
    A_H = Sigma_H + rho * tau_H * np.eye(d_H, dtype=np.float64)
    A_Z = Sigma_Z + rho * tau_Z * np.eye(d_Z, dtype=np.float64)
    w_H, V_H = np.linalg.eigh(A_H)
    w_Z, V_Z = np.linalg.eigh(A_Z)
    inv_H = (V_H * (1.0 / np.sqrt(np.maximum(w_H, EPS)))) @ V_H.T
    inv_Z = (V_Z * (1.0 / np.sqrt(np.maximum(w_Z, EPS)))) @ V_Z.T
    K = inv_H @ Sigma_HZ @ inv_Z
    s = np.linalg.svd(K, compute_uv=False)
    m = min(d_H, d_Z, N - 1)
    s_m = s[:m]
    return float(np.mean(np.log1p(gamma * s_m * s_m)) / np.log1p(gamma))


def _audit_single_space(
    U: np.ndarray,
    label: str,
    *,
    gamma: float,
    k_nn: int,
    max_knn_samples: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[Flag], dict[str, np.ndarray]]:
    N, d_U = U.shape
    if N < 2:
        raise ValueError(f"{label} must have at least 2 samples, got {N}")

    prof = profile_geometry(U)
    norms = np.linalg.norm(U, axis=1)
    mu_U = U.mean(axis=0)
    U_c = U - mu_U
    e_U = max(float(np.sum(U * U)) / (N * d_U), EPS)
    tr_sigma = float(np.sum(U_c * U_c)) / N
    f_U = float(np.clip(tr_sigma / (d_U * e_U), 0.0, 1.0))
    numerical_floor = bool(f_U < 1e-6)

    eigvals = _centered_eigvals(U_c)
    m_U = min(d_U, N - 1)
    f_exc = float(np.sum(np.log1p(gamma * eigvals / e_U)) / (m_U * np.log1p(gamma * d_U / m_U)))

    rankme = _rankme(U)
    pos = eigvals[eigvals > EPS]
    if numerical_floor or pos.size == 0:
        erank = float("nan")
        pr = float("nan")
        nesum = float("nan")
        alpha_req = float("nan")
    else:
        q = pos / pos.sum()
        erank = float(np.exp(-np.sum(q * np.log(q))))
        pr = float(1.0 / np.sum(q * q))
        nesum = float(pos.sum() / pos[0])
        alpha_req = _alpha_req(pos)

    two_nn_id, r1_to_median_dist, hubness_skew, nk_counts = _cosine_twonn_and_hubness(
        U, norms, k_nn=k_nn, max_knn_samples=max_knn_samples, seed=seed
    )
    two_nn_to_erank = (
        float(two_nn_id / erank)
        if np.isfinite(two_nn_id) and np.isfinite(erank) and erank > EPS
        else float("nan")
    )

    gauss = _gaussian_kl(U, prof, seed=seed)

    flags: list[Flag] = []
    if f_U < 0.05:
        flags.append(
            Flag("COLLAPSED", "error", f"[{label}] f_U={f_U:.4g} < 0.05 (collapsed variance).")
        )
    elif f_U < 0.50:
        flags.append(
            Flag("DEGRADED", "warning", f"[{label}] f_U={f_U:.4g} in [0.05, 0.50) (degraded).")
        )
    if np.isfinite(two_nn_to_erank) and two_nn_to_erank < 0.25 and erank >= 4.0:
        flags.append(
            Flag(
                "NONLINEAR_MODE_COLLAPSE",
                "error",
                f"[{label}] two_nn_to_erank={two_nn_to_erank:.3f} < 0.25 with erank={erank:.2f}.",
            )
        )
    if np.isfinite(hubness_skew) and hubness_skew > 2.0:
        flags.append(
            Flag(
                "HIGH_HUBNESS",
                "warning",
                f"[{label}] cosine kNN hubness_skew={hubness_skew:.2f} > 2.0.",
            )
        )
    if not gauss["gaussianity_informational_only"] and gauss["kl_gap"] > 0.5:
        flags.append(
            Flag(
                "CORRELATED_COLLAPSE",
                "error",
                f"[{label}] kl_gap={gauss['kl_gap']:.3f} > 0.5 (strong off-diagonal correlation).",
            )
        )

    metrics = {
        "e_U": e_U,
        "f_U": f_U,
        "F_exc": f_exc,
        "numerical_floor": numerical_floor,
        "erank": erank,
        "rankme": rankme,
        "pr": pr,
        "nesum": nesum,
        "alpha_req": alpha_req,
        "two_nn_id": two_nn_id,
        "two_nn_to_erank": two_nn_to_erank,
        "r1_to_median_dist": r1_to_median_dist,
        "hubness_skew": hubness_skew,
        **gauss,
    }
    curves = {
        f"eigvals_{label}": eigvals,
        "norms": norms[: min(norms.size, max_knn_samples)],
        "hubness_counts": nk_counts,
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
    _ = n_boot  # Reserved for API symmetry with audit_rollout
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
            raise ValueError(
                f"H and Z sample counts differ: {H_arr.shape[0]} vs {Z_arr.shape[0]}"
            )
        prof_Z, geom_Z, flags_Z, curves_Z = _audit_single_space(
            Z_arr, "Z", gamma=gamma, k_nn=k_nn, max_knn_samples=max_knn_samples, seed=seed
        )
        H_c = H_arr - H_arr.mean(axis=0)
        Z_c = Z_arr - Z_arr.mean(axis=0)
        report.profile["Z"] = prof_Z
        report.geometry["Z"] = geom_Z
        report.geometry["F_tr"] = _transmission_f_tr(H_c, Z_c, gamma=gamma, rho=rho)
        report.flags.extend(flags_Z)
        report.curves["eigvals_Z"] = curves_Z["eigvals_Z"]
        report.curves["norms"] = curves_Z["norms"]
        report.curves["hubness_counts"] = curves_Z["hubness_counts"]

    return report
