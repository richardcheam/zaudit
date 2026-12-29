"""Latent rollout diagnostics: drift(h), Ridge IDM probes, surprise ratios, switch calibration."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy import stats

from ._utils import EPS, episode_percentile_bootstrap, to_float64
from .audit import AuditReport, Flag
from .geometry import GEOMETRY_CAVEATS, _audit_single_space, _transmission_f_tr

RIDGE_ALPHAS = (1e-3, 1e-1, 1e1, 1e3, 1e5, 1e6)


def _fit_ridge_gcv(
    X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray
) -> tuple[float, float]:
    """Standardize on train split, select Ridge alpha via SVD GCV, evaluate (r2, mse) on val."""
    x_mu, y_mu = X_tr.mean(axis=0), Y_tr.mean(axis=0)
    x_sd = np.where(X_tr.std(axis=0) > EPS, X_tr.std(axis=0), 1.0)
    y_sd = np.where(Y_tr.std(axis=0) > EPS, Y_tr.std(axis=0), 1.0)
    Xs_tr, Ys_tr = (X_tr - x_mu) / x_sd, (Y_tr - y_mu) / y_sd
    Xs_va, Ys_va = (X_va - x_mu) / x_sd, (Y_va - y_mu) / y_sd

    U, s, Vt = np.linalg.svd(Xs_tr, full_matrices=False)
    n, s2, UtY = float(Xs_tr.shape[0]), s * s, U.T @ Ys_tr
    orth_rss = max(float(np.sum(Ys_tr * Ys_tr)) - float(np.sum(UtY * UtY)), 0.0)
    best_alpha, best_gcv = RIDGE_ALPHAS[0], float("inf")
    for alpha in RIDGE_ALPHAS:
        shrink = s2 / (s2 + alpha)
        rss = orth_rss + float(np.sum(((1.0 - shrink)[:, None] * UtY) ** 2))
        gcv = rss / (max(n - float(np.sum(shrink)), 1e-6) ** 2)
        if gcv < best_gcv:
            best_gcv, best_alpha = gcv, alpha

    err = Ys_va - Xs_va @ (Vt.T @ ((s / (s2 + best_alpha))[:, None] * UtY))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((Ys_va - Ys_va.mean(axis=0)) ** 2))
    return float(1.0 - ss_res / (ss_tot + EPS)), float(np.mean(err * err))


def _switch_calibration(
    scores: np.ndarray,
    regime_labels: Any | None,
    calib_episodes: Any | None,
    tau_wake: float,
    tau_switch: float,
    persistence: int,
    surprise_scale: Literal["std", "mad"] = "std",
) -> tuple[dict[str, Any], list[Flag], list[str], dict[str, np.ndarray]]:
    """Standardize surprise on calibration nominal steps and score switch detection.

    `mean_detection_delay` is 0-indexed elapsed steps from each `0 -> 1` transition onset
    until `persistence` consecutive steps satisfy `s_t >= tau_switch` (min = `persistence - 1`).
    """
    if surprise_scale not in ("std", "mad"):
        raise ValueError(f"surprise_scale must be 'std' or 'mad', got {surprise_scale!r}")

    E, T_s = scores.shape
    if regime_labels is not None:
        reg_arr = to_float64(regime_labels, "regime_labels", ndim=2)
        if reg_arr.shape != scores.shape:
            raise ValueError(f"regime_labels shape {reg_arr.shape} != scores shape {scores.shape}")
        regimes = np.rint(reg_arr).astype(np.int64)
    else:
        regimes = np.zeros((E, T_s), dtype=np.int64)

    cal = np.zeros(E, dtype=bool)
    if calib_episodes is not None:
        cal[np.asarray(calib_episodes, dtype=np.int64)] = True
    else:
        cal[: max(1, E // 2)] = True
    ev = ~cal if np.any(~cal) else cal

    cal_nom = scores[cal][regimes[cal] == 0]
    if cal_nom.size == 0:
        cal_nom = scores[cal].ravel()
    mu_nom, sigma_nom = float(np.mean(cal_nom)), float(np.std(cal_nom))
    median_nom = float(np.median(cal_nom))
    mad_sigma = float(1.4826022185 * np.median(np.abs(cal_nom - median_nom)))
    tail_ratio = float(sigma_nom / (mad_sigma + EPS)) if mad_sigma > EPS else float("nan")

    caveats: list[str] = []
    if surprise_scale == "std":
        center, scale, scale_used = mu_nom, sigma_nom, "std"
    elif mad_sigma > EPS:
        center, scale, scale_used = median_nom, mad_sigma, "mad"
    else:
        p25, p75 = np.percentile(cal_nom, [25.0, 75.0])
        iqr_sigma = float((p75 - p25) / 1.3489795)
        if iqr_sigma > EPS:
            center, scale, scale_used = median_nom, iqr_sigma, "iqr_fallback"
            caveats.append(
                "Zero MAD on calibration nominal surprise; fell back to IQR scaling (iqr_fallback)."
            )
        else:
            center, scale, scale_used = mu_nom, sigma_nom, "std_fallback"
            caveats.append(
                "Zero MAD and IQR on calibration nominal surprise; fell back to std scaling "
                "(std_fallback)."
            )

    s_eval, r_eval = (scores[ev] - center) / (scale + EPS), regimes[ev]
    nom_vals, shift_vals = s_eval[r_eval == 0], s_eval[r_eval != 0]
    fpr = float(np.mean(nom_vals >= tau_wake)) if nom_vals.size > 0 else float("nan")

    flags: list[Flag] = []
    if np.isfinite(fpr) and fpr > 0.15:
        flags.append(
            Flag(
                "SURPRISE_FPR_DRIFT",
                "warning",
                f"nominal_fpr_wake={fpr:.3f} > 0.15 at tau_wake={tau_wake}.",
            )
        )
    if surprise_scale == "std" and mad_sigma > EPS and (sigma_nom / mad_sigma) > 2.5:
        flags.append(
            Flag(
                "HEAVY_TAILED_SURPRISE_BASELINE",
                "warning",
                f"sigma_nom/mad_sigma={sigma_nom / mad_sigma:.2f} > 2.5; "
                "consider surprise_scale='mad'.",
            )
        )

    out: dict[str, Any] = {
        "mu_nom": mu_nom,
        "sigma_nom": sigma_nom,
        "median_nom": median_nom,
        "mad_sigma": mad_sigma,
        "tail_inflation_ratio": tail_ratio,
        "surprise_scale_requested": surprise_scale,
        "surprise_scale_used": scale_used,
        "surprise_center": center,
        "surprise_scale_value": scale,
        "nominal_fpr_wake": fpr,
        "tau_wake": float(tau_wake),
        "tau_switch": float(tau_switch),
        "persistence": int(persistence),
    }

    if nom_vals.size > 0 and shift_vals.size > 0:
        flat_s, flat_r = s_eval.ravel(), r_eval.ravel()
        pos = flat_r != 0
        n_pos, n_neg = int(np.sum(pos)), int(flat_r.size - int(np.sum(pos)))
        u_stat = float(np.sum(stats.rankdata(flat_s)[pos]) - n_pos * (n_pos + 1) / 2.0)
        out["switch_auroc"] = float(u_stat / (n_pos * n_neg))

        delays: list[int] = []
        n_onsets, n_ret, n_rec, p_len = 0, 0, 0, max(1, int(persistence))
        for ep_s, ep_r in zip(s_eval, r_eval, strict=True):
            # Shift onsets: t=0 if already shifted, or any transition into a new non-zero regime
            onsets: list[int] = []
            if ep_r[0] != 0:
                onsets.append(0)
            onsets.extend((np.flatnonzero((ep_r[1:] != 0) & (ep_r[1:] != ep_r[:-1])) + 1).tolist())
            for t0 in onsets:
                n_onsets += 1
                for t in range(int(t0), T_s - p_len + 1):
                    if np.all(ep_s[t : t + p_len] >= tau_switch):
                        delays.append(int(t + p_len - 1 - t0))
                        break
            # Return-to-nominal transitions (k != 0 -> 0)
            for t0 in (np.flatnonzero((ep_r[1:] == 0) & (ep_r[:-1] != 0)) + 1).tolist():
                n_ret += 1
                end = min(T_s, int(t0) + p_len)
                if np.any(ep_s[int(t0) : end] < tau_wake):
                    n_rec += 1
        out["n_regime_transitions"] = n_onsets
        out["detection_rate"] = float(len(delays) / n_onsets) if n_onsets > 0 else float("nan")
        out["mean_detection_delay"] = float(np.mean(delays)) if delays else float("nan")
        if n_ret > 0:
            out["n_return_to_nominal"] = n_ret
            out["recovery_rate"] = float(n_rec / n_ret)

    sw_eps = np.flatnonzero(np.any(r_eval != 0, axis=1))
    ex_idx = int(sw_eps[0]) if sw_eps.size > 0 else 0
    curves = {
        "surprise_nominal": nom_vals[: min(nom_vals.size, 2048)],
        "surprise_shifted": shift_vals[: min(shift_vals.size, 2048)],
        "s_t_example": s_eval[ex_idx],
    }
    return out, flags, caveats, curves


def audit_rollout(
    Z: Any,
    Z_pred: Any | None = None,
    *,
    H: Any | None = None,
    A: Any | None = None,
    Z_pred_1step: Any | None = None,
    Z_pred_action_swap: Any | None = None,
    surprise_scores: Any | None = None,
    regime_labels: Any | None = None,
    calib_episodes: Any | None = None,
    tau_wake: float = 2.0,
    tau_switch: float = 4.0,
    persistence: int = 3,
    surprise_scale: Literal["std", "mad"] = "std",
    n_boot: int = 1000,
    seed: int = 0,
) -> AuditReport:
    """Audit latent world-model trajectories, rollouts, action sensitivity, and surprise.

    `mean_detection_delay` is 0-indexed from each `0 -> 1` regime onset until `persistence`
    consecutive steps satisfy `s_t >= tau_switch` (minimum delay = `persistence - 1`).
    """
    if surprise_scale not in ("std", "mad"):
        raise ValueError(f"surprise_scale must be 'std' or 'mad', got {surprise_scale!r}")
    Z_arr = to_float64(Z, "Z", ndim=3)
    E, T, d_Z = Z_arr.shape
    if T < 2:
        raise ValueError(f"Z must have T >= 2 timesteps, got shape {Z_arr.shape}")

    Z_flat = Z_arr.reshape(E * T, d_Z)
    ep_ids = np.repeat(np.arange(E, dtype=np.int64), T)
    prof_Z, geom_Z, flags, curves_Z = _audit_single_space(
        Z_flat, "Z", gamma=1.0, k_nn=10, max_knn_samples=4096, seed=seed, episode_ids=ep_ids
    )
    report = AuditReport(
        profile={"Z": prof_Z},
        geometry={"Z": geom_Z},
        flags=list(flags),
        caveats=list(GEOMETRY_CAVEATS),
        curves=dict(curves_Z),
    )

    if H is not None:
        H_arr = to_float64(H, "H", ndim=3)
        if H_arr.shape[:2] != (E, T):
            raise ValueError(f"H shape {H_arr.shape[:2]} must match Z shape {(E, T)}")
        H_flat = H_arr.reshape(E * T, H_arr.shape[2])
        prof_H, geom_H, flags_H, curves_H = _audit_single_space(
            H_flat, "H", gamma=1.0, k_nn=10, max_knn_samples=4096, seed=seed, episode_ids=ep_ids
        )
        report.profile["H"], report.geometry["H"] = prof_H, geom_H
        report.geometry["F_tr"] = _transmission_f_tr(
            H_flat - H_flat.mean(axis=0), Z_flat - Z_flat.mean(axis=0), gamma=1.0, rho=1e-3
        )
        report.flags.extend(flags_H)
        report.curves["eigvals_H"] = curves_H["eigvals_H"]

    Z_pred_arr: np.ndarray | None = None
    if Z_pred is not None:
        Z_pred_arr = to_float64(Z_pred, "Z_pred", ndim=3)
        if Z_pred_arr.shape[0] != E or Z_pred_arr.shape[2] != d_Z or Z_pred_arr.shape[1] > T - 1:
            raise ValueError(f"Z_pred shape {Z_pred_arr.shape} incompatible with Z {Z_arr.shape}")
        H_len = Z_pred_arr.shape[1]
        num_ep = np.linalg.norm(Z_pred_arr - Z_arr[:, 1 : 1 + H_len, :], axis=-1)
        den_ep = np.linalg.norm(Z_arr[:, 0:1, :] - Z_arr[:, 1 : 1 + H_len, :], axis=-1)
        drift_by_h = num_ep.mean(axis=0) / (den_ep.mean(axis=0) + EPS)
        report.rollout.update(
            {"drift_by_h": drift_by_h.tolist(), "drift_mean": float(np.mean(drift_by_h))}
        )
        report.curves["drift_by_h"] = drift_by_h
        if n_boot > 0 and E >= 2:
            lo, hi, m_ci = episode_percentile_bootstrap(num_ep, den_ep, n_boot=n_boot, seed=seed)
            report.ci_95["drift_mean"] = [m_ci[0], m_ci[1]]
            report.curves.update({"drift_ci_lo": lo, "drift_ci_hi": hi})
        if np.any(drift_by_h >= 1.0):
            report.flags.append(
                Flag(
                    "WORSE_THAN_COPY",
                    "error",
                    f"max drift(h)={float(np.max(drift_by_h)):.3f} >= 1.0.",
                )
            )

    zp1: np.ndarray | None = None
    if Z_pred_1step is not None:
        zp1 = to_float64(Z_pred_1step, "Z_pred_1step", ndim=3)
        if zp1.shape[0] != E or zp1.shape[2] != d_Z or zp1.shape[1] > T - 1:
            raise ValueError(f"Z_pred_1step shape {zp1.shape} incompatible with Z {Z_arr.shape}")
    elif Z_pred_arr is not None:
        zp1 = Z_pred_arr if Z_pred_arr.shape[1] == T - 1 else Z_pred_arr[:, 0:1, :]

    if A is not None and E >= 6:
        A_arr = to_float64(A, "A")
        if A_arr.ndim == 2:
            A_arr = A_arr[:, :, None]
        if A_arr.ndim != 3 or A_arr.shape[:2] != (E, T - 1):
            raise ValueError(f"A must have shape {(E, T - 1, 'd_a')}, got {A_arr.shape}")
        perm = np.random.default_rng(seed).permutation(E)
        n_tr = max(1, min(E - 1, int(np.floor(0.7 * E))))
        tr, va = perm[:n_tr], perm[n_tr:]

        dZ = Z_arr[:, 1:, :] - Z_arr[:, :-1, :]
        X_idm = np.concatenate([Z_arr[:, :-1, :], dZ], axis=-1)
        r2_real, _ = _fit_ridge_gcv(
            X_idm[tr].reshape(-1, 2 * d_Z),
            A_arr[tr].reshape(-1, A_arr.shape[2]),
            X_idm[va].reshape(-1, 2 * d_Z),
            A_arr[va].reshape(-1, A_arr.shape[2]),
        )
        report.rollout["r2_idm_real"] = r2_real
        if zp1 is not None:
            T1 = zp1.shape[1]
            X_p = np.concatenate([Z_arr[:, :T1, :], zp1 - Z_arr[:, :T1, :]], axis=-1)
            r2_pred, _ = _fit_ridge_gcv(
                X_p[tr].reshape(-1, 2 * d_Z),
                A_arr[tr, :T1, :].reshape(-1, A_arr.shape[2]),
                X_p[va].reshape(-1, 2 * d_Z),
                A_arr[va, :T1, :].reshape(-1, A_arr.shape[2]),
            )
            gap = float(r2_real - r2_pred)
            report.rollout.update({"r2_idm_pred": r2_pred, "idm_r2_gap": gap})
            if r2_real >= 0.3 and gap >= 0.25:
                report.flags.append(
                    Flag(
                        "ACTION_BLIND_PREDICTOR",
                        "error",
                        f"r2_idm_real={r2_real:.3f}, r2_idm_pred={r2_pred:.3f}.",
                    )
                )
        _, mse_z = _fit_ridge_gcv(
            Z_arr[tr, :-1, :].reshape(-1, d_Z),
            dZ[tr].reshape(-1, d_Z),
            Z_arr[va, :-1, :].reshape(-1, d_Z),
            dZ[va].reshape(-1, d_Z),
        )
        ZA = np.concatenate([Z_arr[:, :-1, :], A_arr], axis=-1)
        _, mse_za = _fit_ridge_gcv(
            ZA[tr].reshape(-1, d_Z + A_arr.shape[2]),
            dZ[tr].reshape(-1, d_Z),
            ZA[va].reshape(-1, d_Z + A_arr.shape[2]),
            dZ[va].reshape(-1, d_Z),
        )
        report.rollout["action_mse_gain"] = float(1.0 - mse_za / (mse_z + EPS))
        if r2_real < 0.0:
            report.caveats.append(
                "Ridge IDM probe is underdetermined (r2_idm_real < 0); prefer r_act_median / "
                "r_act_exceedance via Z_pred_action_swap for action-sensitivity checks."
            )
        report.caveats.append(
            "Observational Ridge probes can be confounded by state–action inertia in passive "
            "rollouts."
        )

    if zp1 is not None and E >= 2:
        T1 = zp1.shape[1]
        Z_next = Z_arr[:, 1 : 1 + T1, :]
        e_norm = np.sum((zp1 - Z_next) ** 2, axis=-1)
        e_disc = np.sum((zp1 - np.roll(Z_next, -max(1, E // 2), axis=0)) ** 2, axis=-1)
        report.rollout["r_disc_median"] = float(np.median(e_disc / (e_norm + EPS)))
        report.rollout["r_disc_exceedance"] = float(np.mean(e_disc > e_norm))
        if Z_pred_action_swap is not None:
            zsw = to_float64(Z_pred_action_swap, "Z_pred_action_swap", ndim=3)
            if zsw.shape[0] != E or zsw.shape[2] != d_Z or zsw.shape[1] > T1:
                raise ValueError(
                    f"Z_pred_action_swap shape {zsw.shape} incompatible with 1-step preds"
                )
            e_act = np.sum((zsw - Z_arr[:, 1 : 1 + zsw.shape[1], :]) ** 2, axis=-1)
            report.rollout["r_act_median"] = float(
                np.median(e_act / (e_norm[:, : zsw.shape[1]] + EPS))
            )
            report.rollout["r_act_exceedance"] = float(np.mean(e_act > e_norm[:, : zsw.shape[1]]))
        report.caveats.append(
            "Counterfactual surprise ratios are strictly within-model; never compare raw "
            "magnitudes across architectures."
        )

    scores: np.ndarray | None = None
    if surprise_scores is not None:
        scores = to_float64(surprise_scores, "surprise_scores", ndim=2)
        if scores.shape != (E, T - 1):
            raise ValueError(f"surprise_scores must have shape {(E, T - 1)}, got {scores.shape}")
    elif zp1 is not None:
        scores = np.linalg.norm(Z_arr[:, 1 : 1 + zp1.shape[1], :] - zp1, axis=-1)

    if scores is not None:
        sw_m, sw_f, sw_cav, sw_c = _switch_calibration(
            scores,
            regime_labels,
            calib_episodes,
            tau_wake,
            tau_switch,
            persistence,
            surprise_scale=surprise_scale,
        )
        report.rollout.update(sw_m)
        report.flags.extend(sw_f)
        report.caveats.extend(sw_cav)
        report.curves.update(sw_c)

    return report
