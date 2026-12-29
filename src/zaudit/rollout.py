"""Latent rollout diagnostics: drift(h), Ridge IDM, surprise ratios, switch calibration."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy import stats

from ._utils import (
    EPS,
    episode_percentile_bootstrap,
    pack_sequence,
    paired_drift_bootstrap,
    to_float64,
)
from .audit import AuditReport, Flag
from .geometry import GEOMETRY_CAVEATS, _audit_single_space, _transmission_f_tr

RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-3, 8, 12))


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
    surprise_scale: Literal["std", "mad", "quantile"] = "std",
    quantile_ref: float = 0.95,
    step_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[Flag], list[str], dict[str, np.ndarray]]:
    """Standardize surprise on calibration nominal steps and score switch detection.

    `mean_detection_delay` is 0-indexed elapsed steps from each regime onset (`r[t] != 0`
    at `t == 0` or `r[t] != r[t-1]`) until `persistence` consecutive valid steps satisfy
    `s_t >= tau_switch` (minimum delay = `persistence - 1`).
    """
    if surprise_scale not in ("std", "mad", "quantile"):
        raise ValueError(
            f"surprise_scale must be 'std', 'mad', or 'quantile', got {surprise_scale!r}"
        )
    if not (0.5 < quantile_ref < 1.0):
        raise ValueError(f"quantile_ref must be in (0.5, 1.0), got {quantile_ref}")

    E, T_s = scores.shape
    vm = np.ones((E, T_s), dtype=bool) if step_mask is None else step_mask.astype(bool)
    if regime_labels is not None:
        reg_arr, _ = pack_sequence(regime_labels, 1, "regime_labels")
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

    cal_nom = scores[cal][(regimes[cal] == 0) & vm[cal]]
    if cal_nom.size == 0:
        cal_nom = scores[cal][vm[cal]]
    mu_nom, sigma_nom = float(np.mean(cal_nom)), float(np.std(cal_nom))
    median_nom = float(np.median(cal_nom))
    mad_sigma = float(1.4826022185 * np.median(np.abs(cal_nom - median_nom)))
    tail_ratio = float(sigma_nom / (mad_sigma + EPS)) if mad_sigma > EPS else float("nan")
    zero_frac = float(np.mean(np.abs(cal_nom) <= EPS))
    q50 = float(np.quantile(cal_nom, 0.50))
    q_ref = float(np.quantile(cal_nom, quantile_ref))
    q_sigma = float((q_ref - q50) / float(stats.norm.ppf(quantile_ref)))

    caveats: list[str] = []
    if surprise_scale == "std":
        center, scale, scale_used = mu_nom, sigma_nom, "std"
    elif surprise_scale == "mad":
        if mad_sigma > EPS:
            center, scale, scale_used = median_nom, mad_sigma, "mad"
        else:
            p25, p75 = np.percentile(cal_nom, [25.0, 75.0])
            iqr_sigma = float((p75 - p25) / 1.3489795)
            if iqr_sigma > EPS:
                center, scale, scale_used = median_nom, iqr_sigma, "iqr_fallback"
                caveats.append(
                    "Zero MAD on calibration nominal surprise; fell back to IQR scaling "
                    "(iqr_fallback)."
                )
            else:
                center, scale, scale_used = mu_nom, sigma_nom, "std_fallback"
                caveats.append(
                    "Zero MAD and IQR on calibration nominal surprise; fell back to std scaling "
                    "(std_fallback)."
                )
    else:
        if q_sigma > EPS:
            center, scale, scale_used = q50, q_sigma, "quantile"
        else:
            q99_sigma = float(
                (float(np.quantile(cal_nom, 0.99)) - q50) / float(stats.norm.ppf(0.99))
            )
            if q99_sigma > EPS:
                center, scale, scale_used = q50, q99_sigma, "quantile_q99_fallback"
                caveats.append(
                    "Zero upper-tail quantile spread at quantile_ref; fell back to q99 "
                    "(quantile_q99_fallback)."
                )
            else:
                center, scale, scale_used = mu_nom, sigma_nom, "std_fallback"
                caveats.append(
                    "Zero quantile spread through q99; fell back to std scaling (std_fallback)."
                )

    s_eval, r_eval, v_eval = (scores[ev] - center) / (scale + EPS), regimes[ev], vm[ev]
    nom_vals = s_eval[(r_eval == 0) & v_eval]
    shift_vals = s_eval[(r_eval != 0) & v_eval]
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
    if surprise_scale in ("std", "mad") and zero_frac >= 0.30 and sigma_nom > EPS:
        flags.append(
            Flag(
                "ZERO_INFLATED_SURPRISE_BASELINE",
                "warning",
                f"zero_fraction_nom={zero_frac:.2f} >= 0.30; consider surprise_scale='quantile'.",
            )
        )
    if surprise_scale == "quantile" and scale_used == "std_fallback":
        flags.append(
            Flag(
                "DEGENERATE_SURPRISE_BASELINE",
                "warning",
                "Calibration nominal surprise has zero quantile spread through q99 (std_fallback).",
            )
        )
        if zero_frac >= 0.30:
            flags.append(
                Flag(
                    "ZERO_INFLATED_SURPRISE_BASELINE",
                    "warning",
                    f"zero_fraction_nom={zero_frac:.2f} >= 0.30 with degenerate quantile baseline.",
                )
            )

    out: dict[str, Any] = {
        "mu_nom": mu_nom,
        "sigma_nom": sigma_nom,
        "median_nom": median_nom,
        "mad_sigma": mad_sigma,
        "tail_inflation_ratio": tail_ratio,
        "zero_fraction_nom": zero_frac,
        "q_ref_nom": q_ref,
        "quantile_sigma": q_sigma,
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
        flat_s, flat_r = s_eval[v_eval], r_eval[v_eval]
        pos = flat_r != 0
        n_pos, n_neg = int(np.sum(pos)), int(flat_r.size - int(np.sum(pos)))
        u_stat = float(np.sum(stats.rankdata(flat_s)[pos]) - n_pos * (n_pos + 1) / 2.0)
        out["switch_auroc"] = float(u_stat / (n_pos * n_neg))

        delays: list[int] = []
        by_trans: dict[str, list[int | None]] = {}
        n_onsets, n_ret, n_rec, p_len = 0, 0, 0, max(1, int(persistence))
        for ep_s, ep_r, ep_v in zip(s_eval, r_eval, v_eval, strict=True):
            sv, rv = ep_s[ep_v], ep_r[ep_v]
            if sv.size == 0:
                continue
            onsets: list[int] = [0] if rv[0] != 0 else []
            onsets.extend((np.flatnonzero((rv[1:] != 0) & (rv[1:] != rv[:-1])) + 1).tolist())
            for t0 in onsets:
                n_onsets += 1
                tr_key = f"start->{int(rv[0])}" if t0 == 0 else f"{int(rv[t0 - 1])}->{int(rv[t0])}"
                det_delay: int | None = None
                for t in range(int(t0), sv.size - p_len + 1):
                    if np.all(sv[t : t + p_len] >= tau_switch):
                        det_delay = int(t + p_len - 1 - t0)
                        delays.append(det_delay)
                        break
                by_trans.setdefault(tr_key, []).append(det_delay)
            for t0 in (np.flatnonzero((rv[1:] == 0) & (rv[:-1] != 0)) + 1).tolist():
                n_ret += 1
                if np.any(sv[int(t0) : min(sv.size, int(t0) + p_len)] < tau_wake):
                    n_rec += 1
        out["n_regime_transitions"] = n_onsets
        out["detection_rate"] = float(len(delays) / n_onsets) if n_onsets > 0 else float("nan")
        out["mean_detection_delay"] = float(np.mean(delays)) if delays else float("nan")
        if by_trans:
            out["detection_rate_by_transition"] = {
                k: {
                    "n": len(v),
                    "detection_rate": float(sum(d is not None for d in v) / len(v)),
                    "mean_delay": (
                        float(np.mean([d for d in v if d is not None]))
                        if any(d is not None for d in v)
                        else float("nan")
                    ),
                }
                for k, v in by_trans.items()
            }
        if n_ret > 0:
            out["n_return_to_nominal"] = n_ret
            out["recovery_rate"] = float(n_rec / n_ret)

    sw_eps = np.flatnonzero(np.any((r_eval != 0) & v_eval, axis=1))
    ex_idx = int(sw_eps[0]) if sw_eps.size > 0 else 0
    curves = {
        "surprise_nominal": nom_vals[: min(nom_vals.size, 2048)],
        "surprise_shifted": shift_vals[: min(shift_vals.size, 2048)],
        "s_t_example": s_eval[ex_idx][v_eval[ex_idx]],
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
    Z_pred_base: Any | None = None,
    surprise_scores: Any | None = None,
    regime_labels: Any | None = None,
    calib_episodes: Any | None = None,
    valid_mask: Any | None = None,
    surprise_mask: Any | None = None,
    tau_wake: float = 2.0,
    tau_switch: float = 4.0,
    persistence: int = 3,
    surprise_scale: Literal["std", "mad", "quantile"] = "std",
    quantile_ref: float = 0.95,
    n_boot: int = 1000,
    seed: int = 0,
) -> AuditReport:
    """Audit latent world-model trajectories, rollouts, action sensitivity, and surprise.

    Accepts dense `[E, T, d]` arrays (with optional boolean `valid_mask [E, T]`) or ragged
    sequences of per-episode `[T_e, d]` arrays. `mean_detection_delay` is 0-indexed from each
    regime onset until `persistence` consecutive valid steps satisfy `s_t >= tau_switch`.
    """
    if surprise_scale not in ("std", "mad", "quantile"):
        raise ValueError(
            f"surprise_scale must be 'std', 'mad', or 'quantile', got {surprise_scale!r}"
        )
    if not (0.5 < quantile_ref < 1.0):
        raise ValueError(f"quantile_ref must be in (0.5, 1.0), got {quantile_ref}")

    Z_arr, z_lens = pack_sequence(Z, 2, "Z")
    E, T, d_Z = Z_arr.shape
    if T < 2 or (z_lens is not None and int(z_lens.min()) < 2):
        raise ValueError(f"Z must have T >= 2 timesteps per episode, got shape {Z_arr.shape}")

    vm: np.ndarray | None = None
    if valid_mask is not None:
        vm = to_float64(valid_mask, "valid_mask", ndim=2) > 0.5
        if vm.shape != (E, T):
            raise ValueError(f"valid_mask shape {vm.shape} != {(E, T)}")
    if z_lens is not None:
        rag_m = np.arange(T)[None, :] < z_lens[:, None]
        vm = rag_m if vm is None else (vm & rag_m)

    if vm is None:
        Z_flat = Z_arr.reshape(E * T, d_Z)
        ep_ids = np.repeat(np.arange(E, dtype=np.int64), T)
    else:
        Z_flat = Z_arr[vm]
        ep_ids = np.broadcast_to(np.arange(E, dtype=np.int64)[:, None], (E, T))[vm]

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
    if vm is not None:
        ep_lens = vm.sum(axis=1)
        report.rollout["valid_step_fraction"] = float(np.mean(vm))
        report.rollout["min_episode_len"] = int(ep_lens.min())
        report.rollout["max_episode_len"] = int(ep_lens.max())

    if H is not None:
        H_arr, h_lens = pack_sequence(H, 2, "H")
        if H_arr.shape[:2] != (E, T) or (
            z_lens is not None and h_lens is not None and not np.array_equal(h_lens, z_lens)
        ):
            raise ValueError(f"H shape {H_arr.shape[:2]} incompatible with Z {(E, T)}")
        H_flat = H_arr.reshape(E * T, H_arr.shape[2]) if vm is None else H_arr[vm]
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
    h_mask: np.ndarray | None = None
    if Z_pred is not None:
        Z_pred_arr, p_lens = pack_sequence(Z_pred, 2, "Z_pred")
        if Z_pred_arr.shape[0] != E or Z_pred_arr.shape[2] != d_Z or Z_pred_arr.shape[1] > T - 1:
            raise ValueError(f"Z_pred shape {Z_pred_arr.shape} incompatible with Z {Z_arr.shape}")
        H_len = Z_pred_arr.shape[1]
        num_ep = np.linalg.norm(Z_pred_arr - Z_arr[:, 1 : 1 + H_len, :], axis=-1)
        den_ep = np.linalg.norm(Z_arr[:, 0:1, :] - Z_arr[:, 1 : 1 + H_len, :], axis=-1)
        if vm is not None or p_lens is not None:
            h_mask = np.ones((E, H_len), dtype=bool)
            if vm is not None:
                h_mask &= vm[:, 0:1] & vm[:, 1 : 1 + H_len]
            if p_lens is not None:
                h_mask &= np.arange(H_len)[None, :] < p_lens[:, None]
            cnt = h_mask.sum(axis=0)
            valid_h = cnt > 0
            num_m = np.where(h_mask, num_ep, 0.0).sum(axis=0) / np.maximum(cnt, 1)
            den_m = np.where(h_mask, den_ep, 0.0).sum(axis=0) / np.maximum(cnt, 1)
            drift_by_h = np.where(valid_h, num_m / (den_m + EPS), np.nan)
            report.rollout["valid_episodes_by_h"] = cnt.astype(int).tolist()
            if not np.any(valid_h):
                report.caveats.append(
                    "No valid episodes at t=0 for drift(h); use surprise_mask (not valid_mask) "
                    "to exclude warmup steps without masking the t=0 rollout anchor."
                )
        else:
            drift_by_h = num_ep.mean(axis=0) / (den_ep.mean(axis=0) + EPS)
        fin_d = drift_by_h[np.isfinite(drift_by_h)]
        drift_mean = float(np.mean(fin_d)) if fin_d.size > 0 else float("nan")
        report.rollout.update({"drift_by_h": drift_by_h.tolist(), "drift_mean": drift_mean})
        report.curves["drift_by_h"] = drift_by_h
        if n_boot > 0 and E >= 2:
            lo, hi, m_ci = episode_percentile_bootstrap(num_ep, den_ep, n_boot, seed, mask=h_mask)
            report.ci_95["drift_mean"] = [m_ci[0], m_ci[1]]
            report.curves.update({"drift_ci_lo": lo, "drift_ci_hi": hi})
        if fin_d.size > 0 and np.any(fin_d >= 1.0):
            report.flags.append(
                Flag(
                    "WORSE_THAN_COPY",
                    "error",
                    f"max drift(h)={float(np.max(fin_d)):.3f} >= 1.0.",
                )
            )

        if Z_pred_base is not None:
            Zb_arr, b_lens = pack_sequence(Z_pred_base, 2, "Z_pred_base")
            if Zb_arr.shape != Z_pred_arr.shape:
                raise ValueError(
                    f"Z_pred_base shape {Zb_arr.shape} != Z_pred shape {Z_pred_arr.shape}"
                )
            pair_mask = h_mask
            if b_lens is not None:
                bm = np.arange(H_len)[None, :] < b_lens[:, None]
                pair_mask = bm if pair_mask is None else (pair_mask & bm)
            num_b = np.linalg.norm(Zb_arr - Z_arr[:, 1 : 1 + H_len, :], axis=-1)
            if pair_mask is not None:
                cnt_p = pair_mask.sum(axis=0)
                vh = cnt_p > 0
                num_bm = np.where(pair_mask, num_b, 0.0).sum(axis=0) / np.maximum(cnt_p, 1)
                den_pm = np.where(pair_mask, den_ep, 0.0).sum(axis=0) / np.maximum(cnt_p, 1)
                drift_base_by_h = np.where(vh, num_bm / (den_pm + EPS), np.nan)
            else:
                drift_base_by_h = num_b.mean(axis=0) / (den_ep.mean(axis=0) + EPS)
            delta_by_h = drift_by_h - drift_base_by_h
            fin_db = drift_base_by_h[np.isfinite(drift_base_by_h)]
            fin_dl = delta_by_h[np.isfinite(delta_by_h)]
            report.rollout["drift_base_by_h"] = drift_base_by_h.tolist()
            report.rollout["drift_base_mean"] = (
                float(np.mean(fin_db)) if fin_db.size > 0 else float("nan")
            )
            report.rollout["delta_drift_by_h"] = delta_by_h.tolist()
            report.rollout["delta_drift_mean"] = (
                float(np.mean(fin_dl)) if fin_dl.size > 0 else float("nan")
            )
            if H_len >= 3:
                slope = float(delta_by_h[-1] - delta_by_h[0])
                report.rollout["delta_drift_slope"] = slope
            sq_p = np.sum((Z_pred_arr - Z_arr[:, 1 : 1 + H_len, :]) ** 2, axis=-1)
            sq_b = np.sum((Zb_arr - Z_arr[:, 1 : 1 + H_len, :]) ** 2, axis=-1)
            if pair_mask is not None:
                ep_cnt = pair_mask.sum(axis=1)
                ep_ok = ep_cnt > 0
                ep_mp = np.where(pair_mask, sq_p, 0.0).sum(axis=1)[ep_ok] / ep_cnt[ep_ok]
                ep_mb = np.where(pair_mask, sq_b, 0.0).sum(axis=1)[ep_ok] / ep_cnt[ep_ok]
                rel_imp = (
                    float(
                        1.0
                        - float(np.sum(sq_p[pair_mask])) / (float(np.sum(sq_b[pair_mask])) + EPS)
                    )
                    if np.any(pair_mask)
                    else float("nan")
                )
            else:
                ep_mp, ep_mb = sq_p.mean(axis=1), sq_b.mean(axis=1)
                rel_imp = float(1.0 - float(np.mean(sq_p)) / (float(np.mean(sq_b)) + EPS))
            report.rollout["mse_rel_improvement"] = rel_imp
            report.rollout["episode_win_rate"] = (
                float(np.mean(ep_mp < ep_mb)) if ep_mp.size else float("nan")
            )
            if n_boot > 0 and E >= 2:
                d_lo, d_hi, dm_ci, sl_ci, last_ci = paired_drift_bootstrap(
                    num_ep, num_b, den_ep, n_boot, seed, mask=pair_mask
                )
                report.ci_95["delta_drift_mean"] = [dm_ci[0], dm_ci[1]]
                report.curves.update({"delta_drift_ci_lo": d_lo, "delta_drift_ci_hi": d_hi})
                if np.isfinite(dm_ci[0]) and dm_ci[0] > 0.0:
                    report.flags.append(
                        Flag(
                            "REGRESSION_VS_BASE",
                            "error",
                            f"delta_drift_mean 95% CI [{dm_ci[0]:.3f}, {dm_ci[1]:.3f}] "
                            "> 0 vs baseline.",
                        )
                    )
                if H_len >= 3:
                    report.ci_95["delta_drift_slope"] = [sl_ci[0], sl_ci[1]]
                    report.ci_95["delta_drift_last"] = [last_ci[0], last_ci[1]]
                    slope = float(delta_by_h[-1] - delta_by_h[0])
                    if (
                        np.isfinite(delta_by_h[-1])
                        and delta_by_h[-1] > 0.0
                        and np.isfinite(slope)
                        and slope > 0.0
                        and (
                            (np.isfinite(sl_ci[0]) and sl_ci[0] > 0.0)
                            or (np.isfinite(last_ci[0]) and last_ci[0] > 0.0)
                        )
                    ):
                        report.flags.append(
                            Flag(
                                "LATE_HORIZON_DIVERGENCE",
                                "warning",
                                f"delta_drift_last={delta_by_h[-1]:.3f} > 0, "
                                f"slope={slope:+.3f} > 0 vs baseline.",
                            )
                        )

    trans_mask: np.ndarray | None = (vm[:, :-1] & vm[:, 1:]) if vm is not None else None

    zp1: np.ndarray | None = None
    zp1_mask: np.ndarray | None = None
    if Z_pred_1step is not None:
        zp1, zp1_lens = pack_sequence(Z_pred_1step, 2, "Z_pred_1step")
        if zp1.shape[0] != E or zp1.shape[2] != d_Z or zp1.shape[1] > T - 1:
            raise ValueError(f"Z_pred_1step shape {zp1.shape} incompatible with Z {Z_arr.shape}")
        if trans_mask is not None or zp1_lens is not None:
            zp1_mask = np.ones((E, zp1.shape[1]), dtype=bool)
            if trans_mask is not None:
                zp1_mask &= trans_mask[:, : zp1.shape[1]]
            if zp1_lens is not None:
                zp1_mask &= np.arange(zp1.shape[1])[None, :] < zp1_lens[:, None]
    elif Z_pred_arr is not None:
        zp1 = Z_pred_arr[:, 0:1, :]
        if h_mask is not None:
            zp1_mask = h_mask[:, 0:1]

    if A is not None and E >= 6:
        if isinstance(A, (list, tuple)):
            el0 = to_float64(A[0], "A[0]")
            A_arr, _ = pack_sequence(A, el0.ndim, "A")
        else:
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
        if trans_mask is None:
            X_tr_r, Y_tr_r = X_idm[tr].reshape(-1, 2 * d_Z), A_arr[tr].reshape(-1, A_arr.shape[2])
            X_va_r, Y_va_r = X_idm[va].reshape(-1, 2 * d_Z), A_arr[va].reshape(-1, A_arr.shape[2])
        else:
            X_tr_r, Y_tr_r = X_idm[tr][trans_mask[tr]], A_arr[tr][trans_mask[tr]]
            X_va_r, Y_va_r = X_idm[va][trans_mask[va]], A_arr[va][trans_mask[va]]

        r2_real, _ = _fit_ridge_gcv(X_tr_r, Y_tr_r, X_va_r, Y_va_r)
        report.rollout["r2_idm_real"] = r2_real
        if zp1 is not None:
            T1 = zp1.shape[1]
            X_p = np.concatenate([Z_arr[:, :T1, :], zp1 - Z_arr[:, :T1, :]], axis=-1)
            if zp1_mask is None:
                X_tr_p, Y_tr_p = (
                    X_p[tr].reshape(-1, 2 * d_Z),
                    A_arr[tr, :T1, :].reshape(-1, A_arr.shape[2]),
                )
                X_va_p, Y_va_p = (
                    X_p[va].reshape(-1, 2 * d_Z),
                    A_arr[va, :T1, :].reshape(-1, A_arr.shape[2]),
                )
            else:
                X_tr_p, Y_tr_p = X_p[tr][zp1_mask[tr]], A_arr[tr, :T1, :][zp1_mask[tr]]
                X_va_p, Y_va_p = X_p[va][zp1_mask[va]], A_arr[va, :T1, :][zp1_mask[va]]
            r2_pred, _ = _fit_ridge_gcv(X_tr_p, Y_tr_p, X_va_p, Y_va_p)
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
        ZA = np.concatenate([Z_arr[:, :-1, :], A_arr], axis=-1)
        if trans_mask is None:
            _, mse_z = _fit_ridge_gcv(
                Z_arr[tr, :-1, :].reshape(-1, d_Z),
                dZ[tr].reshape(-1, d_Z),
                Z_arr[va, :-1, :].reshape(-1, d_Z),
                dZ[va].reshape(-1, d_Z),
            )
            _, mse_za = _fit_ridge_gcv(
                ZA[tr].reshape(-1, d_Z + A_arr.shape[2]),
                dZ[tr].reshape(-1, d_Z),
                ZA[va].reshape(-1, d_Z + A_arr.shape[2]),
                dZ[va].reshape(-1, d_Z),
            )
        else:
            _, mse_z = _fit_ridge_gcv(
                Z_arr[tr, :-1, :][trans_mask[tr]],
                dZ[tr][trans_mask[tr]],
                Z_arr[va, :-1, :][trans_mask[va]],
                dZ[va][trans_mask[va]],
            )
            _, mse_za = _fit_ridge_gcv(
                ZA[tr][trans_mask[tr]],
                dZ[tr][trans_mask[tr]],
                ZA[va][trans_mask[va]],
                dZ[va][trans_mask[va]],
            )
        report.rollout["action_mse_gain"] = float(1.0 - mse_za / (mse_z + EPS))
        if (2 * d_Z > X_tr_r.shape[0]) or (r2_real < 0.0):
            report.flags.append(
                Flag(
                    "IDM_UNDERDETERMINED",
                    "info",
                    f"Ridge IDM underdetermined (2*d_Z={2 * d_Z}, N_train={X_tr_r.shape[0]}, "
                    f"r2_idm_real={r2_real:.3f}); prefer r_act via Z_pred_action_swap.",
                )
            )
            report.caveats.append(
                "Ridge IDM probe is underdetermined (2*d_Z > N_train or r2_idm_real < 0); "
                "prefer r_act_median / r_act_exceedance via Z_pred_action_swap."
            )
        report.caveats.append(
            "Observational Ridge probes can be confounded by state–action inertia in passive "
            "rollouts."
        )

    if zp1 is not None and E >= 2:
        T1 = zp1.shape[1]
        Z_next = Z_arr[:, 1 : 1 + T1, :]
        e_norm = np.sum((zp1 - Z_next) ** 2, axis=-1)
        off = max(1, E // 2)
        e_disc = np.sum((zp1 - np.roll(Z_next, -off, axis=0)) ** 2, axis=-1)
        if zp1_mask is not None:
            dm = zp1_mask & np.roll(zp1_mask, -off, axis=0)
            report.rollout["r_disc_median"] = (
                float(np.median(e_disc[dm] / (e_norm[dm] + EPS))) if np.any(dm) else float("nan")
            )
            report.rollout["r_disc_exceedance"] = (
                float(np.mean(e_disc[dm] > e_norm[dm])) if np.any(dm) else float("nan")
            )
        else:
            report.rollout["r_disc_median"] = float(np.median(e_disc / (e_norm + EPS)))
            report.rollout["r_disc_exceedance"] = float(np.mean(e_disc > e_norm))
        if Z_pred_action_swap is not None:
            zsw, _ = pack_sequence(Z_pred_action_swap, 2, "Z_pred_action_swap")
            if zsw.shape[0] != E or zsw.shape[2] != d_Z or zsw.shape[1] > T1:
                raise ValueError(
                    f"Z_pred_action_swap shape {zsw.shape} incompatible with 1-step preds"
                )
            e_act = np.sum((zsw - Z_arr[:, 1 : 1 + zsw.shape[1], :]) ** 2, axis=-1)
            en_s = e_norm[:, : zsw.shape[1]]
            if zp1_mask is not None:
                sm = zp1_mask[:, : zsw.shape[1]]
                report.rollout["r_act_median"] = (
                    float(np.median(e_act[sm] / (en_s[sm] + EPS))) if np.any(sm) else float("nan")
                )
                report.rollout["r_act_exceedance"] = (
                    float(np.mean(e_act[sm] > en_s[sm])) if np.any(sm) else float("nan")
                )
            else:
                report.rollout["r_act_median"] = float(np.median(e_act / (en_s + EPS)))
                report.rollout["r_act_exceedance"] = float(np.mean(e_act > en_s))
        report.caveats.append(
            "Counterfactual surprise ratios are strictly within-model; never compare raw "
            "magnitudes across architectures."
        )

    scores: np.ndarray | None = None
    score_mask: np.ndarray | None = None
    if surprise_scores is not None:
        scores, s_lens = pack_sequence(surprise_scores, 1, "surprise_scores")
        if scores.shape != (E, T - 1):
            raise ValueError(f"surprise_scores must have shape {(E, T - 1)}, got {scores.shape}")
        score_mask = trans_mask
        if s_lens is not None:
            sm_s = np.arange(T - 1)[None, :] < s_lens[:, None]
            score_mask = sm_s if score_mask is None else (score_mask & sm_s)
    elif Z_pred_1step is not None and zp1 is not None:
        scores = np.linalg.norm(Z_arr[:, 1 : 1 + zp1.shape[1], :] - zp1, axis=-1)
        score_mask = zp1_mask
    elif Z_pred_arr is not None:
        scores = np.linalg.norm(Z_arr[:, 1:2, :] - Z_pred_arr[:, 0:1, :], axis=-1)
        score_mask = h_mask[:, 0:1] if h_mask is not None else None
        report.caveats.append(
            "Surprise calibration fell back to 1-step open-loop predictions (h=1 only); "
            "pass surprise_scores or Z_pred_1step for full per-timestep calibration."
        )

    if scores is not None and surprise_mask is not None:
        sm_arr, sm_lens = pack_sequence(surprise_mask, 1, "surprise_mask")
        sm_b = sm_arr > 0.5
        if sm_lens is not None:
            sm_b &= np.arange(sm_b.shape[1])[None, :] < sm_lens[:, None]
        if scores.shape[1] == 1 and sm_b.shape == (E, T - 1):
            sm_b = sm_b[:, 0:1]
        if sm_b.shape != scores.shape:
            raise ValueError(f"surprise_mask shape {sm_b.shape} != scores shape {scores.shape}")
        score_mask = sm_b if score_mask is None else (score_mask & sm_b)

    if scores is not None and (score_mask is None or np.any(score_mask)):
        sw_m, sw_f, sw_cav, sw_c = _switch_calibration(
            scores,
            regime_labels,
            calib_episodes,
            tau_wake,
            tau_switch,
            persistence,
            surprise_scale=surprise_scale,
            quantile_ref=quantile_ref,
            step_mask=score_mask,
        )
        report.rollout.update(sw_m)
        report.flags.extend(sw_f)
        report.caveats.extend(sw_cav)
        report.curves.update(sw_c)

    return report
