"""Latent rollout diagnostics: drift(h), Ridge IDM probes, surprise ratios, switch calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ._utils import EPS, episode_percentile_bootstrap, to_float64
from .audit import AuditReport, Flag
from .geometry import GEOMETRY_CAVEATS, _audit_single_space, _transmission_f_tr

RIDGE_ALPHAS = (1e-3, 1e-1, 1e1, 1e3)


def _fit_ridge_gcv(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> tuple[float, float, float]:
    """Standardize on train split, select Ridge alpha via SVD GCV, evaluate (r2, mse) on val."""
    x_mu = X_tr.mean(axis=0)
    x_sd = np.where(X_tr.std(axis=0) > EPS, X_tr.std(axis=0), 1.0)
    y_mu = Y_tr.mean(axis=0)
    y_sd = np.where(Y_tr.std(axis=0) > EPS, Y_tr.std(axis=0), 1.0)

    Xs_tr = (X_tr - x_mu) / x_sd
    Ys_tr = (Y_tr - y_mu) / y_sd
    Xs_va = (X_va - x_mu) / x_sd
    Ys_va = (Y_va - y_mu) / y_sd

    U, s, Vt = np.linalg.svd(Xs_tr, full_matrices=False)
    n = float(Xs_tr.shape[0])
    s2 = s * s
    UtY = U.T @ Ys_tr
    total_y2 = float(np.sum(Ys_tr * Ys_tr))
    proj_y2 = float(np.sum(UtY * UtY))
    orth_rss = max(total_y2 - proj_y2, 0.0)

    best_alpha = alphas[0]
    best_gcv = float("inf")
    for alpha in alphas:
        shrink = s2 / (s2 + alpha)
        df = float(np.sum(shrink))
        rss = orth_rss + float(np.sum(((1.0 - shrink)[:, None] * UtY) ** 2))
        gcv = rss / (max(n - df, 1e-6) ** 2)
        if gcv < best_gcv:
            best_gcv = gcv
            best_alpha = alpha

    W = Vt.T @ ((s / (s2 + best_alpha))[:, None] * UtY)
    Y_hat = Xs_va @ W
    err = Ys_va - Y_hat
    mse = float(np.mean(err * err))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((Ys_va - Ys_va.mean(axis=0)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + EPS))
    return r2, mse, float(best_alpha)


def _switch_calibration(
    scores: np.ndarray,
    regime_labels: np.ndarray | None,
    calib_episodes: Any | None,
    tau_wake: float,
    tau_switch: float,
    persistence: int,
) -> tuple[dict[str, Any], list[Flag], dict[str, np.ndarray]]:
    """Standardize surprise on nominal calibration steps and score regime-switch detection.

    `mean_detection_delay` is 0-indexed elapsed steps from each `0 -> 1` transition onset
    `t0` to the trigger step `t_trig = t + persistence - 1` where `persistence` consecutive
    steps satisfy `s_t >= tau_switch`, so the minimum possible delay is `persistence - 1`.
    """
    E, T_s = scores.shape
    if regime_labels is not None:
        reg_arr = to_float64(regime_labels, "regime_labels", ndim=2)
        if reg_arr.shape != scores.shape:
            raise ValueError(
                f"regime_labels shape {reg_arr.shape} must match scores shape {scores.shape}"
            )
        regimes = (reg_arr > 0.5).astype(np.int64)
    else:
        regimes = np.zeros((E, T_s), dtype=np.int64)

    calib_mask = np.zeros(E, dtype=bool)
    if calib_episodes is not None:
        idx = np.asarray(calib_episodes, dtype=np.int64)
        calib_mask[idx] = True
    else:
        calib_mask[: max(1, E // 2)] = True
    eval_mask = ~calib_mask if np.any(~calib_mask) else calib_mask

    cal_nom = scores[calib_mask][regimes[calib_mask] == 0]
    if cal_nom.size == 0:
        cal_nom = scores[calib_mask].ravel()
    mu_nom = float(np.mean(cal_nom))
    sigma_nom = float(np.std(cal_nom))

    s_eval = (scores[eval_mask] - mu_nom) / (sigma_nom + EPS)
    r_eval = regimes[eval_mask]

    nom_vals = s_eval[r_eval == 0]
    shift_vals = s_eval[r_eval == 1]
    nominal_fpr_wake = float(np.mean(nom_vals >= tau_wake)) if nom_vals.size > 0 else float("nan")

    flags: list[Flag] = []
    if np.isfinite(nominal_fpr_wake) and nominal_fpr_wake > 0.15:
        flags.append(
            Flag(
                "SURPRISE_FPR_DRIFT",
                "warning",
                f"nominal_fpr_wake={nominal_fpr_wake:.3f} > 0.15 at tau_wake={tau_wake}.",
            )
        )

    out: dict[str, Any] = {
        "mu_nom": mu_nom,
        "sigma_nom": sigma_nom,
        "nominal_fpr_wake": nominal_fpr_wake,
        "tau_wake": float(tau_wake),
        "tau_switch": float(tau_switch),
        "persistence": int(persistence),
    }

    if nom_vals.size > 0 and shift_vals.size > 0:
        flat_s = s_eval.ravel()
        flat_r = r_eval.ravel()
        ranks = stats.rankdata(flat_s)
        pos = flat_r == 1
        n_pos = int(np.sum(pos))
        n_neg = int(flat_r.size - n_pos)
        u_stat = float(np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0)
        out["switch_auroc"] = float(u_stat / (n_pos * n_neg))

        delays: list[int] = []
        n_onsets = 0
        p_len = max(1, int(persistence))
        for ep_s, ep_r in zip(s_eval, r_eval, strict=True):
            onsets = np.flatnonzero((ep_r[1:] == 1) & (ep_r[:-1] == 0)) + 1
            for t0 in onsets:
                n_onsets += 1
                triggered = False
                for t in range(int(t0), T_s - p_len + 1):
                    if np.all(ep_s[t : t + p_len] >= tau_switch):
                        delays.append(int(t + p_len - 1 - t0))
                        triggered = True
                        break
                if not triggered:
                    continue
        out["detection_rate"] = float(len(delays) / n_onsets) if n_onsets > 0 else float("nan")
        out["mean_detection_delay"] = float(np.mean(delays)) if delays else float("nan")

    # Representative held-out trace (prefer an episode with a switch)
    switch_eps = np.flatnonzero(np.any(r_eval == 1, axis=1))
    ex_idx = int(switch_eps[0]) if switch_eps.size > 0 else 0
    curves = {
        "surprise_nominal": nom_vals[: min(nom_vals.size, 2048)],
        "surprise_shifted": shift_vals[: min(shift_vals.size, 2048)],
        "s_t_example": s_eval[ex_idx],
    }
    return out, flags, curves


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
    n_boot: int = 1000,
    seed: int = 0,
) -> AuditReport:
    """Audit latent world-model trajectories, rollouts, action sensitivity, and surprise.

    When `regime_labels` contains both nominal (0) and shifted (1) held-out steps,
    `mean_detection_delay` reports the 0-indexed elapsed steps from each `0 -> 1` onset
    until `persistence` consecutive steps satisfy `s_t >= tau_switch` (minimum delay is
    `persistence - 1`; `NaN` if never triggered).
    """
    Z_arr = to_float64(Z, "Z", ndim=3)
    E, T, d_Z = Z_arr.shape
    if T < 2:
        raise ValueError(f"Z must have T >= 2 timesteps, got shape {Z_arr.shape}")

    # 1. Flattened geometry audit
    Z_flat = Z_arr.reshape(E * T, d_Z)
    prof_Z, geom_Z, flags, curves_Z = _audit_single_space(
        Z_flat, "Z", gamma=1.0, k_nn=10, max_knn_samples=4096, seed=seed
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
            H_flat, "H", gamma=1.0, k_nn=10, max_knn_samples=4096, seed=seed
        )
        report.profile["H"] = prof_H
        report.geometry["H"] = geom_H
        report.geometry["F_tr"] = _transmission_f_tr(
            H_flat - H_flat.mean(axis=0), Z_flat - Z_flat.mean(axis=0), gamma=1.0, rho=1e-3
        )
        report.flags.extend(flags_H)
        report.curves["eigvals_H"] = curves_H["eigvals_H"]

    # 2. Persistence-normalized open-loop drift(h)
    Z_pred_arr: np.ndarray | None = None
    if Z_pred is not None:
        Z_pred_arr = to_float64(Z_pred, "Z_pred", ndim=3)
        if Z_pred_arr.shape[0] != E or Z_pred_arr.shape[2] != d_Z:
            raise ValueError(
                f"Z_pred shape {Z_pred_arr.shape} incompatible with Z shape {Z_arr.shape}"
            )
        H_len = Z_pred_arr.shape[1]
        if H_len > T - 1:
            raise ValueError(f"Z_pred horizon H={H_len} exceeds T-1={T - 1}")
        num_ep = np.linalg.norm(Z_pred_arr - Z_arr[:, 1 : 1 + H_len, :], axis=-1)
        den_ep = np.linalg.norm(Z_arr[:, 0:1, :] - Z_arr[:, 1 : 1 + H_len, :], axis=-1)
        drift_by_h = num_ep.mean(axis=0) / (den_ep.mean(axis=0) + EPS)
        drift_mean = float(np.mean(drift_by_h))
        report.rollout["drift_by_h"] = drift_by_h.tolist()
        report.rollout["drift_mean"] = drift_mean
        report.curves["drift_by_h"] = drift_by_h
        if n_boot > 0 and E >= 2:
            lo, hi, mean_ci = episode_percentile_bootstrap(num_ep, den_ep, n_boot=n_boot, seed=seed)
            report.ci_95["drift_mean"] = [mean_ci[0], mean_ci[1]]
            report.curves["drift_ci_lo"] = lo
            report.curves["drift_ci_hi"] = hi
        if np.any(drift_by_h >= 1.0):
            report.flags.append(
                Flag(
                    "WORSE_THAN_COPY",
                    "error",
                    f"max drift(h)={float(np.max(drift_by_h)):.3f} >= 1.0 (persistence baseline).",
                )
            )

    # Resolve 1-step predictions
    zp1: np.ndarray | None = None
    if Z_pred_1step is not None:
        zp1 = to_float64(Z_pred_1step, "Z_pred_1step", ndim=3)
        if zp1.shape[0] != E or zp1.shape[2] != d_Z or zp1.shape[1] > T - 1:
            raise ValueError(f"Z_pred_1step shape {zp1.shape} incompatible with Z {Z_arr.shape}")
    elif Z_pred_arr is not None:
        zp1 = Z_pred_arr if Z_pred_arr.shape[1] == T - 1 else Z_pred_arr[:, 0:1, :]

    # 3. Observational action-sensitivity Ridge probes
    if A is not None and E >= 6:
        A_arr = to_float64(A, "A")
        if A_arr.ndim == 2:
            A_arr = A_arr[:, :, None]
        if A_arr.ndim != 3 or A_arr.shape[:2] != (E, T - 1):
            raise ValueError(f"A must have shape {(E, T - 1, 'd_a')}, got {A_arr.shape}")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(E)
        n_train = max(1, min(E - 1, int(np.floor(0.7 * E))))
        tr_eps, va_eps = perm[:n_train], perm[n_train:]

        dZ_real = Z_arr[:, 1:, :] - Z_arr[:, :-1, :]
        X_idm_real = np.concatenate([Z_arr[:, :-1, :], dZ_real], axis=-1)
        r2_real, _, _ = _fit_ridge_gcv(
            X_idm_real[tr_eps].reshape(-1, 2 * d_Z),
            A_arr[tr_eps].reshape(-1, A_arr.shape[2]),
            X_idm_real[va_eps].reshape(-1, 2 * d_Z),
            A_arr[va_eps].reshape(-1, A_arr.shape[2]),
        )
        report.rollout["r2_idm_real"] = r2_real

        if zp1 is not None:
            T1 = zp1.shape[1]
            dZ_pred = zp1 - Z_arr[:, :T1, :]
            X_idm_pred = np.concatenate([Z_arr[:, :T1, :], dZ_pred], axis=-1)
            r2_pred, _, _ = _fit_ridge_gcv(
                X_idm_pred[tr_eps].reshape(-1, 2 * d_Z),
                A_arr[tr_eps, :T1, :].reshape(-1, A_arr.shape[2]),
                X_idm_pred[va_eps].reshape(-1, 2 * d_Z),
                A_arr[va_eps, :T1, :].reshape(-1, A_arr.shape[2]),
            )
            gap = float(r2_real - r2_pred)
            report.rollout["r2_idm_pred"] = r2_pred
            report.rollout["idm_r2_gap"] = gap
            if r2_real >= 0.3 and gap >= 0.25:
                report.flags.append(
                    Flag(
                        "ACTION_BLIND_PREDICTOR",
                        "error",
                        f"r2_idm_real={r2_real:.3f}, r2_idm_pred={r2_pred:.3f} (gap={gap:.3f}).",
                    )
                )

        # Action-forecasting gain: Delta z_t ~ z_t vs Delta z_t ~ [z_t, a_t]
        _, mse_z, _ = _fit_ridge_gcv(
            Z_arr[tr_eps, :-1, :].reshape(-1, d_Z),
            dZ_real[tr_eps].reshape(-1, d_Z),
            Z_arr[va_eps, :-1, :].reshape(-1, d_Z),
            dZ_real[va_eps].reshape(-1, d_Z),
        )
        ZA_all = np.concatenate([Z_arr[:, :-1, :], A_arr], axis=-1)
        _, mse_za, _ = _fit_ridge_gcv(
            ZA_all[tr_eps].reshape(-1, d_Z + A_arr.shape[2]),
            dZ_real[tr_eps].reshape(-1, d_Z),
            ZA_all[va_eps].reshape(-1, d_Z + A_arr.shape[2]),
            dZ_real[va_eps].reshape(-1, d_Z),
        )
        report.rollout["action_mse_gain"] = float(1.0 - mse_za / (mse_z + EPS))
        report.caveats.append(
            "Observational Ridge probes can be confounded by state–action inertia in passive "
            "rollouts."
        )

    # 4. Within-model counterfactual surprise ratios (AC-MTM)
    if zp1 is not None and E >= 2:
        T1 = zp1.shape[1]
        Z_next = Z_arr[:, 1 : 1 + T1, :]
        e_norm = np.sum((zp1 - Z_next) ** 2, axis=-1)
        offset = max(1, E // 2)
        Z_disc = np.roll(Z_next, -offset, axis=0)
        e_disc = np.sum((zp1 - Z_disc) ** 2, axis=-1)
        report.rollout["r_disc_median"] = float(np.median(e_disc / (e_norm + EPS)))
        report.rollout["r_disc_exceedance"] = float(np.mean(e_disc > e_norm))

        if Z_pred_action_swap is not None:
            zsw = to_float64(Z_pred_action_swap, "Z_pred_action_swap", ndim=3)
            if zsw.shape[0] != E or zsw.shape[2] != d_Z or zsw.shape[1] > T1:
                raise ValueError(
                    f"Z_pred_action_swap shape {zsw.shape} incompatible with 1-step preds"
                )
            T_sw = zsw.shape[1]
            e_act = np.sum((zsw - Z_arr[:, 1 : 1 + T_sw, :]) ** 2, axis=-1)
            e_norm_sw = e_norm[:, :T_sw]
            report.rollout["r_act_median"] = float(np.median(e_act / (e_norm_sw + EPS)))
            report.rollout["r_act_exceedance"] = float(np.mean(e_act > e_norm_sw))

        report.caveats.append(
            "Counterfactual surprise ratios are strictly within-model; never compare raw "
            "magnitudes across architectures."
        )

    # 5. Streaming surprise & switch calibration
    scores: np.ndarray | None = None
    if surprise_scores is not None:
        scores = to_float64(surprise_scores, "surprise_scores", ndim=2)
        if scores.shape != (E, T - 1):
            raise ValueError(f"surprise_scores must have shape {(E, T - 1)}, got {scores.shape}")
    elif zp1 is not None:
        scores = np.linalg.norm(Z_arr[:, 1 : 1 + zp1.shape[1], :] - zp1, axis=-1)

    if scores is not None:
        sw_metrics, sw_flags, sw_curves = _switch_calibration(
            scores,
            regime_labels=regime_labels,
            calib_episodes=calib_episodes,
            tau_wake=tau_wake,
            tau_switch=tau_switch,
            persistence=persistence,
        )
        report.rollout.update(sw_metrics)
        report.flags.extend(sw_flags)
        report.curves.update(sw_curves)

    return report
