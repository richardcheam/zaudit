"""Pure-array Tier B counterfactual & decision-aligned diagnostics (simulator-free)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ._utils import EPS, cluster_mean_ci, to_float64
from .audit import AuditReport, Flag


def _nanmean(arr: np.ndarray) -> float:
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if fin.size > 0 else float("nan")


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.ptp(x)) <= EPS or float(np.ptp(y)) <= EPS:
        return float("nan")
    rx = stats.rankdata(x, method="average")
    ry = stats.rankdata(y, method="average")
    rxc, ryc = rx - rx.mean(), ry - ry.mean()
    denom = float(np.linalg.norm(rxc) * np.linalg.norm(ryc))
    return float(np.dot(rxc, ryc) / denom) if denom > EPS else float("nan")


def branch_decompose(
    Z_pred: Any, Z_real: Any, *, n_boot: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """Decompose same-start branch error into center/response MSE and scale–direction (Q, g, c)."""
    zp = to_float64(Z_pred, "Z_pred", ndim=3)
    zr = to_float64(Z_real, "Z_real", ndim=3)
    if zp.shape != zr.shape or zp.shape[1] < 2:
        raise ValueError(f"Z_pred {zp.shape} and Z_real {zr.shape} must match with K >= 2")
    S = zp.shape[0]
    p_bar, z_bar = zp.mean(axis=1, keepdims=True), zr.mean(axis=1, keepdims=True)
    R_hat, R = zp - p_bar, zr - z_bar

    mse_total_s = np.mean(np.sum((zp - zr) ** 2, axis=-1), axis=1)
    mse_center_s = np.sum((p_bar[:, 0, :] - z_bar[:, 0, :]) ** 2, axis=-1)
    mse_resp_s = np.mean(np.sum((R_hat - R) ** 2, axis=-1), axis=1)
    share_s = mse_center_s / (mse_total_s + EPS)

    nr = np.linalg.norm(R.reshape(S, -1), axis=1)
    nrh = np.linalg.norm(R_hat.reshape(S, -1), axis=1)
    ndiff = np.linalg.norm((R_hat - R).reshape(S, -1), axis=1)
    dot = np.sum(R_hat * R, axis=(1, 2))
    def_r = nr > EPS
    def_both = def_r & (nrh > EPS)

    g_s = np.where(def_r, nrh / np.maximum(nr, EPS), np.nan)
    c_s = np.where(def_both, np.clip(dot / np.maximum(nrh * nr, EPS), -1.0, 1.0), np.nan)
    floor_s = np.where(def_both, 1.0 - c_s * c_s, np.nan)
    amp_s = np.where(def_both, (g_s - c_s) ** 2, np.nan)
    q_s = np.where(def_r, (ndiff * ndiff) / np.maximum(nr * nr, EPS), np.nan)

    q_mean, g_mean, c_mean = _nanmean(q_s), _nanmean(g_s), _nanmean(c_s)
    flags: list[Flag] = []
    if np.isfinite(q_mean) and q_mean >= 1.0:
        flags.append(Flag("RESPONSE_WORSE_THAN_ZERO", "error", f"response_q={q_mean:.3f} >= 1.0."))
    if np.isfinite(g_mean) and g_mean < 0.5 and (not np.isfinite(c_mean) or c_mean > 0.2):
        flags.append(Flag("RESPONSE_SHRINKAGE", "warning", f"response_gain={g_mean:.3f} < 0.5."))
    if np.isfinite(g_mean) and np.isfinite(c_mean) and g_mean >= 0.7 and c_mean < 0.5:
        flags.append(
            Flag(
                "RESPONSE_DIRECTION_ROTATION",
                "error",
                f"gain={g_mean:.3f}, cosine={c_mean:.3f} < 0.5.",
            )
        )

    ci_95 = {
        k: v
        for k, arr in (
            ("center_mse_share", share_s),
            ("response_q", q_s),
            ("response_gain", g_s),
            ("response_cosine", c_s),
        )
        if (v := cluster_mean_ci(arr, n_boot, seed)) is not None
    }
    return {
        "mse_total": float(np.mean(mse_total_s)),
        "mse_center": float(np.mean(mse_center_s)),
        "mse_response": float(np.mean(mse_resp_s)),
        "center_mse_share": float(np.mean(share_s)),
        "response_q": q_mean,
        "response_gain": g_mean,
        "response_cosine": c_mean,
        "direction_floor": _nanmean(floor_s),
        "amplitude_excess": _nanmean(amp_s),
        "defined_start_fraction": float(np.mean(def_r)),
        "ci_95": ci_95,
        "flags": flags,
        "caveats": [
            "Direction floor (1 - c^2) is a monotone lower bound on Q only when "
            "response_cosine c >= 0."
        ],
        "per_start": {
            "mse_center": mse_center_s,
            "mse_response": mse_resp_s,
            "response_q": q_s,
            "response_gain": g_s,
            "response_cosine": c_s,
        },
    }


def pcse_oracle_audit(
    Z_pred: Any,
    Z_real: Any,
    Z_goal: Any,
    C_real: Any,
    *,
    top_k: int = 30,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Matched-candidate P/C/S/E oracle Spearman and elite physical cost audit."""
    zp = to_float64(Z_pred, "Z_pred", ndim=3)
    zr = to_float64(Z_real, "Z_real", ndim=3)
    if zp.shape != zr.shape or zp.shape[1] < 2:
        raise ValueError(f"Z_pred {zp.shape} and Z_real {zr.shape} must match with K >= 2")
    S, K, d = zp.shape
    zg = to_float64(Z_goal, "Z_goal")
    if zg.ndim == 1 and zg.shape[0] == d:
        zg = np.broadcast_to(zg[None, :], (S, d))
    elif zg.shape != (S, d):
        raise ValueError(f"Z_goal must have shape {(S, d)} or {(d,)}, got {zg.shape}")
    cr = to_float64(C_real, "C_real", ndim=2)
    if cr.shape != (S, K):
        raise ValueError(f"C_real shape {cr.shape} != {(S, K)}")

    p_bar, z_bar = zp.mean(axis=1, keepdims=True), zr.mean(axis=1, keepdims=True)
    modes = {"P": zp, "C": zp - p_bar + z_bar, "S": zr - z_bar + p_bar, "E": zr}
    k_eff = min(max(1, int(top_k)), K)

    sp_by_m: dict[str, np.ndarray] = {}
    el_by_m: dict[str, np.ndarray] = {}
    out: dict[str, Any] = {}
    ci_95: dict[str, Any] = {}
    for m_name, M in modes.items():
        costs = np.sum((M - zg[:, None, :]) ** 2, axis=-1)
        sp_s = np.array([_spearman_1d(costs[s], cr[s]) for s in range(S)], dtype=np.float64)
        el_s = np.array(
            [
                float(np.mean(cr[s, np.argsort(costs[s], kind="mergesort")[:k_eff]]))
                for s in range(S)
            ],
            dtype=np.float64,
        )
        sp_by_m[m_name], el_by_m[m_name] = sp_s, el_s
        out[f"spearman_{m_name}"] = _nanmean(sp_s)
        out[f"defined_pair_fraction_{m_name}"] = float(np.mean(np.isfinite(sp_s)))
        out[f"elite_cost_{m_name}"] = float(np.mean(el_s))
        if (ci := cluster_mean_ci(sp_s, n_boot, seed)) is not None:
            ci_95[f"spearman_{m_name}"] = ci
        if (ci := cluster_mean_ci(el_s, n_boot, seed)) is not None:
            ci_95[f"elite_cost_{m_name}"] = ci

    sc_sp_s = sp_by_m["S"] - sp_by_m["C"]
    sc_el_s = el_by_m["S"] - el_by_m["C"]
    ep_sp_s = sp_by_m["E"] - sp_by_m["P"]
    out["s_minus_c_spearman"] = _nanmean(sc_sp_s)
    out["s_minus_c_elite_cost"] = float(np.mean(sc_el_s))
    out["e_minus_p_spearman"] = _nanmean(ep_sp_s)
    for key, arr in (
        ("s_minus_c_spearman", sc_sp_s),
        ("s_minus_c_elite_cost", sc_el_s),
        ("e_minus_p_spearman", ep_sp_s),
    ):
        if (ci := cluster_mean_ci(arr, n_boot, seed)) is not None:
            ci_95[key] = ci

    mse_tot_s = np.mean(np.sum((zp - zr) ** 2, axis=-1), axis=1)
    mse_cen_s = np.sum((p_bar[:, 0, :] - z_bar[:, 0, :]) ** 2, axis=-1)
    center_share = float(np.mean(mse_cen_s / (mse_tot_s + EPS)))
    flags: list[Flag] = []
    sc_ci = ci_95.get("s_minus_c_spearman")
    if (
        center_share > 0.5
        and np.isfinite(out["s_minus_c_spearman"])
        and out["s_minus_c_spearman"] > 0.05
        and (sc_ci is None or sc_ci[0] > 0.0)
    ):
        flags.append(
            Flag(
                "MSE_DECISION_INVERSION",
                "error",
                f"center_mse_share={center_share:.2f} > 0.5 yet "
                f"S-C Spearman={out['s_minus_c_spearman']:.3f} > 0.",
            )
        )
    if (
        np.isfinite(out["spearman_E"])
        and out["spearman_E"] < 0.2
        and out["defined_pair_fraction_E"] >= 0.5
    ):
        flags.append(
            Flag("ENCODER_METRIC_FAILURE", "error", f"spearman_E={out['spearman_E']:.3f} < 0.2.")
        )

    out["ci_95"] = ci_95
    out["flags"] = flags
    out["caveats"] = [
        "Oracle mode S imports candidate-wise true responses while C imports one pool-mean vector; "
        "oracle information budgets differ."
    ]
    return out


def plan_real_spearman(
    C_lat: Any | None = None,
    C_real: Any | None = None,
    *,
    stages: dict[str, tuple[Any, Any]] | None = None,
    tie_threshold: float = 0.5,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Single- or multi-stage Spearman, Kendall tau_a, and soft-margin concordance rate p."""
    if stages is None:
        if C_lat is None or C_real is None:
            raise ValueError("Provide either (C_lat, C_real) or stages={name: (C_lat, C_real)}")
        stage_map = {"default": (C_lat, C_real)}
    else:
        stage_map = stages

    stage_out: dict[str, Any] = {}
    ci_95: dict[str, Any] = {}
    flags: list[Flag] = []
    for name, (cl_in, cr_in) in stage_map.items():
        cl = to_float64(cl_in, f"{name}.C_lat", ndim=2)
        cr = to_float64(cr_in, f"{name}.C_real", ndim=2)
        if cl.shape != cr.shape or cl.shape[1] < 2:
            raise ValueError(
                f"Stage {name!r}: C_lat {cl.shape} and C_real {cr.shape} must match with N >= 2"
            )
        S, N = cl.shape
        ii, jj = np.triu_indices(N, k=1)
        rho_s = np.empty(S, dtype=np.float64)
        tau_s = np.empty(S, dtype=np.float64)
        q_s = np.empty(S, dtype=np.float64)
        p_s = np.empty(S, dtype=np.float64)
        for s in range(S):
            cls, crs = cl[s], cr[s]
            rho_s[s] = _spearman_1d(cls, crs)
            dr, dl = crs[jj] - crs[ii], cls[jj] - cls[ii]
            tau_s[s] = float(np.mean(np.sign(dr) * np.sign(dl)))
            dist = dr != 0.0
            q_s[s] = float(np.mean(dist))
            if np.any(dist):
                kappa = float(np.dot(cls, crs) / (np.dot(crs, crs) + EPS))
                eta = np.abs(cls - kappa * crs)
                p_s[s] = float(np.mean(kappa * np.abs(dr[dist]) > (eta[ii[dist]] + eta[jj[dist]])))
            else:
                p_s[s] = float("nan")

        def_frac = float(np.mean(np.isfinite(rho_s)))
        q_mean = float(np.mean(q_s))
        stage_out[name] = {
            "spearman": _nanmean(rho_s),
            "kendall_tau_a": float(np.mean(tau_s)),
            "soft_margin_rate": _nanmean(p_s),
            "distinct_pair_frac_q": q_mean,
            "defined_pair_fraction": def_frac,
            "per_start": {
                "kendall_tau_a": tau_s,
                "distinct_pair_frac_q": q_s,
                "soft_margin_rate": p_s,
            },
        }
        for k, arr in (("spearman", rho_s), ("kendall_tau_a", tau_s), ("soft_margin_rate", p_s)):
            if (ci := cluster_mean_ci(arr, n_boot, seed)) is not None:
                ci_95[f"{name}.{k}"] = ci
        if def_frac < 0.8 or q_mean < tie_threshold:
            flags.append(
                Flag(
                    "TIE_DOMINATED_REAL_COSTS",
                    "warning",
                    f"[{name}] defined_pair_fraction={def_frac:.2f}, "
                    f"q={q_mean:.2f} < {tie_threshold}.",
                )
            )

    if "random" in stage_out and "elite" in stage_out:
        r_sp, e_sp = stage_out["random"]["spearman"], stage_out["elite"]["spearman"]
        if np.isfinite(r_sp) and np.isfinite(e_sp) and r_sp >= 0.3 and e_sp < 0.1:
            flags.append(
                Flag(
                    "ELITE_SATURATION",
                    "warning",
                    f"spearman random={r_sp:.3f} >= 0.3, elite={e_sp:.3f} < 0.1.",
                )
            )

    return {
        "stages": stage_out,
        "ci_95": ci_95,
        "flags": flags,
        "caveats": [
            "Soft-margin bound guarantees tau_a >= q * (2*p - 1); "
            "tie-dominated real costs depress q."
        ],
    }


def action_nuisance_ratio(
    dZ_clean: Any, dZ_noisy: Any, *, n_boot: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """Compare action transition spread D_act against nuisance perturbation drift D_nuis."""
    dc = to_float64(dZ_clean, "dZ_clean", ndim=3)
    dn = to_float64(dZ_noisy, "dZ_noisy")
    if dn.ndim == 3:
        dn = dn[:, None, :, :]
    if (
        dn.ndim != 4
        or dc.shape[1] < 2
        or dn.shape[0] != dc.shape[0]
        or dn.shape[2:] != dc.shape[1:]
    ):
        raise ValueError(f"dZ_clean {dc.shape} and dZ_noisy {dn.shape} incompatible (need M >= 2)")
    S, R, M, _ = dn.shape
    ii, jj = np.triu_indices(M, k=1)

    d_act_s = np.empty(S, dtype=np.float64)
    d_nuis_s = np.empty(S, dtype=np.float64)
    q_an_s = np.empty(S, dtype=np.float64)
    c_rho_s = np.empty(S, dtype=np.float64)
    c_top1_s = np.empty(S, dtype=np.float64)
    flip_s = np.empty(S, dtype=np.float64)

    for s in range(S):
        clean_pd = np.linalg.norm(dc[s, ii] - dc[s, jj], axis=-1)
        d_act = float(np.mean(clean_pd))
        d_act_s[s] = d_act
        top1_c = int(np.argmax(np.linalg.norm(dc[s], axis=-1)))
        dn_r, q_r, rho_r, top_r, fl_r = [], [], [], [], []
        for r in range(R):
            d_n = float(np.mean(np.linalg.norm(dn[s, r] - dc[s], axis=-1)))
            noisy_pd = np.linalg.norm(dn[s, r, ii] - dn[s, r, jj], axis=-1)
            t1 = float(int(np.argmax(np.linalg.norm(dn[s, r], axis=-1))) == top1_c)
            dn_r.append(d_n)
            q_r.append(d_act / (d_n + EPS))
            rho_r.append(_spearman_1d(clean_pd, noisy_pd))
            top_r.append(t1)
            fl_r.append(float((d_n / (d_act + EPS) > 0.5) and (t1 == 0.0)))
        d_nuis_s[s] = float(np.mean(dn_r))
        q_an_s[s] = float(np.mean(q_r))
        c_rho_s[s] = _nanmean(np.asarray(rho_r, dtype=np.float64))
        c_top1_s[s] = float(np.mean(top_r))
        flip_s[s] = float(np.mean(fl_r))

    q_mean, t1_mean = float(np.mean(q_an_s)), float(np.mean(c_top1_s))
    flags = (
        [
            Flag(
                "NUISANCE_DOMINATED_DYNAMICS",
                "error",
                f"q_a_n={q_mean:.2f} (< 2.0) or c_top1={t1_mean:.2f} (< 0.7).",
            )
        ]
        if (q_mean < 2.0 or t1_mean < 0.7)
        else []
    )
    ci_95 = {
        k: v
        for k, arr in (("q_a_n", q_an_s), ("c_rho", c_rho_s), ("c_top1", c_top1_s))
        if (v := cluster_mean_ci(arr, n_boot, seed)) is not None
    }
    return {
        "d_act": float(np.mean(d_act_s)),
        "d_nuis": float(np.mean(d_nuis_s)),
        "q_a_n": q_mean,
        "c_rho": _nanmean(c_rho_s),
        "c_top1": t1_mean,
        "nuisance_flip_rate": float(np.mean(flip_s)),
        "ci_95": ci_95,
        "flags": flags,
        "caveats": ["Action/nuisance ratio depends on the perturbation magnitude in dZ_noisy."],
        "per_start": {"d_act": d_act_s, "d_nuis": d_nuis_s, "nuisance_flip": flip_s},
    }


def audit_branches(
    *,
    Z_pred_branches: Any | None = None,
    Z_real_branches: Any | None = None,
    Z_goal: Any | None = None,
    C_real: Any | None = None,
    C_lat: Any | None = None,
    stages: dict[str, tuple[Any, Any]] | None = None,
    dZ_clean: Any | None = None,
    dZ_noisy: Any | None = None,
    top_k: int = 30,
    n_boot: int = 1000,
    seed: int = 0,
) -> AuditReport:
    """Unified Tier B pure-array counterfactual & decision-alignment audit."""
    report = AuditReport()
    ran_any = False

    if Z_pred_branches is not None and Z_real_branches is not None:
        ran_any = True
        bd = branch_decompose(Z_pred_branches, Z_real_branches, n_boot=n_boot, seed=seed)
        report.flags.extend(bd.pop("flags"))
        report.caveats.extend(bd.pop("caveats"))
        for k, v in bd.pop("ci_95").items():
            report.ci_95[f"branch.{k}"] = v
        report.curves["branch"] = bd.pop("per_start")
        report.counterfactual["branch_decompose"] = bd

        if Z_goal is not None and C_real is not None:
            pcse = pcse_oracle_audit(
                Z_pred_branches,
                Z_real_branches,
                Z_goal,
                C_real,
                top_k=top_k,
                n_boot=n_boot,
                seed=seed,
            )
            report.flags.extend(pcse.pop("flags"))
            report.caveats.extend(pcse.pop("caveats"))
            for k, v in pcse.pop("ci_95").items():
                report.ci_95[f"pcse.{k}"] = v
            report.counterfactual["pcse_oracle"] = pcse

    if stages is not None or (C_lat is not None and C_real is not None):
        ran_any = True
        prs = plan_real_spearman(C_lat, C_real, stages=stages, n_boot=n_boot, seed=seed)
        report.flags.extend(prs.pop("flags"))
        report.caveats.extend(prs.pop("caveats"))
        for k, v in prs.pop("ci_95").items():
            report.ci_95[f"plan_real.{k}"] = v
        clean_stages: dict[str, Any] = {}
        for st_name, st_val in prs["stages"].items():
            st_copy = dict(st_val)
            st_copy.pop("per_start", None)
            clean_stages[st_name] = st_copy
        report.counterfactual["plan_real_spearman"] = clean_stages

    if dZ_clean is not None and dZ_noisy is not None:
        ran_any = True
        anr = action_nuisance_ratio(dZ_clean, dZ_noisy, n_boot=n_boot, seed=seed)
        report.flags.extend(anr.pop("flags"))
        report.caveats.extend(anr.pop("caveats"))
        for k, v in anr.pop("ci_95").items():
            report.ci_95[f"nuisance.{k}"] = v
        report.curves["nuisance"] = anr.pop("per_start")
        report.counterfactual["action_nuisance"] = anr

    if not ran_any:
        raise ValueError("audit_branches requires at least one valid Tier B input group")
    return report
