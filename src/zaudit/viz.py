"""Optional publication-clean Checkpoint X-Ray plotting (requires `zaudit[viz]`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .audit import AuditReport

PALETTE = {"a": "#4C72B0", "b": "#C44E52", "wake": "#DD8452", "muted": "#7A7A7A"}


def _guard_badges(report: AuditReport) -> str:
    badges: list[str] = []
    for sp in ("H", "Z"):
        g = report.geometry.get(sp)
        if isinstance(g, dict):
            for key, tag in (
                ("numerical_floor", "numerical_floor"),
                ("sliced", "sliced"),
                ("gaussianity_informational_only", "informational_only"),
            ):
                if g.get(key):
                    badges.append(f"{sp}:{tag}")
    return " | ".join(badges)


def _safe_hist(ax: Any, vals: np.ndarray, *, color: str, alpha: float, label: str) -> None:
    if vals.size == 0:
        return
    if float(np.ptp(vals)) < 1e-9:
        m = float(vals[0])
        ax.hist(vals, bins=1, range=(m - 0.05, m + 0.05), alpha=alpha, color=color, label=label)
    else:
        ax.hist(vals, bins=30, alpha=alpha, density=True, color=color, label=label)


def plot_audit(
    report: AuditReport,
    compare: AuditReport | None = None,
    labels: tuple[str, str] | None = None,
    save_path: str | Path | None = None,
) -> Any:
    """Render a 2x2 Checkpoint X-Ray (or 1x2 for static geometry audits)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            'Install optional plotting support with: pip install "zaudit[viz]"'
        ) from exc

    lbl_a, lbl_b = labels if labels is not None else ("Checkpoint A", "Checkpoint B")
    has_rollout = bool(report.rollout) or (compare is not None and bool(compare.rollout))
    if has_rollout:
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6), dpi=150, constrained_layout=True)
        ax_spec, ax_geo, ax_drift, ax_surp = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=150, constrained_layout=True)
        ax_spec, ax_geo = axes.ravel()
        ax_drift = ax_surp = None

    sp_a = "Z" if "Z" in report.geometry else "H"
    ga, pa = report.geometry[sp_a], report.profile[sp_a]

    # 1. Log-log eigenspectrum + guard badges
    for rep, col, lbl in ((report, PALETTE["a"], lbl_a), (compare, PALETTE["b"], lbl_b)):
        if rep is None:
            continue
        for sp, ls in (("H", "--"), ("Z", "-")):
            ev = rep.curves.get(f"eigvals_{sp}")
            if ev is not None:
                pos = np.asarray(ev)[np.asarray(ev) > 1e-12]
                if pos.size:
                    ax_spec.loglog(
                        np.arange(1, pos.size + 1),
                        pos,
                        ls,
                        color=col,
                        lw=1.8,
                        label=f"{lbl} ({sp})",
                    )
    badges = _guard_badges(report)
    sub1 = (
        f"erank={ga['erank']:.1f}  PR={ga['pr']:.1f}  "
        f"NESum={ga['nesum']:.1f}  α={ga['alpha_req']:.2f}"
    )
    ax_spec.set_title(
        f"Eigenspectrum\n{sub1}" + (f"\n[{badges}]" if badges else ""), fontsize=9, pad=8
    )
    ax_spec.set(xlabel="Rank index i", ylabel="Eigenvalue λ_i")
    ax_spec.grid(alpha=0.25)
    ax_spec.legend(fontsize=8, framealpha=0.85, loc="best")

    # 2. Norms, hubness & TwoNN
    for rep, col, lbl, alpha in (
        (report, PALETTE["a"], lbl_a, 0.55),
        (compare, PALETTE["b"], lbl_b, 0.45),
    ):
        if rep is not None:
            _safe_hist(
                ax_geo, np.asarray(rep.curves.get("norms", [])), color=col, alpha=alpha, label=lbl
            )
    sub2 = (
        f"TwoNN/erank={ga['two_nn_to_erank']:.2f}  "
        f"r1/med={ga['r1_to_median_dist']:.2f}  dead={pa['dead_feature_fraction']:.0%}"
    )
    ax_geo.set_title(f"Norms, Hubness & Intrinsic Dim\n{sub2}", fontsize=9, pad=8)
    ax_geo.set(xlabel="||u||_2", ylabel="Density")
    ax_geo.grid(alpha=0.25)
    ax_geo.legend(fontsize=8, framealpha=0.85, loc="best")

    # 3. Rollout drift(h) + 95% CI ribbon + Ridge IDM R^2
    if ax_drift is not None:
        for rep, col, lbl in ((report, PALETTE["a"], lbl_a), (compare, PALETTE["b"], lbl_b)):
            if rep is not None and "drift_by_h" in rep.curves:
                d_h = np.asarray(rep.curves["drift_by_h"])
                hs = np.arange(1, d_h.size + 1)
                ax_drift.plot(hs, d_h, color=col, lw=2.0, label=lbl)
                if "drift_ci_lo" in rep.curves and "drift_ci_hi" in rep.curves:
                    ax_drift.fill_between(
                        hs,
                        rep.curves["drift_ci_lo"],
                        rep.curves["drift_ci_hi"],
                        color=col,
                        alpha=0.18,
                    )
        ax_drift.axhline(1.0, color=PALETTE["muted"], ls="--", lw=1.2, label="Copy baseline (1.0)")
        r_a = report.rollout
        idm = (
            f"IDM R² real={r_a['r2_idm_real']:.2f} vs pred={r_a['r2_idm_pred']:.2f}"
            if "r2_idm_real" in r_a and "r2_idm_pred" in r_a
            else ""
        )
        ax_drift.set_title(f"Rollout Drift(h)\n{idm}", fontsize=9, pad=8)
        ax_drift.set(xlabel="Horizon h", ylabel="Normalized drift(h)")
        ax_drift.grid(alpha=0.25)
        ax_drift.legend(fontsize=8, framealpha=0.85, loc="best")

    # 4. Surprise calibration
    if ax_surp is not None:
        s_nom = np.asarray(report.curves.get("surprise_nominal", []))
        s_shf = np.asarray(report.curves.get("surprise_shifted", []))
        tw, ts = report.rollout.get("tau_wake", 2.0), report.rollout.get("tau_switch", 4.0)
        if s_nom.size and s_shf.size:
            _safe_hist(ax_surp, s_nom, color=PALETTE["a"], alpha=0.55, label="Nominal")
            _safe_hist(ax_surp, s_shf, color=PALETTE["b"], alpha=0.55, label="Shifted")
            ax_surp.axvline(tw, color=PALETTE["wake"], ls="--", lw=1.3, label="τ_wake")
            ax_surp.axvline(ts, color=PALETTE["b"], ls=":", lw=1.5, label="τ_switch")
            ax_surp.set(xlabel="Standardized surprise s_t", ylabel="Density")
        else:
            for rep, col, lbl in ((report, PALETTE["a"], lbl_a), (compare, PALETTE["b"], lbl_b)):
                if rep is not None and "s_t_example" in rep.curves:
                    st = np.asarray(rep.curves["s_t_example"])
                    ax_surp.plot(np.arange(st.size), st, color=col, lw=1.6, label=lbl)
            ax_surp.axhline(tw, color=PALETTE["wake"], ls="--", lw=1.2, label="τ_wake")
            ax_surp.axhline(ts, color=PALETTE["b"], ls=":", lw=1.4, label="τ_switch")
            ax_surp.set(xlabel="Timestep t", ylabel="Standardized surprise s_t")
        r_disc = report.rollout.get("r_disc_exceedance", float("nan"))
        fpr = report.rollout.get("nominal_fpr_wake", float("nan"))
        s_badges: list[str] = []
        s_used = report.rollout.get("surprise_scale_used")
        if s_used and s_used != "std":
            s_badges.append(f"scale={s_used}")
        if report.has_flag("HEAVY_TAILED_SURPRISE_BASELINE"):
            s_badges.append("heavy-tail")
        tag = f"  [{' | '.join(s_badges)}]" if s_badges else ""
        sub4 = f"r_disc_exc={r_disc:.2f}  FPR={fpr:.2f}{tag}"
        ax_surp.set_title(f"Surprise Calibration\n{sub4}", fontsize=9, pad=8)
        ax_surp.grid(alpha=0.25)
        ax_surp.legend(fontsize=8, framealpha=0.85, loc="best")

    fig.suptitle("zaudit Checkpoint X-Ray", fontsize=12, fontweight="bold")
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
