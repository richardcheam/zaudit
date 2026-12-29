"""Optional publication-clean Checkpoint X-Ray plotting (requires `zaudit[viz]`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .audit import AuditReport

PALETTE = {
    "primary": "#4C72B0",
    "compare": "#C44E52",
    "secondary": "#DD8452",
    "accent": "#55A868",
    "muted": "#7A7A7A",
}


def _primary_space(report: AuditReport) -> str:
    return "Z" if "Z" in report.geometry else "H"


def _guard_badges(report: AuditReport) -> str:
    badges: list[str] = []
    for sp in ("H", "Z"):
        g = report.geometry.get(sp)
        if not isinstance(g, dict):
            continue
        if g.get("numerical_floor"):
            badges.append(f"{sp}:numerical_floor")
        if g.get("sliced"):
            badges.append(f"{sp}:sliced")
        if g.get("gaussianity_informational_only"):
            badges.append(f"{sp}:informational_only")
    return " | ".join(badges)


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
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=150)
        ax_spec, ax_geo, ax_drift, ax_surp = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=150)
        ax_spec, ax_geo = axes.ravel()
        ax_drift = ax_surp = None

    # Panel 1: Log-log eigenspectrum + alpha_req + erank/PR/NESum
    sp_a = _primary_space(report)
    for sp, ls in (("H", "--"), ("Z", "-")):
        ev = report.curves.get(f"eigvals_{sp}")
        if ev is not None:
            pos = np.asarray(ev)
            pos = pos[pos > 1e-12]
            if pos.size:
                ax_spec.loglog(
                    np.arange(1, pos.size + 1),
                    pos,
                    linestyle=ls,
                    color=PALETTE["primary"],
                    lw=1.8,
                    label=f"{lbl_a} ({sp})",
                )
    if compare is not None:
        for sp, ls in (("H", "--"), ("Z", "-")):
            ev = compare.curves.get(f"eigvals_{sp}")
            if ev is not None:
                pos = np.asarray(ev)
                pos = pos[pos > 1e-12]
                if pos.size:
                    ax_spec.loglog(
                        np.arange(1, pos.size + 1),
                        pos,
                        linestyle=ls,
                        color=PALETTE["compare"],
                        lw=1.8,
                        label=f"{lbl_b} ({sp})",
                    )
    ga = report.geometry[sp_a]
    sub1 = (
        f"erank={ga['erank']:.1f}  PR={ga['pr']:.1f}  "
        f"NESum={ga['nesum']:.1f}  α_req={ga['alpha_req']:.2f}"
    )
    badges = _guard_badges(report)
    ax_spec.set_title(f"Eigenspectrum\n{sub1}" + (f"\n[{badges}]" if badges else ""), fontsize=9)
    ax_spec.set_xlabel("Rank index i")
    ax_spec.set_ylabel("Eigenvalue λ_i")
    ax_spec.grid(alpha=0.25)
    ax_spec.legend(fontsize=8)

    # Panel 2: Norm distribution + TwoNN vs erank + hubness & dead features
    norms_a = np.asarray(report.curves.get("norms", []))
    if norms_a.size:
        ax_geo.hist(
            norms_a, bins=30, alpha=0.55, density=True, color=PALETTE["primary"], label=lbl_a
        )
    if compare is not None:
        norms_b = np.asarray(compare.curves.get("norms", []))
        if norms_b.size:
            ax_geo.hist(
                norms_b, bins=30, alpha=0.45, density=True, color=PALETTE["compare"], label=lbl_b
            )
    pa = report.profile[sp_a]
    sub2 = (
        f"TwoNN/erank={ga['two_nn_to_erank']:.2f}  hub_skew={ga['hubness_skew']:.2f}  "
        f"dead={pa['dead_feature_fraction']:.1%}"
    )
    ax_geo.set_title(f"Norms, Hubness & Intrinsic Dim\n{sub2}", fontsize=9)
    ax_geo.set_xlabel("||u||_2")
    ax_geo.set_ylabel("Density")
    ax_geo.grid(alpha=0.25)
    ax_geo.legend(fontsize=8)

    # Panel 3: Persistence-normalized drift(h) + 95% CI ribbon + Ridge IDM R^2
    if ax_drift is not None:
        for rep, col, lbl in (
            (report, PALETTE["primary"], lbl_a),
            (compare, PALETTE["compare"], lbl_b),
        ):
            if rep is None or "drift_by_h" not in rep.curves:
                continue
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
        ax_drift.axhline(
            1.0, color=PALETTE["muted"], ls="--", lw=1.2, label="Copy baseline (1.0)"
        )
        r_a = report.rollout
        idm_txt = ""
        if "r2_idm_real" in r_a and "r2_idm_pred" in r_a:
            idm_txt = f"IDM R² real={r_a['r2_idm_real']:.2f} vs pred={r_a['r2_idm_pred']:.2f}"
        ax_drift.set_title(f"Rollout Drift(h)\n{idm_txt}", fontsize=9)
        ax_drift.set_xlabel("Horizon h")
        ax_drift.set_ylabel("Normalized drift(h)")
        ax_drift.grid(alpha=0.25)
        ax_drift.legend(fontsize=8)

    # Panel 4: Surprise calibration (nominal vs shifted densities or s_t trace)
    if ax_surp is not None:
        s_nom = np.asarray(report.curves.get("surprise_nominal", []))
        s_shf = np.asarray(report.curves.get("surprise_shifted", []))
        if s_nom.size and s_shf.size:
            ax_surp.hist(
                s_nom, bins=30, alpha=0.55, density=True, color=PALETTE["primary"], label="Nominal"
            )
            ax_surp.hist(
                s_shf, bins=30, alpha=0.55, density=True, color=PALETTE["compare"], label="Shifted"
            )
            ax_surp.axvline(
                report.rollout.get("tau_wake", 2.0),
                color=PALETTE["secondary"],
                ls="--",
                lw=1.3,
                label="τ_wake",
            )
            ax_surp.axvline(
                report.rollout.get("tau_switch", 4.0),
                color=PALETTE["compare"],
                ls=":",
                lw=1.5,
                label="τ_switch",
            )
            ax_surp.set_xlabel("Standardized surprise s_t")
            ax_surp.set_ylabel("Density")
        else:
            for rep, col, lbl in (
                (report, PALETTE["primary"], lbl_a),
                (compare, PALETTE["compare"], lbl_b),
            ):
                if rep is None or "s_t_example" not in rep.curves:
                    continue
                st = np.asarray(rep.curves["s_t_example"])
                ax_surp.plot(np.arange(st.size), st, color=col, lw=1.6, label=lbl)
            ax_surp.axhline(
                report.rollout.get("tau_wake", 2.0),
                color=PALETTE["secondary"],
                ls="--",
                lw=1.2,
                label="τ_wake",
            )
            ax_surp.axhline(
                report.rollout.get("tau_switch", 4.0),
                color=PALETTE["compare"],
                ls=":",
                lw=1.4,
                label="τ_switch",
            )
            ax_surp.set_xlabel("Timestep t")
            ax_surp.set_ylabel("Standardized surprise s_t")

        r_disc = report.rollout.get("r_disc_exceedance", float("nan"))
        fpr = report.rollout.get("nominal_fpr_wake", float("nan"))
        ax_surp.set_title(
            f"Surprise Calibration\nr_disc_exc={r_disc:.2f}  nominal_FPR={fpr:.2f}", fontsize=9
        )
        ax_surp.grid(alpha=0.25)
        ax_surp.legend(fontsize=8)

    fig.suptitle("zaudit Checkpoint X-Ray", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
