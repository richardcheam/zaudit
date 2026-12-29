"""Minimal CLI for auditing cached `.npz` embedding or rollout dumps."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .audit import AuditReport
from .counterfactual import audit_branches
from .geometry import audit_embeddings
from .rollout import audit_rollout
from .viz import plot_audit


def _audit_npz(
    path: Path,
    n_boot: int = 200,
    seed: int = 0,
    surprise_scale: str = "std",
    tau_wake: float = 2.0,
    tau_switch: float = 4.0,
    persistence: int = 3,
) -> AuditReport:
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        tier_b_keys = {"Z_pred_branches", "Z_real_branches", "C_lat", "dZ_clean"}
        if keys & tier_b_keys:
            bkw = {
                k: data[k]
                for k in (
                    "Z_pred_branches",
                    "Z_real_branches",
                    "Z_goal",
                    "C_real",
                    "C_lat",
                    "dZ_clean",
                    "dZ_noisy",
                )
                if k in keys
            }
            return audit_branches(n_boot=n_boot, seed=seed, **bkw)
        if "Z" in keys and data["Z"].ndim == 3:
            kw = {
                k: data[k]
                for k in (
                    "H",
                    "A",
                    "Z_pred_1step",
                    "Z_pred_action_swap",
                    "Z_pred_base",
                    "surprise_scores",
                    "regime_labels",
                    "calib_episodes",
                    "valid_mask",
                )
                if k in keys
            }
            return audit_rollout(
                data["Z"],
                data["Z_pred"] if "Z_pred" in keys else None,
                tau_wake=tau_wake,
                tau_switch=tau_switch,
                persistence=persistence,
                surprise_scale=surprise_scale,  # type: ignore[arg-type]
                n_boot=n_boot,
                seed=seed,
                **kw,
            )
        if "H" in keys and data["H"].ndim == 2:
            return audit_embeddings(data["H"], data["Z"] if "Z" in keys else None, seed=seed)
        if "Z" in keys and data["Z"].ndim == 2:
            return audit_embeddings(data["Z"], seed=seed)
        raise ValueError(
            f"{path} must contain 3D 'Z' [E,T,d] or 2D 'H'/'Z' [N,d]; found {sorted(keys)}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="zaudit", description="Audit cached .npz embeddings or rollouts."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit", help="Audit a cached .npz dump.")
    p.add_argument("path", type=Path, help="Path to primary .npz file.")
    p.add_argument(
        "--compare", type=Path, default=None, help="Optional second .npz to overlay in plots."
    )
    p.add_argument("--json", type=Path, default=None, help="Optional output JSON report path.")
    p.add_argument(
        "--plot", type=Path, default=None, help="Optional output PNG path (requires zaudit[viz])."
    )
    p.add_argument("--n-boot", type=int, default=200, help="Bootstrap draws for rollout drift CIs.")
    p.add_argument(
        "--surprise-scale",
        choices=("std", "mad", "quantile"),
        default="std",
        help="Surprise calibration scale ('std', 'mad', or 'quantile').",
    )
    p.add_argument("--tau-wake", type=float, default=2.0, help="Nominal FPR wake threshold.")
    p.add_argument("--tau-switch", type=float, default=4.0, help="Switch detection threshold.")
    p.add_argument("--persistence", type=int, default=3, help="Consecutive steps above tau-switch.")
    p.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    kw = {
        "n_boot": args.n_boot,
        "seed": args.seed,
        "surprise_scale": args.surprise_scale,
        "tau_wake": args.tau_wake,
        "tau_switch": args.tau_switch,
        "persistence": args.persistence,
    }
    report = _audit_npz(args.path, **kw)
    print(report.to_markdown())
    if args.json is not None:
        report.to_json(args.json)
    if args.plot is not None:
        comp = _audit_npz(args.compare, **kw) if args.compare else None
        labels = (
            (args.path.stem, args.compare.stem) if args.compare else (args.path.stem, "Compare")
        )
        plot_audit(report, compare=comp, labels=labels, save_path=args.plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
