"""Bench 2: Ground-truth JEPA geometry audit on DavidSunok/SADL checkpoints (H and Z)."""

from __future__ import annotations

import argparse
from typing import Any

from _lewm_loader import (
    batch_encode_vit,
    get_device,
    load_sadl_encoder_projector,
    stream_pusht_episodes,
)

from zaudit import AuditReport, audit_rollout


def run_bench_sadl_jepa(n_episodes: int = 32, max_macro_steps: int = 12) -> dict[str, Any]:
    device = get_device()
    frames, _ = stream_pusht_episodes(
        n_episodes=n_episodes, frameskip=5, max_macro_steps=max_macro_steps
    )
    E, T = frames.shape[:2]
    flat_imgs = frames.reshape(-1, *frames.shape[2:])  # [E*T, 3, 224, 224]
    ds_desc = f"lerobot/pusht_image (E={E}, T={T}, N={len(flat_imgs)})"
    results: dict[str, dict[str, Any]] = {}

    # 1. Healthy +SADL LeWM PushT checkpoint (episode-aware cross-episode kNN)
    enc_l, proj_l, sha = load_sadl_encoder_projector(
        "checkpoints/lewm/single_task/seed3072/pusht/weights_epoch_1.pt", device
    )
    H_l, Z_l = batch_encode_vit(enc_l, proj_l, flat_imgs, device)
    assert Z_l is not None
    results["sadl_lewm_pusht"] = {
        "hf_id": "DavidSunok/SADL (lewm/single_task/seed3072/pusht)",
        "rev": sha,
        "dataset": ds_desc,
        "report": audit_rollout(Z_l.reshape(E, T, -1), H=H_l.reshape(E, T, -1), n_boot=0, seed=0),
    }

    # 2. Healthy +SADL INTACT PushT checkpoint
    enc_i, proj_i, _ = load_sadl_encoder_projector(
        "checkpoints/intact/single_task/seed3072/pusht/weights_epoch_1.pt", device
    )
    H_i, Z_i = batch_encode_vit(enc_i, proj_i, flat_imgs, device)
    assert Z_i is not None
    results["sadl_intact_pusht"] = {
        "hf_id": "DavidSunok/SADL (intact/single_task/seed3072/pusht)",
        "rev": sha,
        "dataset": ds_desc,
        "report": audit_rollout(Z_i.reshape(E, T, -1), H=H_i.reshape(E, T, -1), n_boot=0, seed=0),
    }

    # 3. Controlled BN-projector shared-mean collapse on real SADL backbone H
    H_col = 100.0 + 0.05 * (H_l - H_l.mean(axis=0))
    Z_bn = (H_col - H_col.mean(axis=0)) / (H_col.std(axis=0) + 1e-12)
    results["sadl_bn_collapse_probe"] = {
        "hf_id": "DavidSunok/SADL (controlled BN shared-mean collapse)",
        "rev": sha,
        "dataset": ds_desc,
        "report": audit_rollout(
            Z_bn.reshape(E, T, -1), H=H_col.reshape(E, T, -1), n_boot=0, seed=0
        ),
    }

    return results


def _print_summary(res: dict[str, dict[str, Any]]) -> None:
    for name, item in res.items():
        rep: AuditReport = item["report"]
        gH, gZ = rep.geometry["H"], rep.geometry["Z"]
        flags = [(f.severity, f.code) for f in rep.flags]
        print(
            f"{name:26s} rev={item['rev']} f_H={gH['f_U']:.3f} F_exc_H={gH['F_exc']:.3f} "
            f"erank_H={gH['erank']:.1f} erank_Z={gZ['erank']:.1f} "
            f"F_tr={rep.geometry['F_tr']:.3f} flags={flags}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=32)
    args = parser.parse_args()
    _print_summary(run_bench_sadl_jepa(n_episodes=args.n_episodes))
