"""Bench 3: Action-conditioned LeWM PushT rollout calibration (quentinll/lewm-pusht)."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
from _lewm_loader import get_device, load_quentinll_lewm, stream_pusht_episodes

from zaudit import AuditReport, audit_rollout


@torch.no_grad()
def _rollout_lewm(
    model: Any,
    Z: np.ndarray,
    A: np.ndarray,
    device: torch.device,
    horizon: int,
    shuffle_actions: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open-loop rollout (H steps), teacher-forced 1-step, and action-swapped 1-step."""
    E, T, d = Z.shape
    H_len = min(horizon, T - 1)
    A_use = A.copy()
    if shuffle_actions:
        rng = np.random.default_rng(seed)
        A_use = A_use[rng.permutation(E)]

    z_t = torch.from_numpy(Z).to(device)
    a_t = torch.from_numpy(A_use).to(device)
    a_swap = torch.roll(a_t, shifts=max(1, E // 2), dims=0)

    # Open-loop rollout warm-started on full 3-frame history Z[:, :3] -> predicts Z[:, 3 : 3+H_len]
    t0 = model.history - 1  # index 2
    H_len = min(horizon, T - 1 - t0)
    hist = [z_t[:, i, :] for i in range(model.history)]
    preds = []
    for h in range(H_len):
        z_in = torch.stack(hist[-model.history :], dim=1)
        a_in = a_t[:, h : h + model.history, :]
        z_next = model.predict_next(z_in, a_in)
        preds.append(z_next.cpu().numpy())
        hist.append(z_next)
    Z_pred = np.stack(preds, axis=1)

    # Teacher-forced 1-step and action-swapped 1-step on steps t = t0 .. T-2
    tf_preds, sw_preds = [], []
    for t in range(t0, T - 1):
        z_in = z_t[:, t + 1 - model.history : t + 1, :]
        a_in = a_t[:, t + 1 - model.history : t + 1, :]
        a_sw_in = a_swap[:, t + 1 - model.history : t + 1, :]
        tf_preds.append(model.predict_next(z_in, a_in).cpu().numpy())
        sw_preds.append(model.predict_next(z_in, a_sw_in).cpu().numpy())
    Z_1step = np.stack(tf_preds, axis=1)
    Z_swap = np.stack(sw_preds, axis=1)
    return Z_pred, Z_1step, Z_swap


def run_bench_lewm_pusht(
    n_episodes: int = 32, max_macro_steps: int = 12, horizon: int = 8
) -> dict[str, Any]:
    device = get_device()
    frames, actions = stream_pusht_episodes(
        n_episodes=n_episodes, frameskip=5, max_macro_steps=max_macro_steps
    )
    E, T = frames.shape[:2]
    ds_desc = f"lerobot/pusht_image (E={E}, T={T}, H={horizon}, fs=5)"
    model, sha = load_quentinll_lewm(device)

    # Encode all E*T frames
    flat = frames.reshape(E * T, *frames.shape[2:])
    hs, zs = [], []
    with torch.no_grad():
        for i in range(0, len(flat), 64):
            h_b, z_b = model.encode(torch.from_numpy(flat[i : i + 64]).to(device))
            hs.append(h_b.cpu().numpy())
            zs.append(z_b.cpu().numpy())
    H = np.concatenate(hs, axis=0).reshape(E, T, -1)
    Z = np.concatenate(zs, axis=0).reshape(E, T, -1)

    t0 = model.history - 1
    Z_eval, H_eval, A_eval = Z[:, t0:, :], H[:, t0:, :], actions[:, t0:, :]

    # 1. Clean official quentinll/lewm-pusht rollout
    Z_pred, Z_1step, Z_swap = _rollout_lewm(model, Z, actions, device, horizon=horizon)
    # 2. Degraded action-shuffled rollout (simulating mismatched / action-blind control)
    Z_pred_deg, Z_1step_deg, _ = _rollout_lewm(
        model, Z, actions, device, horizon=horizon, shuffle_actions=True, seed=0
    )

    rep_clean = audit_rollout(
        Z_eval,
        Z_pred,
        H=H_eval,
        A=A_eval,
        Z_pred_1step=Z_1step,
        Z_pred_action_swap=Z_swap,
        Z_pred_base=Z_pred_deg,
        n_boot=500,
        seed=0,
    )
    rep_deg = audit_rollout(
        Z_eval,
        Z_pred_deg,
        H=H_eval,
        A=A_eval,
        Z_pred_1step=Z_1step_deg,
        Z_pred_base=Z_pred,
        n_boot=500,
        seed=0,
    )
    return {
        "lewm_pusht_clean": {
            "hf_id": "quentinll/lewm-pusht (official 18M, clean)",
            "rev": sha,
            "dataset": ds_desc,
            "report": rep_clean,
        },
        "lewm_pusht_action_shuffled": {
            "hf_id": "quentinll/lewm-pusht (action-shuffled degradation)",
            "rev": sha,
            "dataset": ds_desc,
            "report": rep_deg,
        },
    }


def _print_summary(res: dict[str, dict[str, Any]]) -> None:
    for name, item in res.items():
        rep: AuditReport = item["report"]
        gZ, r = rep.geometry["Z"], rep.rollout
        flags = [(f.severity, f.code) for f in rep.flags]
        print(
            f"{name:28s} rev={item['rev']} erank_Z={gZ['erank']:.1f} "
            f"F_tr={rep.geometry['F_tr']:.3f} "
            f"drift={r['drift_mean']:.3f} r_disc={r['r_disc_median']:.1f} "
            f"r_act={r.get('r_act_median', float('nan')):.2f} "
            f"idm_r={r.get('r2_idm_real', float('nan')):.2f} "
            f"idm_p={r.get('r2_idm_pred', float('nan')):.2f} "
            f"win={r.get('episode_win_rate', float('nan')):.2f} flags={flags}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=32)
    args = parser.parse_args()
    _print_summary(run_bench_lewm_pusht(n_episodes=args.n_episodes))
