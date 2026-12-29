"""Bench 1: Static frontier vision encoders (DINOv2-Small, CLIP-ViT-B/32, optional DINOv3)."""

from __future__ import annotations

import argparse
import os
from typing import Any

import numpy as np
import torch
from _lewm_loader import get_device
from datasets import load_dataset
from huggingface_hub import HfApi
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from zaudit import AuditReport, audit_embeddings


def stream_real_images(n_samples: int = 1024) -> tuple[list[Image.Image], str]:
    """Stream N real RGB validation images (no full dataset download)."""
    for ds_id, cfg, split, col in (
        ("frgfm/imagenette", "320px", "validation", "image"),
        ("uoft-cs/cifar10", None, "test", "img"),
    ):
        try:
            ds = (
                load_dataset(ds_id, cfg, split=split, streaming=True)
                if cfg
                else load_dataset(ds_id, split=split, streaming=True)
            )
            imgs: list[Image.Image] = []
            for row in ds:
                imgs.append(row[col].convert("RGB"))
                if len(imgs) >= n_samples:
                    break
            if len(imgs) >= n_samples:
                return imgs, f"{ds_id} ({split}, N={len(imgs)})"
        except Exception:
            continue
    raise RuntimeError("Could not stream real RGB images from Hugging Face")


@torch.no_grad()
def _extract_dinov2(
    model_id: str, imgs: list[Image.Image], device: torch.device, bs: int = 64
) -> tuple[np.ndarray, str]:
    sha = HfApi().repo_info(model_id).sha[:12]
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval().to(device)
    chunks = []
    for i in range(0, len(imgs), bs):
        inp = proc(images=imgs[i : i + bs], return_tensors="pt").to(device)
        out = model(**inp).last_hidden_state[:, 0, :]
        chunks.append(out.cpu().numpy())
    return np.concatenate(chunks, axis=0), sha


@torch.no_grad()
def _extract_clip(
    model_id: str, imgs: list[Image.Image], device: torch.device, bs: int = 64
) -> tuple[np.ndarray, str]:
    sha = HfApi().repo_info(model_id).sha[:12]
    proc = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).eval().to(device)
    chunks = []
    for i in range(0, len(imgs), bs):
        inp = proc(images=imgs[i : i + bs], return_tensors="pt").to(device)
        feats = model.get_image_features(**inp)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        chunks.append(feats.cpu().numpy())
    return np.concatenate(chunks, axis=0), sha


def run_bench_static_vision(n_samples: int = 1024, include_dinov3: bool = False) -> dict[str, Any]:
    device = get_device()
    imgs, ds_desc = stream_real_images(n_samples=n_samples)
    results: dict[str, dict[str, Any]] = {}

    # 1. DINOv2-Small (clean)
    h_dino, sha_dino = _extract_dinov2("facebook/dinov2-small", imgs, device)
    rep_dino = audit_embeddings(h_dino, seed=0)
    results["dinov2_small"] = {
        "hf_id": "facebook/dinov2-small",
        "rev": sha_dino,
        "dataset": ds_desc,
        "report": rep_dino,
    }

    # 2. Controlled degraded DINOv2-Small (shared-mean offset collapse sanity check)
    h_deg = 250.0 + 0.05 * (h_dino - h_dino.mean(axis=0))
    rep_deg = audit_embeddings(h_deg, seed=0)
    results["dinov2_small_degraded_offset"] = {
        "hf_id": "facebook/dinov2-small (offset collapse)",
        "rev": sha_dino,
        "dataset": ds_desc,
        "report": rep_deg,
    }

    # 3. CLIP-ViT-B/32 (unit-norm hypersphere)
    h_clip, sha_clip = _extract_clip("openai/clip-vit-base-patch32", imgs, device)
    rep_clip = audit_embeddings(h_clip, seed=0)
    results["clip_vit_b32"] = {
        "hf_id": "openai/clip-vit-base-patch32",
        "rev": sha_clip,
        "dataset": ds_desc,
        "report": rep_clip,
    }

    # 4. Optional DINOv3-Small if requested and authorized
    if include_dinov3 and os.environ.get("HF_TOKEN"):
        try:
            h_v3, sha_v3 = _extract_dinov2("facebook/dinov3-vits16-pretrain-lvd1689m", imgs, device)
            results["dinov3_small"] = {
                "hf_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
                "rev": sha_v3,
                "dataset": ds_desc,
                "report": audit_embeddings(h_v3, seed=0),
            }
        except Exception as exc:
            results["dinov3_small"] = {"skipped": str(exc)}

    return results


def _print_summary(res: dict[str, dict[str, Any]]) -> None:
    for name, item in res.items():
        if "skipped" in item:
            print(f"{name}: SKIPPED ({item['skipped']})")
            continue
        rep: AuditReport = item["report"]
        g = rep.geometry["H"]
        p = rep.profile["H"]
        flags = [(f.severity, f.code) for f in rep.flags]
        print(
            f"{name:30s} rev={item['rev']} f_U={g['f_U']:.3f} F_exc={g['F_exc']:.3f} "
            f"erank={g['erank']:.1f} alpha={g['alpha_req']:.2f} twoNN={g['two_nn_id']:.1f} "
            f"r1/m={g['r1_to_median_dist']:.3f} hub={g['hubness_skew']:.2f} "
            f"const_n={p['is_constant_norm']} unit_n={p['is_unit_norm']} "
            f"kl_info={g['gaussianity_informational_only']} flags={flags}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--dinov3", action="store_true")
    args = parser.parse_args()
    _print_summary(run_bench_static_vision(n_samples=args.n_samples, include_dinov3=args.dinov3))
