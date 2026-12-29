"""Standalone PyTorch loader for LeWM & SADL checkpoints + streamed PushT episodes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import ViTConfig, ViTModel

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess_pil_batch(images: list[Image.Image], size: int = 224) -> torch.Tensor:
    arrs = [
        np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
        for im in images
    ]
    x = np.stack(arrs, axis=0).transpose(0, 3, 1, 2)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x)


def stream_pusht_episodes(
    n_episodes: int = 32,
    frameskip: int = 5,
    max_macro_steps: int = 12,
    img_size: int = 224,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream E PushT episodes from `lerobot/pusht_image` -> frames [E,T,3,H,W], A [E,T-1,10]."""
    ds = load_dataset("lerobot/pusht_image", split="train", streaming=True)
    need_raw = (max_macro_steps - 1) * frameskip + 1
    episodes: list[tuple[np.ndarray, np.ndarray]] = []
    cur_ep: int | None = None
    cur_imgs: list[Image.Image] = []
    cur_acts: list[list[float]] = []
    cur_states: list[list[float]] = []
    a_mean = np.array([-0.007812755182385445, 0.006860560737550259], dtype=np.float32)
    a_std = np.array([0.20824122428894043, 0.20649132132530212], dtype=np.float32)

    def _flush() -> None:
        if len(cur_imgs) >= need_raw:
            macro_imgs = [cur_imgs[t * frameskip] for t in range(max_macro_steps)]
            x_t = preprocess_pil_batch(macro_imgs, size=img_size).numpy()
            # LeWM PushT expects standardized delta actions: (action - state) / 100
            delta_a = (
                np.asarray(cur_acts, dtype=np.float32) - np.asarray(cur_states, dtype=np.float32)
            ) / 100.0
            delta_a = (delta_a - a_mean) / a_std
            macro_a = np.stack(
                [
                    delta_a[t * frameskip : (t + 1) * frameskip].reshape(-1)
                    for t in range(max_macro_steps - 1)
                ],
                axis=0,
            )
            episodes.append((x_t, macro_a))

    for row in ds:
        ep_id = int(row["episode_index"])
        if cur_ep is not None and ep_id != cur_ep:
            _flush()
            if len(episodes) >= n_episodes:
                break
            cur_imgs, cur_acts, cur_states = [], [], []
        cur_ep = ep_id
        if len(cur_imgs) < need_raw:
            cur_imgs.append(row["observation.image"])
            cur_acts.append(list(row["action"]))
            cur_states.append(list(row["observation.state"]))

    if len(episodes) < n_episodes:
        _flush()
    frames = np.stack([e[0] for e in episodes[:n_episodes]], axis=0)
    actions = np.stack([e[1] for e in episodes[:n_episodes]], axis=0)
    return frames, actions


class _BNProjector(nn.Module):
    def __init__(self, in_dim: int = 192, hidden: int = 2048, out_dim: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        y = self.net(x.reshape(-1, orig[-1]))
        return y.reshape(*orig[:-1], -1)


class _ActionEmbedder(nn.Module):
    def __init__(self, in_dim: int = 10, emb_dim: int = 192) -> None:
        super().__init__()
        self.patch_embed = nn.Conv1d(in_dim, in_dim, kernel_size=1)
        self.embed = nn.Sequential(nn.Linear(in_dim, 768), nn.SiLU(), nn.Linear(768, emb_dim))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        # a: [B, T, 10]
        x = self.patch_embed(a.transpose(1, 2)).transpose(1, 2)
        return self.embed(x)


class _AdaLNBlock(nn.Module):
    def __init__(
        self, dim: int = 192, heads: int = 16, dim_head: int = 64, mlp_dim: int = 2048
    ) -> None:
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.attn_norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp_fc1 = nn.Linear(dim, mlp_dim)
        self.mlp_fc2 = nn.Linear(mlp_dim, dim)
        self.ada_lin = nn.Linear(dim, 6 * dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_m, scale_m, gate_m, shift_f, scale_f, gate_f = self.ada_lin(F.silu(cond)).chunk(
            6, dim=-1
        )
        h = self.attn_norm(x) * (1.0 + scale_m) + shift_m
        B, T, _ = h.shape
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(B, T, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(B, T, self.heads, self.dim_head).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(B, T, self.heads * self.dim_head)
        x = x + gate_m * self.to_out(attn)
        h2 = self.mlp_norm(x) * (1.0 + scale_f) + shift_f
        x = x + gate_f * self.mlp_fc2(F.gelu(self.mlp_fc1(h2)))
        return x


class StandaloneLeWM(nn.Module):
    """Minimal pure-PyTorch LeWM loader (zero stable_worldmodel/stable_pretraining deps)."""

    def __init__(self, history: int = 3, dim: int = 192, depth: int = 6) -> None:
        super().__init__()
        cfg = ViTConfig(
            hidden_size=dim,
            num_hidden_layers=12,
            num_attention_heads=3,
            intermediate_size=768,
            patch_size=14,
            image_size=224,
        )
        self.encoder = ViTModel(cfg, add_pooling_layer=False)
        self.projector = _BNProjector(dim, 2048, dim)
        self.action_encoder = _ActionEmbedder(10, dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, history, dim))
        self.blocks = nn.ModuleList([_AdaLNBlock(dim, 16, 64, 2048) for _ in range(depth)])
        self.pred_norm = nn.LayerNorm(dim)
        self.pred_proj = _BNProjector(dim, 2048, dim)
        self.history = history

    @torch.no_grad()
    def encode(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(pixel_values=imgs).last_hidden_state[:, 0, :]
        z = self.projector(h)
        return h, z

    @torch.no_grad()
    def predict_next(self, z_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        # z_hist: [B, L, 192], a_hist: [B, L, 10] (L <= history)
        L = z_hist.shape[1]
        x = z_hist + self.pos_embedding[:, :L, :]
        cond = self.action_encoder(a_hist)
        for blk in self.blocks:
            x = blk(x, cond)
        out = self.pred_proj(self.pred_norm(x[:, -1, :]))
        return out


def _adapt_vit_sd(enc: ViTModel, raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Adapt ViT encoder state_dict across transformers v4 (encoder.layer) and v5 (layers)."""
    uses_v5 = any(k.startswith("layers.") for k in enc.state_dict())
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not k.startswith("encoder."):
            continue
        nk = k[len("encoder.") :]
        if uses_v5 and nk.startswith("encoder.layer."):
            nk = nk.replace("encoder.layer.", "layers.", 1)
            nk = nk.replace(".attention.attention.query.", ".attention.q_proj.")
            nk = nk.replace(".attention.attention.key.", ".attention.k_proj.")
            nk = nk.replace(".attention.attention.value.", ".attention.v_proj.")
            nk = nk.replace(".attention.output.dense.", ".attention.o_proj.")
            nk = nk.replace(".intermediate.dense.", ".mlp.fc1.")
            nk = nk.replace(".output.dense.", ".mlp.fc2.")
        elif (not uses_v5) and nk.startswith("layers."):
            nk = nk.replace("layers.", "encoder.layer.", 1)
            nk = nk.replace(".attention.q_proj.", ".attention.attention.query.")
            nk = nk.replace(".attention.k_proj.", ".attention.attention.key.")
            nk = nk.replace(".attention.v_proj.", ".attention.attention.value.")
            nk = nk.replace(".attention.o_proj.", ".attention.output.dense.")
            nk = nk.replace(".mlp.fc1.", ".intermediate.dense.")
            nk = nk.replace(".mlp.fc2.", ".output.dense.")
        out[nk] = v
    return out


def load_quentinll_lewm(device: torch.device) -> tuple[StandaloneLeWM, str]:
    """Load `quentinll/lewm-pusht` weights.pt into StandaloneLeWM."""
    from huggingface_hub import HfApi

    sha = HfApi().repo_info("quentinll/lewm-pusht").sha[:12]
    w_path = hf_hub_download(
        "quentinll/lewm-pusht", "weights.pt", local_dir=str(CACHE_DIR / "quentinll")
    )
    sd = torch.load(w_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    model = StandaloneLeWM(history=3, dim=192, depth=6)
    model.encoder.load_state_dict(_adapt_vit_sd(model.encoder, sd), strict=True)
    proj_sd = {k[len("projector.") :]: v for k, v in sd.items() if k.startswith("projector.")}
    model.projector.load_state_dict(proj_sd, strict=True)
    act_sd = {
        k[len("action_encoder.") :]: v for k, v in sd.items() if k.startswith("action_encoder.")
    }
    model.action_encoder.load_state_dict(act_sd, strict=True)
    pproj_sd = {k[len("pred_proj.") :]: v for k, v in sd.items() if k.startswith("pred_proj.")}
    model.pred_proj.load_state_dict(pproj_sd, strict=True)

    model.pos_embedding.data.copy_(sd["predictor.pos_embedding"])
    model.pred_norm.weight.data.copy_(sd["predictor.transformer.norm.weight"])
    model.pred_norm.bias.data.copy_(sd["predictor.transformer.norm.bias"])
    for i, blk in enumerate(model.blocks):
        p = f"predictor.transformer.layers.{i}"
        blk.attn_norm.weight.data.copy_(sd[f"{p}.attn.norm.weight"])
        blk.attn_norm.bias.data.copy_(sd[f"{p}.attn.norm.bias"])
        blk.to_qkv.weight.data.copy_(sd[f"{p}.attn.to_qkv.weight"])
        blk.to_out.weight.data.copy_(sd[f"{p}.attn.to_out.0.weight"])
        blk.to_out.bias.data.copy_(sd[f"{p}.attn.to_out.0.bias"])
        blk.mlp_norm.weight.data.copy_(sd[f"{p}.mlp.net.0.weight"])
        blk.mlp_norm.bias.data.copy_(sd[f"{p}.mlp.net.0.bias"])
        blk.mlp_fc1.weight.data.copy_(sd[f"{p}.mlp.net.1.weight"])
        blk.mlp_fc1.bias.data.copy_(sd[f"{p}.mlp.net.1.bias"])
        blk.mlp_fc2.weight.data.copy_(sd[f"{p}.mlp.net.4.weight"])
        blk.mlp_fc2.bias.data.copy_(sd[f"{p}.mlp.net.4.bias"])
        blk.ada_lin.weight.data.copy_(sd[f"{p}.adaLN_modulation.1.weight"])
        blk.ada_lin.bias.data.copy_(sd[f"{p}.adaLN_modulation.1.bias"])

    model.eval().to(device)
    return model, sha


def load_sadl_encoder_projector(
    filename: str, device: torch.device
) -> tuple[ViTModel, _BNProjector, str]:
    """Load encoder + projector from a `DavidSunok/SADL` checkpoint."""
    from huggingface_hub import HfApi

    sha = HfApi().repo_info("DavidSunok/SADL").sha[:12]
    path = hf_hub_download("DavidSunok/SADL", filename, local_dir=str(CACHE_DIR / "sadl"))
    raw: Any = torch.load(path, map_location="cpu", weights_only=False)
    sd = raw.get("model", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw

    cfg = ViTConfig(
        hidden_size=192,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=768,
        patch_size=14,
        image_size=224,
    )
    enc = ViTModel(cfg, add_pooling_layer=False)
    enc.load_state_dict(_adapt_vit_sd(enc, sd), strict=True)
    proj = _BNProjector(192, 2048, 192)
    proj_sd = {k[len("projector.") :]: v for k, v in sd.items() if k.startswith("projector.")}
    proj.load_state_dict(proj_sd, strict=True)
    enc.eval().to(device)
    proj.eval().to(device)
    return enc, proj, sha


def batch_encode_vit(
    enc: ViTModel, proj: nn.Module | None, imgs: np.ndarray, device: torch.device, bs: int = 64
) -> tuple[np.ndarray, np.ndarray | None]:
    hs, zs = [], []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(imgs[i : i + bs]).to(device)
            h = enc(pixel_values=x).last_hidden_state[:, 0, :]
            hs.append(h.cpu().numpy())
            if proj is not None:
                zs.append(proj(h).cpu().numpy())
    H = np.concatenate(hs, axis=0)
    Z = np.concatenate(zs, axis=0) if zs else None
    return H, Z


def _unused_math_anchor() -> float:
    return math.pi
