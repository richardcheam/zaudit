"""Internal numerical helpers: duck-typed coercion, thin-QR slicing, episode bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np

EPS: float = 1e-12


def to_float64(x: Any, name: str, ndim: int | None = None) -> np.ndarray:
    """Coerce NumPy, PyTorch, or JAX array-likes to contiguous float64 ndarray."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        arr = np.asarray(x.numpy(), dtype=np.float64)
    else:
        arr = np.asarray(x, dtype=np.float64)

    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return np.ascontiguousarray(arr, dtype=np.float64)


def thin_qr_slice(U: np.ndarray, d_out: int, seed: int) -> np.ndarray:
    """Project U [N, d] onto a deterministic orthonormal random subspace [N, d_out]."""
    d_in = U.shape[1]
    k = min(d_in, max(1, d_out))
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d_in, k))
    Q, _ = np.linalg.qr(G, mode="reduced")
    return U @ Q


def episode_percentile_bootstrap(
    num_ep: np.ndarray,
    den_ep: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Vectorized episode-level percentile bootstrap 95% CIs for ratio-of-means drift(h)."""
    E = num_ep.shape[0]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(E, np.full(E, 1.0 / E), size=n_boot).astype(np.float64) / E
    num_b = weights @ num_ep
    den_b = weights @ den_ep
    drift_b = num_b / (den_b + EPS)
    lo, hi = np.percentile(drift_b, [2.5, 97.5], axis=0)
    mean_lo, mean_hi = np.percentile(drift_b.mean(axis=1), [2.5, 97.5])
    return lo, hi, (float(mean_lo), float(mean_hi))
