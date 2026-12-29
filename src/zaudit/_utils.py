"""Internal numerical helpers: coercion, ragged packing, thin-QR slicing, cluster bootstrap."""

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
    arr = np.asarray(x.numpy() if hasattr(x, "numpy") else x, dtype=np.float64)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return np.ascontiguousarray(arr, dtype=np.float64)


def pack_sequence(x: Any, elem_ndim: int, name: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Accept dense (elem_ndim+1)D array or ragged Sequence of elem_ndim arrays -> zero-padded."""
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            raise ValueError(f"{name} sequence must not be empty")
        elems = [to_float64(el, f"{name}[{i}]", ndim=elem_ndim) for i, el in enumerate(x)]
        trail = elems[0].shape[1:]
        for i, el in enumerate(elems[1:], start=1):
            if el.shape[1:] != trail:
                raise ValueError(f"{name}[{i}] trailing shape {el.shape[1:]} != {name}[0] {trail}")
        lens = np.array([el.shape[0] for el in elems], dtype=np.int64)
        out = np.zeros((len(elems), int(lens.max()), *trail), dtype=np.float64)
        for i, el in enumerate(elems):
            out[i, : lens[i]] = el
        return out, lens
    return to_float64(x, name, ndim=elem_ndim + 1), None


def thin_qr_slice(U: np.ndarray, d_out: int, seed: int) -> np.ndarray:
    """Project U [N, d] onto a deterministic orthonormal random subspace [N, d_out]."""
    k = min(U.shape[1], max(1, d_out))
    Q, _ = np.linalg.qr(
        np.random.default_rng(seed).standard_normal((U.shape[1], k)), mode="reduced"
    )
    return U @ Q


def _nan_percentiles_2d(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise [2.5, 97.5] percentiles without RuntimeWarning on all-NaN columns."""
    H = arr.shape[1]
    lo = np.full(H, np.nan, dtype=np.float64)
    hi = np.full(H, np.nan, dtype=np.float64)
    for h in range(H):
        col = arr[:, h]
        fin = col[np.isfinite(col)]
        if fin.size > 0:
            lo[h], hi[h] = np.percentile(fin, [2.5, 97.5])
    return lo, hi


def _nan_row_means(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    cnt = fin.sum(axis=1)
    return np.where(cnt > 0, np.where(fin, arr, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)


def _nan_ci_1d(arr: np.ndarray) -> tuple[float, float]:
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(fin, [2.5, 97.5])
    return (float(lo), float(hi))


def episode_percentile_bootstrap(
    num_ep: np.ndarray,
    den_ep: np.ndarray,
    n_boot: int,
    seed: int,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Vectorized episode-level percentile bootstrap 95% CIs for ratio-of-means drift(h)."""
    E = num_ep.shape[0]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(E, np.full(E, 1.0 / E), size=n_boot).astype(np.float64)
    if mask is None:
        w /= E
        drift_b = (w @ num_ep) / (w @ den_ep + EPS)
        lo, hi = np.percentile(drift_b, [2.5, 97.5], axis=0)
        mean_lo, mean_hi = np.percentile(drift_b.mean(axis=1), [2.5, 97.5])
        return lo, hi, (float(mean_lo), float(mean_hi))

    m_f = mask.astype(np.float64)
    c_b = w @ m_f
    num_b = np.where(c_b > 0, (w @ np.where(mask, num_ep, 0.0)) / np.maximum(c_b, 1.0), np.nan)
    den_b = np.where(c_b > 0, (w @ np.where(mask, den_ep, 0.0)) / np.maximum(c_b, 1.0), np.nan)
    drift_b = np.where(c_b > 0, num_b / (den_b + EPS), np.nan)
    lo, hi = _nan_percentiles_2d(drift_b)
    return lo, hi, _nan_ci_1d(_nan_row_means(drift_b))


def paired_drift_bootstrap(
    num_a: np.ndarray,
    num_b: np.ndarray,
    den: np.ndarray,
    n_boot: int,
    seed: int,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Paired episode-level bootstrap 95% CIs for drift_a - drift_b, mean, slope, and last h."""
    E = num_a.shape[0]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(E, np.full(E, 1.0 / E), size=n_boot).astype(np.float64)
    if mask is None:
        w /= E
        d_den = w @ den + EPS
        delta_b = (w @ num_a) / d_den - (w @ num_b) / d_den
        lo, hi = np.percentile(delta_b, [2.5, 97.5], axis=0)
        mean_ci = _nan_ci_1d(delta_b.mean(axis=1))
        slope_ci = _nan_ci_1d(delta_b[:, -1] - delta_b[:, 0])
        return lo, hi, mean_ci, slope_ci, (float(lo[-1]), float(hi[-1]))

    m_f = mask.astype(np.float64)
    c_b = w @ m_f
    inv_c = np.maximum(c_b, 1.0)
    da = (w @ np.where(mask, num_a, 0.0)) / inv_c
    db = (w @ np.where(mask, num_b, 0.0)) / inv_c
    dd = (w @ np.where(mask, den, 0.0)) / inv_c + EPS
    delta_b = np.where(c_b > 0, da / dd - db / dd, np.nan)
    lo, hi = _nan_percentiles_2d(delta_b)
    mean_ci = _nan_ci_1d(_nan_row_means(delta_b))
    slope_ci = _nan_ci_1d(delta_b[:, -1] - delta_b[:, 0])
    return lo, hi, mean_ci, slope_ci, (float(lo[-1]), float(hi[-1]))


def cluster_mean_ci(values: np.ndarray, n_boot: int, seed: int) -> list[float] | None:
    """Percentile cluster bootstrap 95% CI for mean of finite 1D per-start values."""
    fin = values[np.isfinite(values)]
    if n_boot <= 0 or fin.size < 2:
        return None
    rng = np.random.default_rng(seed)
    w = rng.multinomial(fin.size, np.full(fin.size, 1.0 / fin.size), size=n_boot).astype(np.float64)
    means = (w @ fin) / fin.size
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]
