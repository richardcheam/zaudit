"""Contract tests: numerical guards, duck-typing, determinism, optional viz, validation."""

from __future__ import annotations

import builtins
import json
import sys

import numpy as np
import pytest

from zaudit import AuditReport, audit_embeddings, audit_rollout, plot_audit


class _FakeTorchTensor:
    """Minimal duck-typed Torch tensor (detach -> cpu -> numpy)."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr.astype(np.float32)

    def detach(self) -> _FakeTorchTensor:
        return self

    def cpu(self) -> _FakeTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeJaxArray:
    """Minimal duck-typed JAX array (__array__)."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr.astype(np.float32)

    def __array__(self, dtype=None) -> np.ndarray:
        return np.asarray(self._arr, dtype=dtype)


def test_numerical_floor_gates_centered_spectral_metrics_to_nan():
    """When f_U < 1e-6, centered scale-invariant ranks must be gated to NaN."""
    rng = np.random.default_rng(0)
    H = 1000.0 + 1e-4 * rng.standard_normal((256, 16))
    rep = audit_embeddings(H, seed=0)
    gH = rep.geometry["H"]

    assert gH["f_U"] < 1e-6
    assert gH["numerical_floor"] is True
    assert np.isnan(gH["erank"])
    assert np.isnan(gH["pr"])
    assert np.isnan(gH["nesum"])
    assert np.isnan(gH["alpha_req"])
    assert np.isfinite(gH["rankme"]) and gH["rankme"] < 1.5


def test_constant_array_numerical_floor_nan_in_python_and_null_in_json():
    """A strictly constant array triggers numerical_floor=True, NaN in Python, null in JSON."""
    H_const = np.full((128, 16), 5.0, dtype=np.float64)
    rep = audit_embeddings(H_const, seed=0)
    gH = rep.geometry["H"]

    assert gH["f_U"] < 1e-6
    assert gH["numerical_floor"] is True
    for key in ("erank", "pr", "nesum", "alpha_req"):
        assert np.isnan(gH[key])

    raw_json = rep.to_json()
    parsed = json.loads(raw_json)
    for key in ("erank", "pr", "nesum", "alpha_req"):
        assert parsed["geometry"]["H"][key] is None
    assert rep.has_flag("COLLAPSED")


def test_rankme_vs_pr_separation_on_shifted_isotropic_cloud():
    """RankMe (uncentered) collapses on a far-off mean while centered PR stays high."""
    rng = np.random.default_rng(1)
    H = rng.standard_normal((512, 16)) + 50.0
    rep = audit_embeddings(H, seed=0)
    gH = rep.geometry["H"]
    assert gH["f_U"] < 0.05
    assert gH["numerical_floor"] is False
    assert gH["pr"] > 12.0
    assert gH["rankme"] < 2.0


def test_gaussianity_auto_gate_and_thin_qr_slicing():
    """Unit-norm/non-negative spaces set informational_only; N < 2*d triggers thin-QR slicing."""
    rng = np.random.default_rng(2)
    # Unit-norm strongly correlated -> informational_only=True, no CORRELATED_COLLAPSE flag
    raw = rng.standard_normal((512, 16)) * 0.05 + 1.0
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    rep_u = audit_embeddings(unit, seed=0)
    assert rep_u.profile["H"]["is_unit_norm"] is True
    assert rep_u.geometry["H"]["gaussianity_informational_only"] is True
    assert not rep_u.has_flag("CORRELATED_COLLAPSE")

    # Small N < 2 * d -> sliced=True
    small = rng.standard_normal((20, 32))
    rep_s = audit_embeddings(small, seed=0)
    assert rep_s.geometry["H"]["sliced"] is True


def test_duck_typing_torch_and_jax():
    """Torch-like and JAX-like wrappers produce identical results to NumPy."""
    rng = np.random.default_rng(3)
    H_np = rng.standard_normal((128, 12)).astype(np.float32)
    r_np = audit_embeddings(H_np, seed=7)
    r_th = audit_embeddings(_FakeTorchTensor(H_np), seed=7)
    r_jx = audit_embeddings(_FakeJaxArray(H_np), seed=7)

    assert r_np.to_json() == r_th.to_json()
    assert r_np.to_json() == r_jx.to_json()


def test_determinism_bitwise_identical_json_and_markdown():
    """Identical seeds produce bitwise-identical JSON outputs."""
    rng = np.random.default_rng(4)
    E, T, d = 12, 16, 10
    Z = rng.standard_normal((E, T, d))
    Z_pred = Z[:, 1:7, :] + 0.1 * rng.standard_normal((E, 6, d))
    A = rng.standard_normal((E, T - 1, 3))
    Z_swap = Z[:, 1:7, :] + 0.5 * rng.standard_normal((E, 6, d))

    r1 = audit_rollout(
        Z,
        Z_pred,
        A=A,
        Z_pred_1step=Z[:, 1:, :] + 0.1 * rng.standard_normal((E, T - 1, d)),
        Z_pred_action_swap=Z_swap,
        n_boot=200,
        seed=42,
    )
    # Re-run with exact same arrays
    Z_1step = Z[:, 1:, :] + 0.1 * np.random.default_rng(99).standard_normal((E, T - 1, d))
    a1 = audit_rollout(
        Z, Z_pred, A=A, Z_pred_1step=Z_1step, Z_pred_action_swap=Z_swap, n_boot=200, seed=42
    )
    a2 = audit_rollout(
        Z, Z_pred, A=A, Z_pred_1step=Z_1step, Z_pred_action_swap=Z_swap, n_boot=200, seed=42
    )

    j1, j2 = a1.to_json(), a2.to_json()
    assert j1 == j2
    parsed = json.loads(j1)
    assert isinstance(parsed, dict)
    assert "r_act_exceedance" in a1.rollout
    md = r1.to_markdown()
    assert "# zaudit Report" in md
    assert "Caveats & Blind Spots" in md


def test_validation_errors():
    """Invalid shapes or non-finite arrays raise ValueError."""
    with pytest.raises(ValueError):
        audit_embeddings(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        audit_embeddings(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        audit_rollout(np.zeros((4, 1, 8)))


def test_plot_audit_missing_matplotlib_raises_clean_importerror(monkeypatch):
    """When matplotlib is unavailable, plot_audit raises an actionable ImportError."""
    rng = np.random.default_rng(5)
    rep = audit_embeddings(rng.standard_normal((64, 8)), seed=0)

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    monkeypatch.delitem(sys.modules, "matplotlib", raising=False)
    monkeypatch.delitem(sys.modules, "matplotlib.pyplot", raising=False)

    with pytest.raises(ImportError, match=r'pip install "zaudit\[viz\]"'):
        plot_audit(rep)


def test_plot_audit_when_matplotlib_installed(tmp_path):
    """If matplotlib is installed, plot_audit renders static 1x2 and rollout 2x2 overlays."""
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(6)
    rep_static = audit_embeddings(rng.standard_normal((128, 12)), seed=0)
    out1 = tmp_path / "static.png"
    fig1 = plot_audit(rep_static, save_path=out1)
    assert out1.exists() and out1.stat().st_size > 1000
    assert fig1 is not None

    Z = rng.standard_normal((12, 16, 8))
    Z_pred = Z[:, 1:9, :] + 0.2 * rng.standard_normal((12, 8, 8))
    rep_a = audit_rollout(Z, Z_pred, n_boot=50, seed=0)
    rep_b = audit_rollout(Z, Z_pred + 0.5, n_boot=50, seed=0)
    out2 = tmp_path / "rollout.png"
    fig2 = plot_audit(rep_a, compare=rep_b, labels=("Healthy", "Drifting"), save_path=out2)
    assert out2.exists() and out2.stat().st_size > 1000
    assert isinstance(rep_a, AuditReport)
    assert fig2 is not None
