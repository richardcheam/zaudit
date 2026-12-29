"""AuditReport container, pathology flags, blind-spot caveats, and serializers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Flag:
    """A single diagnostic pathology flag."""

    code: str
    severity: str
    message: str


def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, Flag):
        return {"code": obj.code, "severity": obj.severity, "message": obj.message}
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_builtin(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    return obj


def _fmt(val: Any) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "NaN"
    if isinstance(val, bool):
        return "true" if val else "false"
    return f"{val:.4g}" if isinstance(val, float) else str(val)


@dataclass
class AuditReport:
    """Structured output of `audit_embeddings`, `audit_rollout`, or `audit_branches`."""

    profile: dict[str, Any] = field(default_factory=dict)
    geometry: dict[str, Any] = field(default_factory=dict)
    rollout: dict[str, Any] = field(default_factory=dict)
    counterfactual: dict[str, Any] = field(default_factory=dict)
    ci_95: dict[str, Any] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    curves: dict[str, Any] = field(default_factory=dict)

    def has_flag(self, code: str) -> bool:
        return any(f.code == code for f in self.flags)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "profile": self.profile,
            "geometry": self.geometry,
            "rollout": self.rollout,
            "ci_95": self.ci_95,
            "flags": self.flags,
            "caveats": self.caveats,
            "curves": self.curves,
        }
        if self.counterfactual:
            payload["counterfactual"] = self.counterfactual
        return _to_builtin(payload)

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        if path is not None:
            Path(path).write_text(payload + "\n", encoding="utf-8")
        return payload

    def to_markdown(self) -> str:
        lines = ["# zaudit Report", "", "## Flags"]
        lines.extend(
            [f"- **[{f.severity.upper()}] `{f.code}`**: {f.message}" for f in self.flags]
            or ["- None triggered."]
        )
        if self.geometry:
            lines.extend(["", "## Geometry"])
            for sp, m in self.geometry.items():
                if isinstance(m, dict):
                    lines.extend([f"### Space `{sp}`", "| Metric | Value |", "| --- | --- |"])
                    lines.extend([f"| `{k}` | {_fmt(v)} |" for k, v in m.items()])
                else:
                    lines.append(f"- **`{sp}`**: {_fmt(m)}")
        if self.rollout:
            lines.extend(["", "## Rollout", "| Metric | Value |", "| --- | --- |"])
            for k, v in self.rollout.items():
                if not isinstance(v, (dict, list, np.ndarray)):
                    lines.append(f"| `{k}` | {_fmt(v)} |")
            by_tr = self.rollout.get("detection_rate_by_transition")
            if isinstance(by_tr, dict) and len(by_tr) >= 2:
                parts = [
                    f"`{k}`: det={_fmt(v['detection_rate'])}, delay={_fmt(v['mean_delay'])} "
                    f"(n={v['n']})"
                    for k, v in by_tr.items()
                ]
                lines.append("- **Transitions:** " + " · ".join(parts))
        if self.counterfactual:
            lines.extend(["", "## Counterfactual (Tier B)"])
            for sec, m in self.counterfactual.items():
                if isinstance(m, dict):
                    lines.extend([f"### `{sec}`", "| Metric | Value |", "| --- | --- |"])
                    for k, v in m.items():
                        if not isinstance(v, (dict, list, np.ndarray)):
                            lines.append(f"| `{k}` | {_fmt(v)} |")
        if self.caveats:
            lines.extend(["", "## Caveats & Blind Spots"])
            lines.extend([f"- {c}" for c in self.caveats])
        return "\n".join(lines).rstrip() + "\n"
