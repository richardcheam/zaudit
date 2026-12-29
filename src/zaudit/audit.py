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
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    return obj


def _fmt(val: Any) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "NaN"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return f"{val:.4g}"
    return str(val)


@dataclass
class AuditReport:
    """Structured output of `audit_embeddings` or `audit_rollout`."""

    profile: dict[str, Any] = field(default_factory=dict)
    geometry: dict[str, Any] = field(default_factory=dict)
    rollout: dict[str, Any] = field(default_factory=dict)
    ci_95: dict[str, Any] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    curves: dict[str, Any] = field(default_factory=dict)

    def has_flag(self, code: str) -> bool:
        return any(f.code == code for f in self.flags)

    def to_dict(self) -> dict[str, Any]:
        return _to_builtin(
            {
                "profile": self.profile,
                "geometry": self.geometry,
                "rollout": self.rollout,
                "ci_95": self.ci_95,
                "flags": self.flags,
                "caveats": self.caveats,
                "curves": self.curves,
            }
        )

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        if path is not None:
            Path(path).write_text(payload + "\n", encoding="utf-8")
        return payload

    def to_markdown(self) -> str:
        lines: list[str] = ["# zaudit Report", ""]
        if self.flags:
            lines.append("## Flags")
            for f in self.flags:
                lines.append(f"- **[{f.severity.upper()}] `{f.code}`**: {f.message}")
            lines.append("")
        else:
            lines.append("## Flags\n- None triggered.\n")

        if self.geometry:
            lines.append("## Geometry")
            for space, metrics in self.geometry.items():
                if isinstance(metrics, dict):
                    lines.append(f"### Space `{space}`")
                    lines.append("| Metric | Value |")
                    lines.append("| --- | --- |")
                    for k, v in metrics.items():
                        lines.append(f"| `{k}` | {_fmt(v)} |")
                    lines.append("")
                else:
                    lines.append(f"- **`{space}`**: {_fmt(metrics)}")
            lines.append("")

        if self.rollout:
            lines.append("## Rollout")
            lines.append("| Metric | Value |")
            lines.append("| --- | --- |")
            for k, v in self.rollout.items():
                if isinstance(v, (list, np.ndarray)):
                    continue
                lines.append(f"| `{k}` | {_fmt(v)} |")
            lines.append("")

        if self.caveats:
            lines.append("## Caveats & Blind Spots")
            for c in self.caveats:
                lines.append(f"- {c}")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"
