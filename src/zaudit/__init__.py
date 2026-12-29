"""zaudit: CPU-first diagnostics for SSL representations and latent world models."""

from .audit import AuditReport, Flag
from .geometry import audit_embeddings, profile_geometry
from .rollout import audit_rollout
from .viz import plot_audit

__all__ = [
    "AuditReport",
    "Flag",
    "audit_embeddings",
    "audit_rollout",
    "plot_audit",
    "profile_geometry",
]

__version__ = "0.1.0"
