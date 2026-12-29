"""zaudit: CPU-first diagnostics for SSL representations and latent world models."""

from .audit import AuditReport, Flag
from .counterfactual import (
    action_nuisance_ratio,
    audit_branches,
    branch_decompose,
    pcse_oracle_audit,
    plan_real_spearman,
)
from .geometry import audit_embeddings, profile_geometry
from .rollout import audit_rollout
from .viz import plot_audit, plot_branches

__all__ = [
    "AuditReport",
    "Flag",
    "action_nuisance_ratio",
    "audit_branches",
    "audit_embeddings",
    "audit_rollout",
    "branch_decompose",
    "pcse_oracle_audit",
    "plan_real_spearman",
    "plot_audit",
    "plot_branches",
    "profile_geometry",
]
__version__ = "0.2.0"
