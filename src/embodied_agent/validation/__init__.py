"""Validation layers L1–L3 and statistical utilities."""

from .l1_geometry import L1Result, validate_l1_geometry
from .l2_rollout import (
    L2Result,
    ScenePerturbation,
    apply_scene_perturbation,
    validate_l2_rollout,
)
from .l25_semantic import L25Result, validate_l25_semantic
from .l3_distribution import L3Result, generate_perturbations, validate_l3_distribution
from .stats import (
    SPRTDecision,
    clopper_pearson_ci,
    clopper_pearson_upper,
    cluster_bootstrap_ci,
    holm_bonferroni,
    mcnemar_exact,
    sprt_exact_dp,
    sprt_step,
    wilson_ci,
)

__all__ = [
    "L1Result",
    "L2Result",
    "L25Result",
    "L3Result",
    "SPRTDecision",
    "ScenePerturbation",
    "apply_scene_perturbation",
    "clopper_pearson_ci",
    "clopper_pearson_upper",
    "cluster_bootstrap_ci",
    "generate_perturbations",
    "holm_bonferroni",
    "mcnemar_exact",
    "sprt_exact_dp",
    "sprt_step",
    "validate_l1_geometry",
    "validate_l25_semantic",
    "validate_l2_rollout",
    "validate_l3_distribution",
    "wilson_ci",
]
