"""Machine-readable sampler catalog (TASKS.md Appendix B).

Only schemas are defined here; the numerical implementations are M2/M3 work.
The catalog is what the LLM sees as tool schemas and what L0 validates against.
"""

from __future__ import annotations

from typing import Any

SAMPLER_CATALOG: dict[str, dict[str, Any]] = {
    "contact_grasp": {
        "inputs": ["arm", "o"],
        "outputs": ["g"],
        "certified": ["Graspable(o)", "Reachable(arm,o,g)"],
        "params": {
            "approach": {"type": "enum", "enum": ["near_side", "far_side", "top"], "default": "near_side"},
            "contact_height_ratio": {"type": "float", "min": 0.2, "max": 0.8, "default": 0.5},
            "opening_m": {"type": "float", "min": 0.001, "max": 0.08, "default": 0.06},
        },
    },
    "bimanual_contact_carry": {
        "inputs": ["o", "p_start", "p_goal"],
        "outputs": ["g_left", "g_right", "rel", "traj_left", "traj_right"],
        "certified": ["BimanualGraspable(o,g_left,g_right)", "CoholdFeasible(o,g_left,g_right,rel)", "DualArmMotion(traj_left,traj_right)"],
        "params": {
            "approach": {"type": "enum", "enum": ["near_side", "far_side"], "default": "near_side"},
            "contact_height_ratio": {"type": "float", "min": 0.2, "max": 0.8, "default": 0.5},
            "max_segment_m": {"type": "float", "min": 0.001, "max": 0.30, "default": 0.10},
            "sync_tolerance_ms": {"type": "float", "min": 5.0, "max": 50.0, "default": 20.0},
            "load_share": {"type": "dict", "keys": ["left", "right"]},
        },
    },
    "region_pose": {
        "inputs": ["o", "r"],
        "outputs": ["p"],
        "certified": ["Contained(o,p,r)"],
        "params": {"margin_m": {"type": "float", "min": 0.0, "max": 0.05, "default": 0.01}},
    },
    "test_contained": {
        "inputs": ["o", "p", "r"],
        "outputs": [],
        "certified": ["Contained(o,p,r)"],
        "params": {},
    },
    "relative_pose": {
        "inputs": ["g_left", "g_right"],
        "outputs": ["rel"],
        "certified": ["RelativePose(rel,g_left,g_right)"],
        "params": {"frame": {"type": "enum", "enum": ["world", "object"], "default": "world"}},
    },
    "dual_arm_ik": {
        "inputs": ["arm", "o", "g"],
        "outputs": ["q"],
        "certified": ["AtConf(arm,q)", "Reachable(arm,o,g)"],
        "params": {
            "seed": {"type": "int", "default": 0},
            "max_restarts": {"type": "int", "min": 1, "max": 20, "default": 8},
        },
    },
    "closed_chain_ik": {
        "inputs": ["o", "g_left", "g_right", "rel"],
        "outputs": ["q_left", "q_right"],
        "certified": ["ClosedChainConf(q_left,q_right)"],
        "params": {
            "tol_m": {"type": "float", "min": 0.001, "max": 0.02, "default": 0.005},
            "tol_deg": {"type": "float", "min": 1.0, "max": 10.0, "default": 5.0},
        },
    },
    "dual_arm_motion": {
        "inputs": ["q_left", "q_right", "p_left", "p_right"],
        "outputs": ["traj_left", "traj_right"],
        "certified": ["DualArmMotion(traj_left,traj_right)"],
        "params": {
            "max_speed_m_s": {"type": "float", "min": 0.001, "max": 0.25, "default": 0.15},
            "sync_tolerance_ms": {"type": "float", "min": 5.0, "max": 50.0, "default": 20.0},
        },
    },
    "contact_displacement": {
        "inputs": ["o", "p1", "p2"],
        "outputs": ["c", "traj"],
        "certified": ["PullFeasible(o,p1,p2,c,traj)"],
        "params": {
            "approach": {"type": "enum", "enum": ["far_side", "near_side"], "default": "far_side"},
            "contact_height_ratio": {"type": "float", "min": 0.2, "max": 0.8, "default": 0.5},
            "max_segment_m": {"type": "float", "min": 0.001, "max": 0.30, "default": 0.10},
        },
    },
    "check_traj_collision": {
        "inputs": ["traj"],
        "outputs": [],
        "certified": ["UnsafeTraj(traj)"],
        "params": {
            "arm_pair": {"type": "bool", "default": True},
            "object_sweep": {"type": "bool", "default": True},
        },
    },
}


def get_sampler(name: str) -> dict[str, Any] | None:
    return SAMPLER_CATALOG.get(name)
