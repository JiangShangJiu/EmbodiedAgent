"""Agent tool layer: the only actions the LLM can invoke (TASKS.md §3.1).

The tools expose world state, planning/execution, deterministic diagnosis,
candidate generation, L0–L3 validation and registration.  The LLM cannot run
arbitrary Python; ``generate_skill`` only accepts DSL v2 text.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from ..config import GlobalLimits, SceneConfig
from ..environment.geometry import Pose
from ..execution.executor import ExecutionResult, SkillExecutor
from ..harness.protocols import MonitorFactory, RobotHarness, ValidationTwinFactory
from ..harness.receipt import HarnessStop, HarnessSupervisor, write_receipt
from ..planning.symbolic.domain import SymbolicPlanStep, build_pddlstream_inputs
from ..planning.symbolic.reachability import FailureEvidence
from ..planning.tamp.pddlstream_bridge import StreamTracker, build_default_stream_map, solve_tamp
from ..safety.monitor import SafetyMonitor
from ..skills.compiler import CompileError, CompiledSkill, StaticCompiler
from ..skills.loader import SkillLoadError, load_skill_text
from ..skills.registry import RegistryError, SkillRegistry
from ..skills.schema import SkillSpec
from ..validation.l1_geometry import validate_l1_geometry
from ..validation.l25_semantic import validate_l25_semantic
from ..validation.l2_rollout import ScenePerturbation, validate_l2_rollout
from ..validation.l3_distribution import validate_l3_distribution
from ..world_model.predicates import WorldModel
from .diagnosis import classify_failure
from .isolation import assert_agent_path_safe

FULL_LEVELS: tuple[str, ...] = ("L0", "L1", "L2", "L2.5", "L3-feedback", "L3-confirmation")
_LEVEL_ALIASES = {
    "l0": "L0",
    "l1": "L1",
    "l2": "L2",
    "l2.5": "L2.5",
    "l25": "L2.5",
    "l3": "L3-feedback",
    "l3-feedback": "L3-feedback",
    "l3-confirmation": "L3-confirmation",
}


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def _normalize_levels(levels: Any) -> list[str]:
    if levels is None:
        levels = ["L0"]
    if isinstance(levels, str):
        levels = [levels]
    out: list[str] = []
    for level in levels:
        key = str(level).strip().lower()
        if key not in _LEVEL_ALIASES:
            raise ValueError(f"unknown validation level {level!r}")
        canonical = _LEVEL_ALIASES[key]
        if canonical not in out:
            out.append(canonical)
    return [lvl for lvl in FULL_LEVELS if lvl in out]


@dataclass
class ToolError(Exception):
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"ok": False, "error": self.message}


class AgentTools:
    """Stateful tool implementation bound to one scene and one skill registry."""

    def __init__(
        self,
        harness: RobotHarness,
        wm: WorldModel,
        limits: GlobalLimits,
        scene: SceneConfig,
        compiler: StaticCompiler,
        registry: SkillRegistry,
        *,
        monitor_factory: MonitorFactory = SafetyMonitor,
        validation_twin_factory: ValidationTwinFactory | None = None,
        enable_vision: bool = False,
        vision_dir: str | Path | None = None,
        execution_deadline_s: float = 120.0,
        max_callback_gap_s: float = 1.0,
        receipt_dir: str | Path | None = None,
        run_id: str | None = None,
        target_object: str = "tray",
        goal_region: str = "target_region",
        include_bimanual: bool = False,
        require_full_validation: bool = True,
        n_feedback: int = 10,
        max_confirmation: int = 100,
        default_levels: Any = ("L0",),
        seed: int = 42,
    ):
        assert_agent_path_safe(registry.root)
        self.harness = harness
        # Compatibility alias: AgentLoop and several tests read tools.env.
        self.env = harness.observation
        self.wm = wm
        self.limits = limits
        self.scene = scene
        self.config = harness.config
        self.monitor_factory = monitor_factory
        self.validation_twin_factory = validation_twin_factory
        self.execution_deadline_s = float(execution_deadline_s)
        self.max_callback_gap_s = float(max_callback_gap_s)
        self.receipt_dir = Path(receipt_dir) if receipt_dir is not None else None
        self.run_id = run_id or time.strftime("exec_%Y%m%d_%H%M%S")
        self.last_receipt: Any | None = None
        self.vision = getattr(harness, "vision", None)
        if enable_vision and self.vision is None:
            raise ValueError(
                "enable_vision=True requires a harness with a vision capability"
            )
        self.include_vision = bool(enable_vision)
        self.vision_dir = (
            Path(vision_dir)
            if vision_dir is not None
            else registry.root.parent / "observations"
        )
        self._vision_counter = 0
        self.compiler = compiler
        self.registry = registry
        self.target_object = target_object
        self.goal_region = goal_region
        self.include_bimanual = bool(include_bimanual)
        self.require_full_validation = bool(require_full_validation)
        self.n_feedback = int(n_feedback)
        self.max_confirmation = int(max_confirmation)
        self.default_levels = tuple(_normalize_levels(default_levels))
        self.seed = int(seed)
        self.last_plan: list[SymbolicPlanStep] = []
        self.last_problem: Any | None = None
        self.last_failure: dict[str, Any] | None = None
        self.last_execution: Any | None = None
        self.last_validation: dict[str, Any] | None = None
        self._compiled: dict[tuple[str, str], CompiledSkill] = {}
        self._builtin_single_arm = {"pick", "place", "dsl_pick", "dsl_place"}

    # ------------------------------------------------------------- inspection
    def get_world_state(self) -> dict[str, Any]:
        objects: dict[str, Any] = {}
        for name in self.wm.objects:
            pose = self.env.object_pose(name)
            objects[name] = {
                "kind": self.wm.objects[name].kind,
                "position": _jsonable(pose.position),
                "quaternion": _jsonable(pose.quaternion),
                "graspable": bool(self.wm.graspable(name)),
                "bimanual_graspable": bool(self.wm.bimanual_graspable(name)),
                "in_region": bool(self.wm.in_region(name, region=self.wm.region))
                if self.wm.region is not None
                else False,
            }
        arms: dict[str, Any] = {}
        for arm in ("left", "right"):
            ee = self.env.ee_pose(arm)
            holding = [o for o in self.wm.objects if self.wm.holding(arm, o)]
            arms[arm] = {
                "ee_position": _jsonable(ee.position),
                "ee_quaternion": _jsonable(ee.quaternion),
                "hand_empty": bool(self.wm.hand_empty(arm)),
                "holding": holding,
            }
        return {
            "ok": True,
            "state_hash": self.env.state_hash(),
            "domain_version": self.registry.domain_version,
            "task": {"goal_object": self.target_object, "goal_region": self.goal_region},
            "objects": objects,
            "arms": arms,
        }

    def get_available_skills(self) -> dict[str, Any]:
        builtin = [
            {
                "name": "pick",
                "version": "builtin",
                "state": "builtin",
                "arms": "single",
                "description": "single-arm grasp and lift",
            },
            {
                "name": "place",
                "version": "builtin",
                "state": "builtin",
                "arms": "single",
                "description": "single-arm place in region",
            },
        ]
        registered = [
            {
                "name": e.name,
                "version": e.version,
                "state": e.state,
                "scope": e.scope,
                "coordination_scope": e.coordination_scope,
                "registered_domain_version": e.registered_domain_version,
            }
            for e in self.registry.list("registered")
        ]
        return {
            "ok": True,
            "domain_version": self.registry.domain_version,
            "builtin": builtin,
            "registered": registered,
        }

    # --------------------------------------------------------------- planning
    def _compiled_registered(self) -> list[CompiledSkill]:
        out: list[CompiledSkill] = []
        for entry in self.registry.select():
            try:
                out.append(self.compiler.compile(self.registry.load(entry.name, entry.version)))
            except Exception:
                # A registered skill that no longer compiles is a domain error;
                # surface it through plan_task rather than silently dropping it.
                raise
        return out

    def plan_task(
        self,
        goal_object: str | None = None,
        max_time: float = 20.0,
        include_bimanual: bool | None = None,
    ) -> dict[str, Any]:
        goal = goal_object or self.target_object
        compiled = self._compiled_registered()
        extras = [c for c in compiled if c.skill.name not in self._builtin_single_arm]
        inc = self.include_bimanual if include_bimanual is None else bool(include_bimanual)
        problem = build_pddlstream_inputs(
            self.wm,
            goal_object=goal,
            goal_region=self.goal_region,
            include_bimanual=inc,
            extra_skills=extras,
            domain_version=self.registry.domain_version,
        )
        tracker = StreamTracker(deadline_s=time.monotonic() + float(max_time))
        stream_map = build_default_stream_map(
            self.wm,
            tracker=tracker,
            seed=self.seed,
            extra_skill_streams=[s for c in extras for s in c.streams],
        )
        result = solve_tamp(problem, stream_map, tracker=tracker, max_time=float(max_time))
        self.last_plan = list(result.plan)
        self.last_problem = problem
        self.last_failure = result.failure.to_dict() if result.failure is not None else None
        plan = [
            {
                "name": step.name,
                "args": _jsonable(step.args),
                "arms": list(step.arms),
                "roles": dict(step.roles),
            }
            for step in result.plan
        ]
        return {
            "ok": bool(result.solved),
            "solved": bool(result.solved),
            "plan": plan,
            "domain_version": result.domain_version,
            "elapsed_s": round(float(result.elapsed_s), 3),
            "failure": self.last_failure,
            "reachability": _jsonable(result.reachability),
            "stream_stats": _jsonable(result.stream_stats),
        }

    # -------------------------------------------------------------- execution
    def execute_plan(self) -> dict[str, Any]:
        if not self.last_plan:
            return {"ok": False, "error": "no plan; call plan_task first"}
        monitor = self.monitor_factory(self.limits)
        state_before = self.env.state_hash()
        supervisor = HarnessSupervisor(
            monitor,
            deadline_s=self.execution_deadline_s,
            max_callback_gap_s=self.max_callback_gap_s,
        )
        supervisor.begin(
            self.last_plan,
            run_id=self.run_id,
            state_id_before=self.env.state_id(),
        )
        runner = self.harness.make_executor(
            self.wm, monitor, step_callback=supervisor.step
        )
        executor = SkillExecutor(runner, self.wm)
        compiled = {c.skill.name: c for c in self._compiled_registered()}
        try:
            result = executor.execute_plan(
                self.last_plan,
                domain_version=self.registry.domain_version,
                compiled_skills=compiled,
                current_domain_version_fn=lambda: self.registry.domain_version,
            )
        except HarnessStop as exc:
            # Fail-closed: bring the robot to a coordinated stop before
            # recording the receipt.  This is a simulation stop; a hardware
            # backend still needs an independent physical e-stop.
            monitor.execute_coordinated_stop(self.env)
            result = ExecutionResult(
                success=False,
                steps_executed=0,
                per_step=[],
                replan_required=False,
                failure=FailureEvidence(
                    source="harness_supervisor",
                    type="safety_stop",
                    scope={"stage": "execute_plan"},
                    step={
                        "index": None,
                        "action": None,
                        "primitive": supervisor.last_primitive,
                    },
                    measured={"callbacks": supervisor.callback_count},
                    evidence_strength="measured",
                    domain_note=str(exc),
                ),
            )
        receipt = supervisor.finish(result, state_id_after=self.env.state_id())
        self.last_receipt = receipt
        if self.receipt_dir is not None:
            write_receipt(receipt, self.receipt_dir)
        self.last_execution = result
        if result.failure is not None:
            self.last_failure = result.failure.to_dict()
        return {
            "ok": bool(result.success),
            "success": bool(result.success),
            "steps_executed": int(result.steps_executed),
            "per_step": _jsonable(result.per_step),
            "replan_required": bool(result.replan_required),
            "failure": _jsonable(result.failure.to_dict()) if result.failure else None,
            "coordination": _jsonable(result.coordination),
            "state_hash_before": state_before,
            "state_hash_after": self.env.state_hash(),
            "safety_stop_count": int(monitor.safety_stop_count),
            "receipt": receipt.to_dict(),
            "decision": receipt.decision,
        }

    # -------------------------------------------------------------- diagnosis
    def diagnose_failure(self, failure: Any | None = None) -> dict[str, Any]:
        f = failure if failure is not None else self.last_failure
        if f is None:
            return {"ok": False, "error": "no failure evidence; call plan_task or execute_plan first"}
        diag = classify_failure(f)
        return {"ok": True, "diagnosis": diag.to_dict()}

    # ------------------------------------------------------------- generation
    def generate_skill(self, yaml_text: str) -> dict[str, Any]:
        if not isinstance(yaml_text, str) or not yaml_text.strip():
            return {"ok": False, "stage": "load", "error": "empty YAML"}
        if "benchmarks/oracle_skills" in yaml_text or "oracle_skills/" in yaml_text:
            return {"ok": False, "stage": "isolation", "error": "oracle path references are forbidden"}
        try:
            skill = load_skill_text(yaml_text)
        except SkillLoadError as exc:
            return {"ok": False, "stage": "load", "error": str(exc)}
        try:
            compiled = self.compiler.compile(skill)
        except CompileError as exc:
            return {
                "ok": False,
                "stage": "L0",
                "error": "L0 failed",
                "diagnostics": _jsonable([asdict(d) for d in exc.diagnostics]),
            }
        try:
            entry = self.registry.add_candidate(skill)
        except RegistryError as exc:
            return {"ok": False, "stage": "registry", "error": str(exc)}
        self._compiled[(skill.name, skill.version)] = compiled
        return {
            "ok": True,
            "candidate": {
                "name": skill.name,
                "version": skill.version,
                "candidate_hash": entry.candidate_hash,
                "state": entry.state,
            },
            "l0": {"passed": True, "diagnostics": _jsonable([asdict(d) for d in compiled.diagnostics])},
        }

    # ------------------------------------------------------------- validation
    def _validation_env(self) -> Any | None:
        """Fresh isolated twin for L1–L3; ``None`` keeps each validator's own env."""
        if self.validation_twin_factory is None:
            return None
        return self.validation_twin_factory().observation

    def _start_goal(self, skill: SkillSpec) -> tuple[Pose, Pose]:
        start = self.env.object_pose(self.target_object)
        if self.wm.region is not None:
            cx = 0.5 * (self.wm.region.x_min + self.wm.region.x_max)
            cy = 0.5 * (self.wm.region.y_min + self.wm.region.y_max)
        else:
            cx, cy = 0.0, 0.0
        goal = Pose(np.array([cx, cy, start.position[2]]), np.array([1.0, 0.0, 0.0, 0.0]))
        return start, goal

    def validate_skill(
        self,
        name: str,
        version: str,
        levels: Any = None,
        confirmation: bool = True,
        n_feedback: int | None = None,
        allow_partial: bool = False,
    ) -> dict[str, Any]:
        requested = _normalize_levels(levels if levels is not None else self.default_levels)
        if "L3-confirmation" in requested and not confirmation:
            requested = [lvl for lvl in requested if lvl != "L3-confirmation"]
        try:
            entry = self.registry.get(name, version)
        except RegistryError as exc:
            return {"ok": False, "error": str(exc)}
        if entry.state != "candidate":
            return {"ok": False, "error": f"{name}@{version} is {entry.state}, not candidate"}
        skill = self.registry.load(name, version)
        try:
            compiled = self.compiler.compile(skill)
        except CompileError as exc:
            return {
                "ok": False,
                "stage": "L0",
                "diagnostics": _jsonable([asdict(d) for d in exc.diagnostics]),
            }
        self._compiled[(name, version)] = compiled
        results: dict[str, Any] = {}
        start, goal = self._start_goal(skill)
        state_hash_before = self.env.state_hash()

        def _run_level(level: str) -> bool:
            if level == "L0":
                results["L0"] = {"passed": True, "diagnostics": _jsonable([asdict(d) for d in compiled.diagnostics])}
                return True
            if level == "L1":
                res = validate_l1_geometry(
                    skill, self._validation_env() or self.env, self.wm, self.limits, self.scene,
                    start_pose=start, goal_pose=goal, seed=self.seed,
                )
                results["L1"] = _jsonable(asdict(res))
                return bool(res.passed)
            if level == "L2":
                res = validate_l2_rollout(
                    compiled, self.config, self.limits, self.scene,
                    env=self._validation_env(),
                    perturbation=ScenePerturbation(seed=self.seed),
                    use_tamp=True, check_end_in_region=True,
                )
                results["L2"] = _jsonable(asdict(res))
                return bool(res.passed)
            if level == "L2.5":
                res = validate_l25_semantic(
                    compiled, self.config, self.limits, self.scene,
                    env=self._validation_env(), seed=self.seed,
                )
                results["L2.5"] = _jsonable(asdict(res))
                return bool(res.passed)
            if level == "L3-feedback":
                res = validate_l3_distribution(
                    compiled, self.config, self.limits, self.scene,
                    mode="feedback",
                    n_feedback=int(n_feedback if n_feedback is not None else self.n_feedback),
                    seed=self.seed,
                    target_object=self.target_object,
                    use_tamp=False,
                    env=self._validation_env(),
                )
                results["L3-feedback"] = _jsonable(asdict(res))
                return bool(res.passed)
            if level == "L3-confirmation":
                res = validate_l3_distribution(
                    compiled, self.config, self.limits, self.scene,
                    mode="confirmation",
                    max_confirmation=self.max_confirmation,
                    use_sprt=True,
                    seed=self.seed,
                    target_object=self.target_object,
                    use_tamp=False,
                    env=self._validation_env(),
                )
                results["L3-confirmation"] = _jsonable(asdict(res))
                return bool(res.passed)
            raise ValueError(level)

        def _run(level: str) -> bool:
            try:
                return _run_level(level)
            except Exception as exc:
                results[level] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
                return False

        passed = True
        for level in requested:
            if not _run(level):
                passed = False
                break
        full_requested = set(FULL_LEVELS).issubset(set(requested))
        partial_allowed = not self.require_full_validation
        record = {
            "levels": results,
            "passed": passed,
            "requested": requested,
            "full": full_requested,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        mark = bool(passed and (full_requested or allow_partial or partial_allowed))
        if mark:
            try:
                self.registry.mark_validated(
                    name, version, record, candidate_hash_value=entry.candidate_hash
                )
            except RegistryError as exc:
                return {"ok": False, "error": str(exc), "validation": record}
        state_hash_after = self.env.state_hash()
        out = {
            "ok": passed,
            "passed": passed,
            "levels": results,
            "requested": requested,
            "full": full_requested,
            "marked_validated": mark,
            "validation": record,
            "state_hash_before": state_hash_before,
            "state_hash_after": state_hash_after,
            "state_hash_unchanged": state_hash_before == state_hash_after,
        }
        self.last_validation = out
        return out

    def register_skill(self, name: str, version: str) -> dict[str, Any]:
        try:
            entry = self.registry.get(name, version)
        except RegistryError as exc:
            return {"ok": False, "error": str(exc)}
        if entry.state != "validated":
            return {"ok": False, "error": f"{name}@{version} is {entry.state}, not validated"}
        if self.require_full_validation:
            validation = entry.validation or {}
            levels = validation.get("levels") or {}
            missing = [lvl for lvl in FULL_LEVELS if lvl not in levels]
            failed = [lvl for lvl in FULL_LEVELS if lvl in levels and not levels[lvl].get("passed", False)]
            if missing or failed:
                return {
                    "ok": False,
                    "error": "registration requires the full L0–L3 validation record",
                    "missing": missing,
                    "failed": failed,
                }
        try:
            entry = self.registry.register(name, version)
        except RegistryError as exc:
            return {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "name": entry.name,
            "version": entry.version,
            "state": entry.state,
            "domain_version": self.registry.domain_version,
            "registered_domain_version": entry.registered_domain_version,
        }

    # ---------------------------------------------------------------- vision
    def observe_scene(self, camera: str = "overview") -> dict[str, Any]:
        if not self.include_vision or self.vision is None:
            return {"ok": False, "error": "vision is not enabled"}
        try:
            rgb = self.vision.render_rgb(camera)
        except Exception as exc:  # headless / camera errors must reach the model
            return {"ok": False, "error": f"render failed: {type(exc).__name__}: {exc}"}
        self._vision_counter += 1
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = (
            self.vision_dir
            / f"{self.run_id}_{stamp}_{self._vision_counter:03d}_{camera}.ppm"
        )
        try:
            self.vision.save_rgb(path, rgb)
        except Exception as exc:
            return {"ok": False, "error": f"save failed: {type(exc).__name__}: {exc}"}
        return {
            "ok": True,
            "camera": camera,
            "rgb_path": str(path),
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "intrinsics": _jsonable(self.vision.intrinsics(camera)),
            "extrinsics": _jsonable(self.vision.extrinsics(camera)),
            "cameras": list(self.vision.camera_names),
        }

    def project_point(
        self,
        camera: str = "overview",
        u: float | None = None,
        v: float | None = None,
        depth_m: float | None = None,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
    ) -> dict[str, Any]:
        if not self.include_vision or self.vision is None:
            return {"ok": False, "error": "vision is not enabled"}
        if (u is None) != (v is None):
            return {"ok": False, "error": "provide both u and v"}
        if u is not None and v is not None:
            if depth_m is not None:
                world = self.vision.unproject(camera, float(u), float(v), float(depth_m))
                return {
                    "ok": True,
                    "mode": "unproject",
                    "camera": camera,
                    "world": world.tolist(),
                    "depth_m": float(depth_m),
                }
            hit = self.vision.raycast(camera, float(u), float(v))
            if hit is None:
                return {"ok": False, "error": "ray did not hit geometry", "camera": camera}
            return {"ok": True, "mode": "raycast", "camera": camera, **_jsonable(hit)}
        if all(value is not None for value in (x, y, z)):
            projected = self.vision.project(camera, [float(x), float(y), float(z)])
            if projected is None:
                return {"ok": False, "error": "point is behind the camera", "camera": camera}
            return {"ok": True, "mode": "project", "camera": camera, **_jsonable(projected)}
        return {"ok": False, "error": "provide (u,v[,depth_m]) or (x,y,z)"}

    # --------------------------------------------------------------- dispatch
    def dispatch(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        methods = {
            "get_world_state": self.get_world_state,
            "get_available_skills": self.get_available_skills,
            "plan_task": self.plan_task,
            "execute_plan": self.execute_plan,
            "diagnose_failure": self.diagnose_failure,
            "generate_skill": self.generate_skill,
            "validate_skill": self.validate_skill,
            "register_skill": self.register_skill,
        }
        if self.include_vision:
            methods["observe_scene"] = self.observe_scene
            methods["project_point"] = self.project_point
        fn = methods.get(name)
        if fn is None:
            return {"ok": False, "error": f"unknown tool {name!r}"}
        try:
            return fn(**args)
        except TypeError as exc:
            return {"ok": False, "error": f"bad arguments for {name}: {exc}"}
        except Exception as exc:  # tool errors must be returned to the model
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def tool_schemas(*, include_vision: bool = False) -> list[dict[str, Any]]:
    schemas = [
        {
            "type": "function",
            "function": {
                "name": "get_world_state",
                "description": "Read object poses, arm state and arm-indexed predicates.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_available_skills",
                "description": "List built-in and registered skills with versions and scope.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "plan_task",
                "description": "Run PDDLStream + Fast Downward and return a plan or structured failure evidence.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "goal_object": {"type": "string", "description": "Object to move (default: tray)."},
                        "max_time": {"type": "number", "description": "Planner time budget seconds."},
                    },
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "execute_plan",
                "description": "Execute the last plan with the skill executor and return per-step metrics.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "diagnose_failure",
                "description": "Apply the deterministic failure-classification rules to evidence.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "failure": {"type": "object", "description": "Failure evidence object from plan/execute."}
                    },
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "generate_skill",
                "description": "Parse and L0-compile a DSL v2 YAML candidate; adds it to the registry as candidate.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "yaml_text": {"type": "string", "description": "Complete DSL v2 YAML document."}
                    },
                    "required": ["yaml_text"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "validate_skill",
                "description": "Run requested validation levels for a candidate; full L0–L3 marks it validated.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "version": {"type": "string"},
                        "levels": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Subset of L0,L1,L2,L2.5,L3-feedback,L3-confirmation.",
                        },
                        "confirmation": {"type": "boolean"},
                        "n_feedback": {"type": "integer"},
                    },
                    "required": ["name", "version"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "register_skill",
                "description": "Register a fully validated skill and bump the domain version.",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "version": {"type": "string"}},
                    "required": ["name", "version"],
                    "additionalProperties": False,
                },
            },
        },
    ]
    if include_vision:
        schemas.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "observe_scene",
                        "description": (
                            "Render an offscreen RGB image with a named free camera; "
                            "returns the image path plus camera intrinsics/extrinsics."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "camera": {
                                    "type": "string",
                                    "description": "Camera name (default: overview).",
                                }
                            },
                            "additionalProperties": False,
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "project_point",
                        "description": (
                            "Project a world point to a pixel, or back-project a pixel "
                            "to a metric world point via raycast (or explicit depth_m)."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "camera": {"type": "string"},
                                "u": {"type": "number", "description": "Pixel column."},
                                "v": {"type": "number", "description": "Pixel row."},
                                "depth_m": {
                                    "type": "number",
                                    "description": "Optional forward depth for unprojection.",
                                },
                                "x": {"type": "number", "description": "World x."},
                                "y": {"type": "number", "description": "World y."},
                                "z": {"type": "number", "description": "World z."},
                            },
                            "additionalProperties": False,
                        },
                    },
                },
            ]
        )
    return schemas
