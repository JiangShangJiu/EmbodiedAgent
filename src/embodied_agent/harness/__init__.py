"""Robot harness seam: backend protocols and the MuJoCo implementation.

Protocol imports stay simulator-free.  ``MujocoHarness`` is loaded lazily so
``from embodied_agent.harness.protocols import ...`` does not import MuJoCo.
"""

from .protocols import (
    MonitorFactory,
    PrimitiveExecutor,
    RobotHarness,
    RobotObservation,
    ValidationTwinFactory,
)
from .receipt import (
    ExecutionReceipt,
    HarnessStop,
    HarnessSupervisor,
    write_receipt,
)

__all__ = [
    "ExecutionReceipt",
    "HarnessStop",
    "HarnessSupervisor",
    "FreeCameraSpec",
    "MonitorFactory",
    "MujocoHarness",
    "MujocoHarnessFactory",
    "MujocoVision",
    "PrimitiveExecutor",
    "RobotHarness",
    "RobotObservation",
    "RosClawHarness",
    "RosClawPrimitiveExecutor",
    "ValidationTwinFactory",
    "write_receipt",
]


def __getattr__(name: str):
    if name in {"MujocoHarness", "MujocoHarnessFactory"}:
        from .mujoco import MujocoHarness, MujocoHarnessFactory

        return {"MujocoHarness": MujocoHarness, "MujocoHarnessFactory": MujocoHarnessFactory}[name]
    if name in {"FreeCameraSpec", "MujocoVision", "save_rgb_ppm"}:
        from .vision import FreeCameraSpec, MujocoVision, save_rgb_ppm

        return {
            "FreeCameraSpec": FreeCameraSpec,
            "MujocoVision": MujocoVision,
            "save_rgb_ppm": save_rgb_ppm,
        }[name]
    if name in {
        "ActionEncoder",
        "GuardedAction",
        "GuardedActionClient",
        "RosClawHarness",
        "RosClawPrimitiveExecutor",
    }:
        from .rosclaw import (
            ActionEncoder,
            GuardedAction,
            GuardedActionClient,
            RosClawHarness,
            RosClawPrimitiveExecutor,
        )

        return {
            "ActionEncoder": ActionEncoder,
            "GuardedAction": GuardedAction,
            "GuardedActionClient": GuardedActionClient,
            "RosClawHarness": RosClawHarness,
            "RosClawPrimitiveExecutor": RosClawPrimitiveExecutor,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
