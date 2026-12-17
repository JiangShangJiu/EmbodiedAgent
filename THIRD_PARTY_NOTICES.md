# Third-party notices

This file records third-party components used by EmbodiedAgent.  It is not a
project license: the repository itself does not yet declare one.

## PDDLStream (external clone)

- Component: `third_party/pddlstream` (not committed; upstream
  `https://github.com/caelan/pddlstream`, pinned commit `2c7d6f5`).
- License: **GNU General Public License v3** (see
  `third_party/pddlstream/LICENSE`).
- The clone bundles Fast Downward, also GPLv3.
- The repo imports PDDLStream at runtime and invokes
  `third_party/pddlstream/downward/fast-downward.py`.  Distributing a bundle
  that contains PDDLStream or Fast Downward (including some reproduction
  bundles) triggers GPL obligations; keep it as an external, separately
  installed dependency or obtain legal review before redistribution.

## Python dependencies

Declared in `pyproject.toml` (verify exact versions in the environment):

- `mujoco` — Apache License 2.0
- `numpy` — BSD-3-Clause
- `PyYAML` — MIT
- `pydantic` — MIT
- `jsonschema` — MIT
- `scipy` — BSD-3-Clause
- `daqp` — MIT

## External simulator assets

- MuJoCo Menagerie Franka Panda model: resolved via `PANDA_XML` / `MUJOCO_MENAGERIE`
  environment variables or the path in `configs/platform_dual_panda.yaml`; not
  vendored here.  Its upstream license applies.

## Harness references

The harness layer borrows interface ideas from ROSClaw, RoboHarness, Uni Robot
Agent, Show-Harness, OpenRAL, Kinex, RAX, and HexaShell.  No code from those
projects is vendored.  `harness/rosclaw.py` is a clean-room contract adapter
against the documented `request_guarded_action` surface; it does not import or
redistribute ROSClaw.
