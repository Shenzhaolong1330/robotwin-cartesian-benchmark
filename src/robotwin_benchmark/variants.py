"""Resolve task YAMLs before scene construction; condition Cartesian commands during a run."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from .variation._factors import ActionConditioner, apply_factor_overrides
from .variation.profile import dynamics_profile, focal_fovy

__all__ = [
    "ActionConditioner", "apply_factor_overrides", "resolve_task_config", "measure_timing",
    "dynamics_profile", "focal_fovy",
]


def _read_mapping(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def resolve_task_config(
    robotwin_root: str | Path, config: str | Path, task_name: str, *,
    eval_mode: bool = True, **runtime_overrides: Any,
) -> dict:
    """Build fresh setup_demo kwargs. Call RoboTwin from its own checkout root.

    A config may be an existing YAML path or a name in RoboTwin/task_config.
    Existing relative paths are resolved against the caller's working directory.
    Both arms' descriptor files are opened independently, even for a shared URDF.
    The destination RoboTwin owns assets, embodiment paths and task classes.
    """
    root = Path(robotwin_root).expanduser().resolve(strict=True)
    source = Path(config).expanduser()
    if not source.is_file():
        filename = source if source.suffix in {".yml", ".yaml"} else source.with_suffix(".yml")
        source = root / "task_config" / filename
    args = _read_mapping(source)
    args.update(
        task_name=task_name, task_config=source.stem, render_freq=0,
        eval_mode=eval_mode, save_data=False, eval_video_log=False,
        ee_servo_delta_base="live", ee_servo_steps=10,
        ee_servo_max_delta_pos=0.05, ee_servo_max_delta_rot=0.35,
        ee_servo_max_joint_step=0.08, ee_servo_max_joint_velocity=20.0,
        ee_servo_ik_threshold=0.003,
    )
    args.update(runtime_overrides)
    registry = _read_mapping(root / "task_config" / "_embodiment_config.yml")
    bodies = args["embodiment"]
    if not isinstance(bodies, list) or len(bodies) not in (1, 3):
        raise ValueError("embodiment must be [dual_arm_urdf] or [left_urdf, right_urdf, distance_m]")
    args["dual_arm_embodied"] = len(bodies) == 1
    if len(bodies) == 3:
        args["embodiment_dis"] = bodies[2]
    for side, body in (("left", bodies[0]), ("right", bodies[0] if len(bodies) == 1 else bodies[1])):
        if body not in registry:
            raise KeyError(f"Missing embodiment {body!r} in {root}/task_config/_embodiment_config.yml")
        folder = registry[body]["file_path"]
        args[f"{side}_robot_file"] = folder
        args[f"{side}_embodiment_config"] = _read_mapping(root / folder / "config.yml")
    return apply_factor_overrides(args)


def measure_timing(scene, args: dict) -> dict:
    """Read the live physics clock and the duration of one full servo command.

    During an episode use the actual scene.step count for interrupted actions.
    The source kernel used the scene's default 250 Hz; most archived configs
    calculate substeps from 240 Hz. Return both clocks explicitly.
    """
    timestep = float(scene.get_timestep())
    requested_timestep = float(args.get("timestep", 1 / 250))
    steps = int(args["ee_servo_steps"])
    if not isfinite(timestep) or not isfinite(requested_timestep) or min(timestep, requested_timestep) <= 0 or steps < 1:
        raise ValueError("Expected positive physics timesteps and at least one servo substep")
    return {
        "actual_physics_timestep_s": timestep,
        "requested_physics_timestep_s": requested_timestep,
        "ee_servo_steps": steps,
        "full_command_interval_s": steps * timestep,
        "actual_control_hz": 1 / (steps * timestep),
    }

