from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def _head_camera(config: dict[str, Any]) -> dict[str, Any] | None:
    for camera in config.get("static_camera_list", []):
        if camera.get("name") == "head_camera":
            return camera
    return None


def _rotate_camera(camera: dict[str, Any], yaw: float, pitch: float, roll: float) -> None:
    rotation = Rotation.from_euler("zyx", [yaw, pitch, roll], degrees=True)
    forward = np.asarray(camera["forward"], dtype=np.float64)
    left = np.asarray(camera["left"], dtype=np.float64)
    camera["forward"] = rotation.apply(forward).tolist()
    camera["left"] = rotation.apply(left).tolist()


def _look_at(camera: dict[str, Any], target_xyz: np.ndarray) -> None:
    position = np.asarray(camera["position"], dtype=np.float64)
    forward = np.asarray(target_xyz, dtype=np.float64) - position
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm < 1e-8:
        raise ValueError("head camera position coincides with look-at target")
    forward /= forward_norm
    left = np.cross(np.asarray([0.0, 0.0, 1.0]), forward)
    left_norm = float(np.linalg.norm(left))
    if left_norm < 1e-8:
        raise ValueError("head camera look-at direction is parallel to world up")
    camera["forward"] = forward.tolist()
    camera["left"] = (left / left_norm).tolist()


def _wxyz_yaw_left_multiply(quaternion: list[float], yaw_deg: float) -> list[float]:
    quat = np.asarray(quaternion, dtype=np.float64)
    original = Rotation.from_quat(np.concatenate([quat[1:], quat[:1]]))
    delta = Rotation.from_euler("z", yaw_deg, degrees=True)
    xyzw = (delta * original).as_quat()
    return np.concatenate([xyzw[3:], xyzw[:3]]).tolist()


def _translate_and_face_robot(
    config: dict[str, Any], translation: np.ndarray, target_xy: np.ndarray
) -> list[float]:
    resolved_yaws: list[float] = []
    poses = deepcopy(config.get("robot_pose", []))
    for pose in poses:
        original_position = np.asarray(pose[:3], dtype=np.float64)
        new_position = original_position + translation
        original_heading = math.atan2(
            target_xy[0] - original_position[0],
            target_xy[1] - original_position[1],
        )
        new_heading = math.atan2(
            target_xy[0] - new_position[0],
            target_xy[1] - new_position[1],
        )
        yaw_deg = math.degrees(new_heading - original_heading)
        pose[:3] = new_position.tolist()
        pose[3:7] = _wxyz_yaw_left_multiply(pose[3:7], yaw_deg)
        resolved_yaws.append(yaw_deg)
    config["robot_pose"] = poses
    return resolved_yaws


def _apply_controller_gain(config: dict[str, Any], gain: float) -> dict[str, dict[str, float]]:
    """Scale the real joint-drive gains used by the simulator.

    ``action_scale`` changes the high-level Cartesian command. This helper
    changes the low-level articulation drives and therefore represents a
    different system property. Stiffness is scaled linearly while damping is
    scaled by ``sqrt(gain)`` to avoid an artificial damping-ratio jump.
    """
    if gain <= 0.0:
        raise ValueError("controller_gain_scale must be positive")
    resolved: dict[str, dict[str, float]] = {}
    for side in ("left", "right"):
        key = f"{side}_embodiment_config"
        embodiment = config.get(key)
        if not embodiment:
            continue
        stiffness = float(embodiment.get("joint_stiffness", 1000.0)) * gain
        damping = float(embodiment.get("joint_damping", 200.0)) * math.sqrt(gain)
        embodiment["joint_stiffness"] = stiffness
        embodiment["joint_damping"] = damping
        resolved[side] = {
            "joint_stiffness": stiffness,
            "joint_damping": damping,
        }
    return resolved


def apply_factor_overrides(args: dict[str, Any]) -> dict[str, Any]:
    """Apply optional factor overrides after embodiment configs are loaded."""
    args = deepcopy(args)
    factors = deepcopy(args.get("factor_overrides") or {})
    if not factors:
        return args

    camera_xyz = np.asarray(
        factors.get(
            "head_camera_position_offset_m",
            factors.get("head_camera_translation_xyz_m", [0.0, 0.0, 0.0]),
        ),
        dtype=np.float64,
    )
    yaw = float(factors.get("head_camera_yaw_deg", 0.0))
    pitch = float(factors.get("head_camera_pitch_deg", 0.0))
    roll = float(factors.get("head_camera_roll_deg", 0.0))
    resolved_camera: dict[str, Any] = {}
    for key in ("left_embodiment_config", "right_embodiment_config"):
        config = deepcopy(args.get(key))
        if not config:
            continue
        args[key] = config
        camera = _head_camera(config)
        if camera is None:
            continue
        camera["position"] = (
            np.asarray(camera["position"], dtype=np.float64) + camera_xyz
        ).tolist()
        if "head_camera_look_at_xyz_m" in factors:
            _look_at(
                camera,
                np.asarray(factors["head_camera_look_at_xyz_m"], dtype=np.float64),
            )
        else:
            _rotate_camera(camera, yaw, pitch, roll)
        resolved_camera = {
            "position": camera["position"],
            "forward": camera["forward"],
            "left": camera["left"],
        }

    if "head_camera_fovy_deg" in factors:
        args.setdefault("camera", {})["head_camera_fovy_deg"] = float(
            factors["head_camera_fovy_deg"]
        )
    if "dual_arm_base_distance_m" in factors:
        if args.get("dual_arm_embodied", True):
            raise ValueError("dual-arm spacing cannot be changed for a fixed dual-arm URDF")
        args["embodiment_dis"] = float(factors["dual_arm_base_distance_m"])

    resolved_base_yaws: dict[str, list[float]] = {}
    if "robot_base_translation_xyz_m" in factors:
        translation = np.asarray(factors["robot_base_translation_xyz_m"], dtype=np.float64)
        target_xy = np.asarray(
            factors.get("robot_base_face_target_xy_m", [0.0, 0.0]),
            dtype=np.float64,
        )
        for key in ("left_embodiment_config", "right_embodiment_config"):
            config = args.get(key)
            if config:
                resolved_base_yaws[key] = _translate_and_face_robot(config, translation, target_xy)

    physics_hz = float(factors.get("physics_hz", 1.0 / float(args.get("timestep", 1.0 / 250.0))))
    control_hz = float(factors.get("control_hz", factors.get("raw_control_hz", 30.0)))
    servo_steps = max(1, int(round(physics_hz / control_hz)))
    realized_hz = physics_hz / servo_steps
    args["timestep"] = 1.0 / physics_hz
    args["ee_servo_steps"] = servo_steps
    args["sample_hz"] = realized_hz
    args["control_hz"] = realized_hz
    args["record_timestamps"] = bool(factors.get("record_timestamps", True))
    resolved_joint_drives = _apply_controller_gain(
        args, float(factors.get("controller_gain_scale", 1.0))
    )
    args["factor_overrides"] = factors
    args["factor_metadata"] = {
        **factors,
        "physics_hz": physics_hz,
        "requested_control_hz": control_hz,
        "realized_control_hz": realized_hz,
        "ee_servo_steps": servo_steps,
        "resolved_head_camera": resolved_camera,
        "resolved_head_camera_fovy_deg": args.get("camera", {}).get("head_camera_fovy_deg"),
        "resolved_robot_base_yaw_deg": resolved_base_yaws,
        "resolved_embodiment_distance_m": args.get("embodiment_dis"),
        "resolved_joint_drives": resolved_joint_drives,
    }
    return args


class ActionConditioner:
    """Causal command delay/smoothing/scaling for controller-gap experiments."""

    def __init__(self, factors: dict[str, Any] | None):
        factors = factors or {}
        self.delay = max(0, int(factors.get("control_delay_steps", 0)))
        self.alpha = float(factors.get("action_smoothing_alpha", 1.0))
        self.scale = float(factors.get("action_scale", 1.0))
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("action_smoothing_alpha must be in (0, 1]")
        self.queue: list[np.ndarray] = []
        self.previous: np.ndarray | None = None

    def __call__(self, command: np.ndarray) -> np.ndarray:
        command = np.asarray(command, dtype=np.float32).copy()
        command[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] *= self.scale
        self.queue.append(command)
        if len(self.queue) <= self.delay:
            delayed = np.zeros_like(command)
            delayed[[6, 13]] = command[[6, 13]]
        else:
            delayed = self.queue.pop(0)
        if self.previous is None:
            output = delayed
        else:
            output = self.alpha * delayed + (1.0 - self.alpha) * self.previous
            output[[6, 13]] = delayed[[6, 13]]
        self.previous = output.copy()
        return output.astype(np.float32)
