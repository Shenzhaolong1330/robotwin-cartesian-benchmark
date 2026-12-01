"""Versioned bimanual absolute-EE state and incremental-action contract."""

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ("cam_high", "cam_right_wrist", "cam_left_wrist")
STATE_KEYS = (
    "left_ee_pos",
    "left_ee_rotvec",
    "left_gripper",
    "right_ee_pos",
    "right_ee_rotvec",
    "right_gripper",
)
ACTION_KEYS = (
    "left_delta_ee_pos",
    "left_delta_ee_rotvec",
    "left_gripper",
    "right_delta_ee_pos",
    "right_delta_ee_rotvec",
    "right_gripper",
)
SLICES = (slice(0, 3), slice(3, 6), slice(6, 7), slice(7, 10), slice(10, 13), slice(13, 14))
SCHEMA_VERSION = "bimanual_ee_delta14_v1"


def validate14(value):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim < 1 or array.shape[-1] != 14 or not np.isfinite(array).all():
        raise ValueError("Expected finite 14-dimensional state/action")
    return array


def split14(value, action=False):
    array = validate14(value)
    return {key: array[..., sl] for key, sl in zip(ACTION_KEYS if action else STATE_KEYS, SLICES)}


def join14(groups, action=False):
    keys = ACTION_KEYS if action else STATE_KEYS
    parts = [np.asarray(groups[key]) for key in keys]
    for key, part, sl in zip(keys, parts, SLICES):
        if part.ndim < 1 or part.shape[-1] != sl.stop - sl.start:
            raise ValueError(f"{key}: expected last dimension {sl.stop - sl.start}, got {part.shape}")
    return validate14(np.concatenate(parts, axis=-1))


def state_from_observation(observation):
    end = observation["endpose"]
    values = []
    for side in ("left", "right"):
        pose = np.asarray(end[side + "_endpose"])
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_rotvec()
        values.extend([pose[:3], rotation, [float(end[side + "_gripper"])]])
    return validate14(np.concatenate(values))


def target_from_delta(state, action):
    state = validate14(state)
    action = validate14(action)
    if state.shape != (14,) or action.shape != (14,):
        raise ValueError("Expected one 14-D state and one 14-D action")
    target = state.copy()
    for offset in (0, 7):
        target[offset : offset + 3] += action[offset : offset + 3]
        target[offset + 3 : offset + 6] = (
            Rotation.from_rotvec(action[offset + 3 : offset + 6])
            * Rotation.from_rotvec(state[offset + 3 : offset + 6])
        ).as_rotvec()
        target[offset + 6] = action[offset + 6]
    return target


def policy_observation(images, state, instruction):
    if validate14(state).shape != (14,):
        raise ValueError("Expected a single 14-D state")
    if set(images) != set(CAMERAS):
        raise ValueError("Exactly three named RGB cameras required")
    video = {}
    for key in CAMERAS:
        frame = np.asarray(images[key])
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError(key)
        video[key] = frame[None, None]
    return {
        "video": video,
        "state": {k: v[None, None] for k, v in split14(state).items()},
        "language": {"annotation.human.action.task_description": [[instruction]]},
    }


def delta_from_states(current, following):
    """Encode one demonstrated transition in the world frame (m and rad)."""
    current = np.asarray(current, dtype=np.float64)
    following = np.asarray(following, dtype=np.float64)
    if current.shape != (14,) or following.shape != (14,):
        raise ValueError("Expected two individual 14-D states")
    if not (np.isfinite(current).all() and np.isfinite(following).all()):
        raise ValueError("Transition contains a non-finite value")
    delta = following.copy()
    for offset in (0, 7):
        position = slice(offset, offset + 3)
        rotation = slice(offset + 3, offset + 6)
        delta[position] -= current[position]
        next_rotation = Rotation.from_rotvec(following[rotation])
        current_rotation = Rotation.from_rotvec(current[rotation])
        delta[rotation] = (next_rotation * current_rotation.inv()).as_rotvec()
    return validate14(delta)
