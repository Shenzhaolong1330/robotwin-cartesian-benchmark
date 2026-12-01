"""Read the benchmark's live-to-live Cartesian HDF5 episodes without a model framework."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ("cam_high", "cam_right_wrist", "cam_left_wrist")
LABEL = "delta_from_live_state_to_expert_next_absolute_pose"
ACTION_LAYOUT = "L:dpos3,drotvec3,gripper_next;R:dpos3,drotvec3,gripper_next"


def expert_targets(raw_path):
    """Return expert absolute EE targets at raw indices 1..T-1, retaining float64."""
    arms = []
    with h5py.File(raw_path, "r") as f:
        for arm in ("left", "right"):
            pose = np.asarray(f[f"endpose/{arm}_endpose"], dtype=np.float64)
            grip = np.asarray(f[f"endpose/{arm}_gripper"], dtype=np.float64)
            if pose.ndim != 2 or pose.shape[1] != 7 or grip.shape not in ((len(pose),), (len(pose), 1)):
                raise ValueError(f"{arm}: expected aligned xyz+wxyz and one gripper per frame")
            if len(pose) < 2 or not np.isfinite(pose).all() or not np.isfinite(grip).all():
                raise ValueError(f"{arm}: missing or invalid expert frames")
            quat_xyzw = pose[:, [4, 5, 6, 3]]
            rotation = Rotation.from_quat(quat_xyzw).as_rotvec()
            arms.append(np.column_stack((pose[:, :3], rotation, grip.reshape(-1))))
    return np.column_stack(arms)[1:]


def _passed(value):
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value is True or (isinstance(value, (np.bool_, int, np.integer)) and value == 1))


def validate_episode(path, *, training_only=False):
    """Check one corrective file (historical files may carry language in their index)."""
    with h5py.File(path, "r") as f:
        if str(f.attrs.get("label_semantics", "")) != LABEL:
            raise ValueError("unsupported training label")
        if str(f.attrs.get("ee_servo_delta_base", "")) != "live":
            raise ValueError("expected live EE delta base")
        if str(f.attrs.get("camera_order", "")) != ",".join(CAMERAS):
            raise ValueError("camera order mismatch")
        if not _passed(f.attrs.get("generation_success", False)):
            raise ValueError("corrective rollout did not pass")
        n = len(f["action"])
        if n == 0:
            raise ValueError("episode is empty")
        numeric_fields = ["action", "observations/qpos"]
        has_executed = "observations/executed_action" in f
        if has_executed or not training_only:
            numeric_fields.append("observations/executed_action")
        for name in numeric_fields:
            ds = f[name]
            if ds.shape != (n, 14) or ds.dtype != np.float32:
                raise ValueError(f"unaligned or malformed {name}")
            values = ds[:]
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite {name}")
            if name != "observations/qpos" and ((values[:, [6, 13]] < -1e-4) | (values[:, [6, 13]] > 1.0001)).any():
                raise ValueError(f"gripper targets outside [0,1] in {name}")
        for camera in CAMERAS:
            ds = f[f"observations/images/{camera}"]
            if ds.shape != (n, 96, 96, 3) or ds.dtype != np.uint8:
                raise ValueError(f"unaligned or malformed {camera}")
        hz = float(f.attrs["sample_hz"]) if "sample_hz" in f.attrs else None
        if hz is not None and (not np.isfinite(hz) or hz <= 0):
            raise ValueError("invalid nominal sample_hz")
        has_time = "observations/timestamp" in f
        if has_time or not training_only:
            if hz is None:
                raise ValueError("missing declared nominal sample_hz")
            times = f["observations/timestamp"][:]
            if times.shape != (n,) or not np.allclose(times, np.arange(n) / hz, rtol=0, atol=1e-8):
                raise ValueError("timestamp sequence does not match declared nominal grid")
        return dict(frames=n, sample_hz=hz, has_executed_action=has_executed, has_timestamps=has_time,
                    task=str(f.attrs["task_name"]), seed=int(f.attrs["seed"]),
                    embodiment=str(f.attrs["embodiment"]), instruction=str(f.attrs.get("instruction", "")))


def training_sample(path, index, horizon=1, *, instruction=None):
    """Current observation and up to horizon requested actions; returned mask marks valid targets."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    with h5py.File(path, "r") as f:
        if f.attrs.get("label_semantics") != LABEL or not _passed(f.attrs.get("generation_success", False)):
            raise ValueError("expected a successfully generated live-to-live episode")
        n = len(f["action"])
        if not 0 <= index < n:
            raise IndexError(index)
        future = f["action"][index:index + horizon]
        targets = np.zeros((horizon, 14), dtype=np.float32)
        targets[:len(future)] = future
        language = f.attrs.get("instruction", "") if instruction is None else instruction
        return {"state": f["observations/qpos"][index],
                "images": {camera: f[f"observations/images/{camera}"][index] for camera in CAMERAS},
                "instruction": str(language), "action": targets,
                "action_mask": np.arange(horizon) < len(future)}


def main():
    parser = argparse.ArgumentParser(description="Validate a Cartesian corrective HDF5 episode")
    parser.add_argument("episode", type=Path)
    parser.add_argument("--training-only", action="store_true",
                        help="read archived training labels even if executed commands and timestamps are absent")
    args = parser.parse_args()
    print(json.dumps(validate_episode(args.episode, training_only=args.training_only), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
