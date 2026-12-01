"""Model-independent observation, Cartesian execution, and native-success rollout."""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import operator

import numpy as np

from .cartesian import CAMERAS, join14, policy_observation, state_from_observation, validate14


def images_from_observation(raw):
    """Convert RoboTwin's three raw RGB(A) views to the benchmark RGB96 input."""
    import cv2

    images = {}
    for key, native in zip(CAMERAS, ("head_camera", "right_camera", "left_camera")):
        frame = np.asarray(raw["observation"][native]["rgb"])
        if frame.ndim != 3 or frame.shape[-1] not in (3, 4) or not frame.size:
            raise ValueError(f"{native}: expected nonempty RGB(A), got {frame.shape}")
        frame = frame[..., :3]
        if frame.dtype != np.uint8:
            if not np.isfinite(frame).all():
                raise ValueError(f"{native}: non-finite image")
            frame = np.clip(frame * (255 if frame.max() <= 1 else 1), 0, 255).astype(np.uint8)
        images[key] = cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA)
    return images


def observe(env):
    """Take one synchronized sample. Enable endpose, head RGB and both wrist RGB."""
    raw = env.get_obs()
    return images_from_observation(raw), state_from_observation(raw)


def _native_success(env):
    return bool(env.eval_success or env.check_success())


class CartesianGateway:
    """Bind after setup_demo; create a new gateway/conditioner for each episode."""

    def __init__(self, env, conditioner=None):
        if not hasattr(env, "ee_servo_controller"):
            raise RuntimeError("Native Cartesian servo missing: run integrations/cartesian/install.py on this RoboTwin checkout and restart the process")
        if getattr(env, "ee_servo_delta_base", None) != "live":
            raise ValueError("Set ee_servo_delta_base='live' in setup_demo for the benchmark")
        self.env = env
        self.conditioner = conditioner

    def step(self, action, *, already_conditioned=False):
        """Execute one world-frame delta14 and return RoboTwin's native success flag."""
        action = validate14(action)
        if action.shape != (14,):
            raise ValueError(f"Expected one delta14 action, got {action.shape}")
        if self.conditioner is not None and not already_conditioned:
            action = validate14(self.conditioner(action))
            if action.shape != (14,):
                raise ValueError("Conditioner must return one 14-D action")
        self.env.take_action(action, action_type="ee_delta_servo")
        return _native_success(self.env)

    def step_absolute(self, action):
        """Servo toward two absolute [xyz, qw, qx, qy, qz, gripper] world poses."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Expected one finite 16-D absolute action")
        if any(np.linalg.norm(action[start:start + 4]) < 1e-12 for start in (3, 11)):
            raise ValueError("Absolute target has a zero-norm quaternion")
        self.env.take_action(action, action_type="ee_servo")
        return _native_success(self.env)


def action_chunk(output):
    """Accept a dense single-episode chunk or GR00T's batched six named groups."""
    if isinstance(output, Mapping):
        output = join14(output, action=True)
        if output.shape != (1, 16, 14):
            raise ValueError(f"Named action output must encode (1, 16, 14), got {output.shape}")
        return output[0]
    array = validate14(output)
    if array.shape != (16, 14):
        raise ValueError(f"Expected a dense (16, 14) action chunk, got {array.shape}")
    return array


@dataclass(frozen=True)
class Rollout:
    success: bool
    steps: int
    inference_calls: int
    strict_success: bool | None = None


@contextmanager
def _historical_criterion(env):
    from .strict_success import ACTORS, StrictSuccess, snapshot

    task = env.task_name
    if task not in ACTORS:
        raise ValueError(f"Historical scoring covers {', '.join(ACTORS)}; got {task}")
    dt = float(env.scene.get_timestep()) * int(env.ee_servo_steps)
    native = env.check_success
    initial = snapshot(env, task, native)
    criterion = StrictSuccess(task, dt, initial)
    # The original judge samples complete control steps. Keep transient native
    # substep success from truncating a servo command. Preserve instance overrides.
    previous = env.__dict__.get("check_success")
    overridden = "check_success" in env.__dict__
    env.check_success = lambda: False
    try:
        yield criterion, lambda: criterion.update(snapshot(env, task, native))
    finally:
        if overridden:
            env.check_success = previous
        else:
            del env.check_success


def run_policy(env, infer, instruction, *, max_steps, execution_steps=8, conditioner=None,
               score_mode="native"):
    """Run one already-reset episode. Budget is in control actions, not physics ticks."""
    max_steps = operator.index(max_steps)
    execution_steps = operator.index(execution_steps)
    if max_steps < 0 or not 1 <= execution_steps <= 16:
        raise ValueError("max_steps must be nonnegative and execution_steps must be in [1,16]")
    if env.step_lim is None:
        raise ValueError("Expected an evaluation environment with a native step budget")
    limit = min(max_steps, max(0, int(env.step_lim) - int(env.take_action_cnt)))
    gateway = CartesianGateway(env, conditioner)
    if score_mode == "historical":
        images, state = observe(env)
        with _historical_criterion(env) as (criterion, judge):
            steps = calls = 0
            while steps < limit and not criterion.success:
                chunk = action_chunk(infer(policy_observation(images, state, instruction)))
                calls += 1
                for action in chunk[:min(execution_steps, limit - steps)]:
                    gateway.step(action.copy())
                    images, state = observe(env)
                    steps += 1
                    if judge():
                        break
            return Rollout(bool(criterion.native_seen), steps, calls, bool(criterion.success))
    if score_mode != "native":
        raise ValueError("score_mode must be 'native' or 'historical'")
    steps = calls = 0
    success = _native_success(env)
    while steps < limit and not success:
        images, state = observe(env)
        chunk = action_chunk(infer(policy_observation(images, state, instruction)))
        calls += 1
        for action in chunk[:min(execution_steps, limit - steps)]:
            success = gateway.step(action.copy())
            steps += 1
            if success:
                break
    return Rollout(success, steps, calls)
