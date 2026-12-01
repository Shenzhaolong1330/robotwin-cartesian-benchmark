"""Inspect a freshly initialized simulator cell. No policy action is dispatched."""
import argparse
from contextlib import suppress
import hashlib
import importlib
import json
import math
from pathlib import Path

import numpy as np

from robotwin_benchmark.cli import bind_simulator
from robotwin_benchmark.variants import ActionConditioner, measure_timing, resolve_task_config


def camera_report(camera):
    intrinsics = np.asarray(camera.get_intrinsic_matrix(), dtype=float)
    pose = camera.get_global_pose()
    return dict(
        width=int(camera.get_width()), height=int(camera.get_height()),
        fovy_deg=math.degrees(2*math.atan(camera.get_height()/(2*intrinsics[1, 1]))),
        intrinsic_cv=intrinsics.tolist(),
        extrinsic_world_to_camera_cv=np.asarray(camera.get_extrinsic_matrix()).tolist(),
        world_xyz_m=np.asarray(pose.p).tolist(), world_quat_wxyz=np.asarray(pose.q).tolist(),
    )


def conditioned_impulse(factors):
    """Probe a fresh conditioner at rest. This function never touches the task."""
    condition = ActionConditioner(factors)
    rest = np.zeros(14, dtype=np.float32)
    rest[[6, 13]] = 1.0
    condition(rest)  # establish history so smoothing after a held rest state is visible
    outputs = []
    for step in range(condition.delay + 6):
        request = rest.copy()
        request[0] = 0.01 if step == 0 else 0.0
        applied = condition(request)
        outputs.append(dict(control_step=step,requested_left_dx_m=float(request[0]),
                            conditioned_left_dx_m=float(applied[0])))
    return dict(action_scale=condition.scale,control_delay_steps=condition.delay,
                action_smoothing_alpha=condition.alpha,motion_commands_sent=0,
                left_world_x_impulse=outputs)


def inspect(task, kwargs):
    # Native RoboTwin synchronizes wrist cameras on _update_render before get_obs.
    # Only update camera transforms/rendering here; no scene.step or take_action.
    task._update_render()
    cameras = task.cameras
    handles = dict(zip(cameras.static_camera_name, cameras.static_camera_list))
    for name in ("left_camera", "right_camera"):
        handles[name] = getattr(cameras, name)
    actual_steps = int(task.ee_servo_steps)
    timings = measure_timing(task.scene, dict(kwargs, ee_servo_steps=actual_steps))
    drives = {}
    for side in ("left", "right"):
        gripper = getattr(task.robot, f"{side}_gripper")
        arm = getattr(task.robot, f"{side}_arm_joints")
        drives[side] = {}
        for role, joints in (("arm", arm), ("gripper", [entry[0] for entry in gripper])):
            drives[side][role] = [dict(joint=joint.get_name(), stiffness=float(joint.get_stiffness()),
                                       damping=float(joint.get_damping())) for joint in joints]
    return dict(cameras={name:camera_report(handles[name]) for name in
                         ("head_camera","left_camera","right_camera")}, joint_drives=drives,
                timing=timings, requested_factors=kwargs.get("factor_overrides",{}),
                offline_conditioner_probe=conditioned_impulse(kwargs.get("factor_overrides",{})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--config", type=Path, required=True, help="full task YAML path")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, help="new JSON path; structured report is also printed")
    args = parser.parse_args()
    root, config = args.robotwin_root.resolve(strict=True), args.config.resolve(strict=True)
    output = args.output.resolve() if args.output else None
    if output and output.exists():
        parser.error(f"output already exists: {output}")
    if not args.task.isidentifier() or not 0 <= args.seed < 2**32:
        parser.error("expected a native task identifier and uint32 seed")
    kwargs = resolve_task_config(root, config, args.task)
    bind_simulator(root)
    module = importlib.import_module("envs." + args.task)
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Native task resolved outside the selected RoboTwin checkout")
    env = getattr(module, args.task)()
    try:
        env.setup_demo(now_ep_num=0, seed=args.seed, is_test=True, **kwargs)
    except BaseException:
        with suppress(Exception):
            env.close_env()
        raise
    try:
        report = inspect(env, kwargs)
    finally:
        env.close_env()
    report.update(task=args.task, scene_seed=args.seed, config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

