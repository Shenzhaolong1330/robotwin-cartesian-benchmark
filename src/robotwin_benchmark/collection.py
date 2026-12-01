"""Collect one seed using expert planning, expert replay, corrective EE rollout and action replay."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import importlib
import json
import os
import pickle
from pathlib import Path
import sys

import h5py
import numpy as np

from .cartesian import delta_from_states, state_from_observation
from .dataset import ACTION_LAYOUT, CAMERAS, LABEL, expert_targets, validate_episode
from .policy import CartesianGateway, images_from_observation
from .variants import ActionConditioner, measure_timing, resolve_task_config


class EpisodeRejected(Exception):
    """The simulator ran and the expert/servo did not satisfy the task predicate."""


def _json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _digest(path):
    h = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def _episode(env, args, seed, *, test=False):
    try:
        kw = dict(now_ep_num=0, seed=seed, **deepcopy(args))
        if test:
            kw["is_test"] = True
        env.setup_demo(**kw)
        yield env
    except BaseException:
        # Preserve the setup/simulation exception if a partially created scene cannot close.
        try:
            env.close_env()
        except Exception:
            pass
        raise
    else:
        env.close_env()


def _sample_datasets(f):
    specs = {"action": ((14,), np.float32), "observations/qpos": ((14,), np.float32),
             "observations/executed_action": ((14,), np.float32),
             "observations/timestamp": ((), np.float64)}
    specs.update({f"observations/images/{cam}": ((96, 96, 3), np.uint8) for cam in CAMERAS})
    result = {}
    for key, (shape, dtype) in specs.items():
        chunk_rows = 1 if len(shape) == 3 else 64
        result[key] = f.create_dataset(key, shape=(0, *shape), maxshape=(None, *shape),
                                       chunks=(chunk_rows, *shape), dtype=dtype,
                                       compression="gzip", compression_opts=1)
    return result


def _record_corrective(make_task, args, targets, seed, instruction, max_steps, path, attrs):
    conditioner = ActionConditioner(args.get("factor_overrides"))
    hz = float(args["sample_hz"])
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("sample_hz must be positive")
    with _episode(make_task(), args, seed, test=True) as env, h5py.File(path, "x") as f:
        env.set_instruction(instruction)
        env.step_lim = min(max(int(getattr(env, "step_lim", 400) or 400), len(targets) + 5), max_steps)
        f.attrs.update(attrs)
        f.attrs["measured_servo_timing"] = json.dumps(measure_timing(env.scene, args), sort_keys=True)
        ds = _sample_datasets(f)
        # The source takes one initial synchronized sample, then obtains the next
        # sample immediately after each dispatch, before evaluating its success flag.
        raw = env.get_obs()
        for i, target in enumerate(targets[:env.step_lim]):
            live = state_from_observation(raw)
            requested = delta_from_states(live, target)
            executed = conditioner(requested)
            frames = images_from_observation(raw)
            row = {"action": requested, "observations/qpos": live,
                   "observations/executed_action": executed, "observations/timestamp": i / hz}
            row.update({f"observations/images/{cam}": frames[cam] for cam in CAMERAS})
            for key, item in row.items():
                ds[key].resize(i + 1, axis=0)
                ds[key][i] = item
            env.take_action(executed, action_type="ee_delta_servo")
            raw = env.get_obs()
            if bool(env.eval_success) or bool(env.check_success()):
                f.attrs["generation_success"] = True
                return i + 1
        raise EpisodeRejected("corrective cartesian rollout ended without native success")


def _verify_executed(make_task, args, seed, instruction, max_steps, path):
    with _episode(make_task(), args, seed, test=True) as env, h5py.File(path, "r") as f:
        env.set_instruction(instruction)
        actions = f["observations/executed_action"]
        env.step_lim = min(max(int(getattr(env, "step_lim", 400) or 400), len(actions) + 5), max_steps)
        gateway = CartesianGateway(env)
        for index, action in enumerate(actions[:env.step_lim]):
            if gateway.step(action, already_conditioned=True):
                return index + 1
        raise EpisodeRejected("fresh-seeded replay of recorded executed actions did not reach native success")


def _robotwin_path(root):
    # Native tasks resolve scene assets by cwd and import several helpers by bare name.
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "script"), str(root / "policy"),
                    str(root / "description" / "utils")]
    loaded = sys.modules.get("envs")
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(root):
        raise RuntimeError("a different RoboTwin envs module is already loaded; use a fresh process")


def _raw_targets_from_cache(cache, target):
    """Read only numbered observation pickles produced in this invocation's new directory."""
    frames = sorted((p for p in cache.glob("*.pkl") if p.stem.isdigit()), key=lambda p: int(p.stem))
    if len(frames) < 2 or [int(p.stem) for p in frames] != list(range(len(frames))):
        raise ValueError("expected a complete native recording from frame zero")
    fields = {name: [] for name in ("left_endpose", "right_endpose", "left_gripper", "right_gripper")}
    for path in frames:
        with path.open("rb") as handle:
            end = pickle.load(handle)["endpose"]
        for name in fields:
            fields[name].append(np.asarray(end[name]))
    with h5py.File(target, "x") as out:
        for name, values in fields.items():
            out.create_dataset(f"endpose/{name}", data=np.stack(values))


def _config_path(root, config):
    if config.is_file():
        return config.resolve()
    p = root / "task_config" / config
    return (p if p.suffix else p.with_suffix(".yml")).resolve(strict=True)


def collect(robotwin_root, config, task, instruction, seed, output, max_steps=600, keep_native_raw=False):
    """Create an exclusive per-seed directory. Only ACCEPTED episodes have episode.hdf5."""
    root, output = Path(robotwin_root).resolve(strict=True), Path(output).resolve()
    config = _config_path(root, Path(config))
    if not task.isidentifier() or not instruction.strip() or max_steps < 1 or not 0 <= seed < 2**32:
        raise ValueError("expected a native task identifier, an instruction, a uint32 seed and positive max_steps")
    output.mkdir(parents=True, exist_ok=False)
    raw_dir = output / "raw"
    raw_dir.mkdir()
    result = dict(task=task, seed=seed, instruction=instruction, configuration=config.stem,
                  config_sha256=_digest(config), stages={})
    stage = "load"
    old_dir = Path.cwd()
    old_path = list(sys.path)
    try:
        (output / "input_config.yml").write_bytes(config.read_bytes())
        _robotwin_path(root)
        args = resolve_task_config(root, config, task, eval_mode=False, save_path=str(raw_dir),
                                   render_freq=0, save_data=False, need_plan=True, eval_video_log=False)
        eval_args = resolve_task_config(root, config, task, eval_mode=True, save_path=str(raw_dir),
                                        render_freq=0, save_data=False, eval_video_log=False)
        if not (args["data_type"].get("endpose") and args["data_type"].get("rgb")
                and args["camera"].get("collect_head_camera") and args["camera"].get("collect_wrist_camera")):
            raise ValueError("enable endpose, RGB, head and wrist cameras in the task configuration")
        task_module = importlib.import_module(f"envs.{task}")
        if not Path(task_module.__file__).resolve().is_relative_to(root):
            raise RuntimeError("the loaded task is outside the selected RoboTwin checkout")
        make_task = getattr(task_module, task)
        stage = "expert_plan"
        # RoboTwin uses Robot.reset for the recorded pass when the same native
        # task object is reused, as in the original expert collection worker.
        native_expert = make_task()
        with _episode(native_expert, args, seed) as env:
            env.play_once()
            if not (bool(env.plan_success) and bool(env.check_success())):
                raise EpisodeRejected("expert plan did not reach native success")
            env.save_traj_data(0)
        result["stages"][stage] = True

        stage = "recorded_expert"
        # Load only the local plan written by this invocation in this exclusive directory.
        recorded = dict(args, need_plan=False, save_data=True)
        with _episode(native_expert, recorded, seed) as env:
            plan = env.load_tran_data(0)
            env.set_path_lst(dict(recorded, left_joint_path=plan["left_joint_path"],
                                 right_joint_path=plan["right_joint_path"]))
            env.play_once()
            if not bool(env.check_success()):
                raise EpisodeRejected("recorded joint-path replay did not reach native success")
        if keep_native_raw:
            env.merge_pkl_to_hdf5_video()
            source = raw_dir / "data" / "episode0.hdf5"
        else:
            source = raw_dir / "targets.hdf5"
            _raw_targets_from_cache(raw_dir / ".cache" / "episode0", source)
        targets = expert_targets(source)
        env.remove_data_cache()  # only this seed's new native cache, after raw HDF5 validation
        result["stages"][stage] = True
        result.update(raw_episode=source.relative_to(output).as_posix(), raw_sha256=_digest(source),
                      raw_frames=len(targets) + 1)

        stage = "corrective"
        body = args["embodiment"]
        body_id = "_".join(str(x).lower().replace("-", "_") for x in (body if len(body) == 1 else body[:2]))
        hz = float(eval_args.get("sample_hz", eval_args.get("control_hz", 25.0)))
        eval_args["sample_hz"] = hz
        attrs = dict(sim=True, task_name=task, embodiment=body_id, seed=seed, source_episode=0,
                     instruction=instruction, source_h5=result["raw_episode"],
                     source_h5_sha256=result["raw_sha256"], config_sha256=result["config_sha256"],
                     factor_config_id=args.get("factor_config_id", config.stem),
                     factor_metadata=json.dumps(eval_args.get("factor_metadata", {}), sort_keys=True),
                     factor_overrides=json.dumps(eval_args.get("factor_overrides", {}), sort_keys=True),
                     label_semantics=LABEL, policy_label_semantics="live_to_live_corrective_delta_ee",
                     ee_servo_delta_base="live", action_layout=ACTION_LAYOUT,
                     camera_order=",".join(CAMERAS), image_size=96, generation_success=False,
                     sample_hz=hz, control_hz=float(eval_args.get("control_hz", 25.0)),
                     timestamp_source="nominal_control_grid_not_verified_physics_clock")
        pending = output / "candidate.hdf5"
        result["corrective_frames"] = _record_corrective(make_task, eval_args, targets, seed,
                                                         instruction, max_steps, pending, attrs)
        result["stages"][stage] = True
        validate_episode(pending)
        stage = "executed_replay"
        result["replay_steps"] = _verify_executed(make_task, eval_args, seed, instruction, max_steps, pending)
        result["stages"][stage] = True
        result.update(status="accepted", episode="episode.hdf5", sha256=_digest(pending))
        pending.rename(output / result["episode"])
    except EpisodeRejected as exc:
        result.update(status="rejected", stage=stage, reason=str(exc))
    except BaseException as exc:
        result.update(status="error", stage=stage, reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        os.chdir(old_dir)
        sys.path[:] = old_path
        _json(output / "receipt.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="task YAML or native task_config basename")
    parser.add_argument("--task", required=True, help="native envs Python module, e.g. move_can_pot")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory for this seed")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--keep-native-raw", action="store_true",
                        help="also export native full-resolution HDF5 + MP4; needs ffmpeg with libx264")
    args = parser.parse_args()
    result = collect(**vars(args))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
