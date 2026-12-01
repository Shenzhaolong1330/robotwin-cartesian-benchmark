"""Replay an accepted HDF5 episode in a fresh RoboTwin scene."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import h5py

from .collection import EpisodeRejected, _digest, _robotwin_path, _verify_executed
from .dataset import validate_episode
from .variants import resolve_task_config


def replay(robotwin_root, episode, config=None):
    """Use the recorded seed and executed actions, with the recorded configuration."""
    recording = Path(episode).resolve(strict=True)
    config = (Path(config) if config else recording.with_name("input_config.yml")).resolve(strict=True)
    root = Path(robotwin_root).resolve(strict=True)
    info = validate_episode(recording)
    task, seed, instruction = info["task"], info["seed"], info["instruction"]
    if not task.isidentifier() or not 0 <= seed < 2**32 or not instruction.strip():
        raise ValueError("Episode needs a native task identifier, uint32 scene seed and instruction")
    with h5py.File(recording, "r") as data:
        expected_hash = data.attrs.get("config_sha256")
    actual_hash = _digest(config)
    if actual_hash != expected_hash:
        raise ValueError("Configuration SHA-256 differs from the episode metadata")

    # Resolve paths before the simulator switches to its checkout to load assets.
    args = resolve_task_config(root, config, task, eval_mode=True, render_freq=0,
                               save_data=False, eval_video_log=False)
    cwd, search_path = Path.cwd(), list(sys.path)
    try:
        _robotwin_path(root)
        module = importlib.import_module(f"envs.{task}")
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError("The native task did not load from the selected RoboTwin checkout")
        steps = _verify_executed(getattr(module, task), args, seed, instruction,
                                 info["frames"] + 5, recording)
        return dict(task=task, seed=seed, native_success=True, replay_steps=steps,
                    recorded_steps=info["frames"], config_sha256=actual_hash)
    finally:
        os.chdir(cwd)
        sys.path[:] = search_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", required=True, type=Path, help="prepared RoboTwin checkout")
    parser.add_argument("--episode", required=True, type=Path, help="recorded episode.hdf5")
    parser.add_argument("--config", type=Path, help="defaults to input_config.yml next to the episode")
    args = parser.parse_args()
    try:
        report = replay(args.robotwin_root, args.episode, args.config)
    except EpisodeRejected as error:
        print(json.dumps(dict(native_success=False, reason=str(error))))
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
