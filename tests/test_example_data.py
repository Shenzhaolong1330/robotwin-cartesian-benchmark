"""The public demonstrations must remain readable, replayable inputs after checkout."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from robotwin_benchmark.dataset import expert_targets, training_sample, validate_episode


ROOT = Path(__file__).resolve().parents[1] / "examples" / "data"


@pytest.mark.parametrize(
    ("name", "steps", "raw_frames"),
    [("dual-ur5-click-bell", 34, 43), ("franka-move-can-camera-left", 148, 167)],
)
def test_shipped_demonstration(name, steps, raw_frames):
    folder = ROOT / name
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "accepted"
    assert receipt["stages"] == dict(
        expert_plan=True, recorded_expert=True, corrective=True, executed_replay=True
    )
    assert receipt["corrective_frames"] == receipt["replay_steps"] == steps
    assert receipt["raw_frames"] == raw_frames
    for rel, digest in [
        ("input_config.yml", "config_sha256"),
        (receipt["raw_episode"], "raw_sha256"),
        (receipt["episode"], "sha256"),
    ]:
        assert hashlib.sha256((folder / rel).read_bytes()).hexdigest() == receipt[digest]
    episode = folder / receipt["episode"]
    assert validate_episode(episode)["frames"] == steps
    assert expert_targets(folder / receipt["raw_episode"]).shape == (raw_frames - 1, 14)
    with h5py.File(episode, "r") as recording:
        assert recording.attrs["config_sha256"] == receipt["config_sha256"]
        assert recording.attrs["source_h5_sha256"] == receipt["raw_sha256"]
    last = training_sample(episode, steps - 1, 16)
    assert last["state"].shape == (14,)
    assert last["action"].shape == (16, 14)
    assert last["action_mask"].tolist() == [True] + [False] * 15
    assert np.all(last["action"][1:] == 0)
