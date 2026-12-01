"""Portable CPU checks of the corrective collection contract, including post-conditioner replay."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from robotwin_benchmark import collection
from robotwin_benchmark.dataset import CAMERAS, LABEL, expert_targets, training_sample, validate_episode


def test_expert_targets_skip_zero_and_keep_world_quaternion_order(tmp_path):
    path = tmp_path / "raw.hdf5"
    with h5py.File(path, "w") as f:
        for side in ("left", "right"):
            f[f"endpose/{side}_endpose"] = [[100, 0, 0, 1, 0, 0, 0],
                                           [1, 2, 3, 2**-.5, 0, 0, 2**-.5]]
            f[f"endpose/{side}_gripper"] = [0.0, 0.6]
    target = expert_targets(path)
    assert target.shape == (1, 14)
    np.testing.assert_allclose(target[0, :7], [1, 2, 3, 0, 0, np.pi / 2, 0.6], atol=1e-7)
    np.testing.assert_array_equal(target[0, :7], target[0, 7:])
    with h5py.File(path, "r+") as f:
        del f["endpose/left_gripper"]
        f["endpose/left_gripper"] = [0.1]
    with pytest.raises(ValueError, match="aligned"):
        expert_targets(path)


class SimEpisode:
    """Two-step fake; its actual pose intentionally differs from the next expert pose."""
    instances = []

    def setup_demo(self, now_ep_num, seed, is_test, **args):
        self.instances.append(self)
        self.seen = []
        self.step_lim = 20
        self.eval_success = False
        self.ee_servo_controller = None
        self.ee_servo_delta_base = "live"
        self.closed = False
        self.scene = SimpleNamespace(get_timestep=lambda: .004)
        assert now_ep_num == 0 and seed == 61 and is_test

    def set_instruction(self, text):
        self.instruction = text

    def get_obs(self):
        t = len(self.seen)
        x = 0 if t == 0 else .08
        rgb = np.full((96, 96, 3), t, np.uint8)
        end = {s + "_endpose": [x, 0, 0, 1, 0, 0, 0] for s in ("left", "right")}
        end.update(left_gripper=.5, right_gripper=.5)
        return dict(endpose=end, observation={cam: {"rgb": rgb} for cam in ("head_camera", "right_camera", "left_camera")})

    def take_action(self, action, action_type):
        assert action_type == "ee_delta_servo"
        self.seen.append(np.array(action))
        self.eval_success = len(self.seen) == 2

    def check_success(self):
        return self.eval_success

    def close_env(self):
        self.closed = True


def test_live_correction_before_observation_and_exact_replay(tmp_path):
    SimEpisode.instances = []
    targets = np.zeros((2, 14))
    targets[:, 0] = [.1, .2]
    targets[:, [6, 13]] = .75
    path = tmp_path / "candidate.hdf5"
    attrs = dict(task_name="test", seed=61, embodiment="test_robot", sample_hz=30.0,
                 camera_order=",".join(CAMERAS), ee_servo_delta_base="live", label_semantics=LABEL,
                 instruction="Move the object.")
    config = dict(sample_hz=30, ee_servo_steps=8, factor_overrides=dict(action_scale=.5))
    assert collection._record_corrective(SimEpisode, config, targets, 61, "Move the object.", 5, path, attrs) == 2
    assert collection._verify_executed(SimEpisode, config, 61, "Move the object.", 5, path) == 2
    report = validate_episode(path)
    assert report["frames"] == 2 and report["instruction"] == attrs["instruction"]
    with h5py.File(path) as f:
        # Second label uses live .08 rather than previous requested target .10.
        np.testing.assert_allclose(f["action"][:, 0], [.1, .12], atol=1e-7)
        np.testing.assert_allclose(f["observations/qpos"][:, 0], [0, .08], atol=1e-7)
        np.testing.assert_allclose(f["observations/executed_action"][:, 0], [.05, .06], atol=1e-7)
        np.testing.assert_allclose(f["observations/timestamp"][:], [0, 1/30])
        assert f["observations/images/cam_high"][1, 0, 0, 0] == 1
        for env in SimEpisode.instances:
            assert env.closed
            np.testing.assert_array_equal(env.seen, f["observations/executed_action"][:])
    sample = training_sample(path, 1, 4)
    assert sample["action_mask"].tolist() == [True, False, False, False]
    assert not np.any(sample["action"][1:])
    with pytest.raises(IndexError):
        training_sample(path, 2)
    with h5py.File(path, "r+") as f:
        f["observations/timestamp"][1] = 0
    with pytest.raises(ValueError, match="timestamp"):
        validate_episode(path)


@pytest.mark.parametrize("reject_plan", [False, True])
def test_collect_one_native_lifecycle(tmp_path, monkeypatch, reject_plan):
    import json
    import pickle
    import sys

    root = tmp_path / "RoboTwin"
    root.mkdir()
    (root / "envs").mkdir()
    cfg = tmp_path / "test.yml"
    cfg.write_text("factor_config_id: test-config")
    out = tmp_path / "one"

    class NativeTask(SimEpisode):
        def setup_demo(self, **kw):
            self.opts = kw
            if kw.get("is_test"):
                super().setup_demo(**kw)
                return
            assert kw["seed"] == 61
            self.plan_success = not reject_plan
            self.eval_success = True

        def save_traj_data(self, ep):
            assert self.opts["need_plan"] and ep == 0
            self.planned_on_this_task = True

        def load_tran_data(self, ep):
            assert not self.opts["need_plan"] and ep == 0
            assert self.planned_on_this_task
            return {"left_joint_path": [1], "right_joint_path": [2]}

        def set_path_lst(self, kw):
            assert kw["left_joint_path"] == [1] and kw["right_joint_path"] == [2]

        def play_once(self):
            from pathlib import Path
            if not self.opts["save_data"]:
                return
            cache = Path(self.opts["save_path"]) / ".cache/episode0"
            cache.mkdir(parents=True)
            for i in range(3):
                end = {s + "_endpose": [i * .1, 0, 0, 1, 0, 0, 0] for s in ("left", "right")}
                end.update(left_gripper=.5, right_gripper=.5)
                with (cache / f"{i}.pkl").open("wb") as f:
                    pickle.dump({"endpose": end}, f)

        def remove_data_cache(self):
            assert self.closed

    def resolve(_root, _cfg, _task, **runtime):
        return dict(embodiment=["test_body"], data_type=dict(endpose=True, rgb=True),
                    camera=dict(collect_head_camera=True, collect_wrist_camera=True),
                    factor_config_id="test-config", sample_hz=30, control_hz=30, ee_servo_steps=8,
                    ee_servo_delta_base="live", **runtime)

    monkeypatch.setattr(collection, "resolve_task_config", resolve)
    monkeypatch.setitem(sys.modules, "envs", SimpleNamespace(__file__=str(root / "envs/__init__.py")))
    monkeypatch.setitem(sys.modules, "envs.test_task",
                        SimpleNamespace(__file__=str(root / "envs/test_task.py"), test_task=NativeTask))
    result = collection.collect(root, cfg, "test_task", "Move the object.", 61, out)
    assert json.loads((out / "receipt.json").read_text()) == result
    if reject_plan:
        assert result["status"] == "rejected" and result["stage"] == "expert_plan"
        assert not (out / "episode.hdf5").exists()
    else:
        assert result["status"] == "accepted"
        assert list(result["stages"]) == ["expert_plan", "recorded_expert", "corrective", "executed_replay"]
        assert result["raw_frames"] == 3 and result["corrective_frames"] == result["replay_steps"] == 2
        assert validate_episode(out / result["episode"])["frames"] == 2
        assert (out / result["raw_episode"]).is_file()
        from robotwin_benchmark import replay as replay_module

        monkeypatch.setattr(replay_module, "resolve_task_config", resolve)
        report = replay_module.replay(root, out / result["episode"])
        assert report["native_success"] and report["replay_steps"] == 2
        assert report["task"] == "test_task" and report["seed"] == 61
        cfg.write_text("factor_config_id: different-scene")
        with pytest.raises(ValueError, match="Configuration SHA-256"):
            replay_module.replay(root, out / result["episode"], config=cfg)
    with pytest.raises(FileExistsError):
        collection.collect(root, cfg, "test_task", "Move the object.", 61, out)
