"""CPU contracts independent of robot assets, checkpoints, SAPIEN and GPU."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from robotwin_benchmark.cartesian import (
    ACTION_KEYS, CAMERAS, delta_from_states, join14, split14,
    state_from_observation, target_from_delta,
)
from robotwin_benchmark.policy import CartesianGateway, action_chunk, observe, run_policy


def source_observation():
    image = np.ones((8, 6, 4), dtype=np.float32)
    return {
        "observation": {name: {"rgb": image * color} for name, color in
                        (("head_camera", 1.), ("left_camera", 0.), ("right_camera", .5))},
        "endpose": {"left_endpose": [1, 2, 3, 1, 0, 0, 0], "left_gripper": .25,
                    "right_endpose": [0, 0, 0, 0, 1, 0, 0], "right_gripper": .75},
    }


class Task:
    task_name = "move_playingcard_away"
    step_lim = 50
    take_action_cnt = 0
    ee_servo_controller = None
    ee_servo_delta_base = "live"
    ee_servo_steps = 2
    eval_success = False

    def __init__(self):
        self.calls = []
        self.observations = 0
        self.scene = SimpleNamespace(get_timestep=lambda: 0.05, get_contacts=lambda: [])
        self.robot = SimpleNamespace(gripper_name=["grip"], is_left_gripper_open=lambda: True,
                                     is_right_gripper_open=lambda: True)
        self.playingcards = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0, 0, 1]),
                                            get_name=lambda: "playingcards")

    def get_obs(self):
        self.observations += 1
        return source_observation()

    def take_action(self, action, action_type):
        self.calls.append((action.copy(), action_type))
        self.take_action_cnt += 1
        if self.check_success():
            self.eval_success = True

    def check_success(self):
        return self.take_action_cnt >= 3


class CartesianTests(unittest.TestCase):
    def test_composition_and_frame(self):
        current = state_from_observation(source_observation())
        np.testing.assert_allclose(current[10:13], [np.pi, 0, 0], atol=2e-7)
        next_ = current.astype(np.float64)
        # The right initial rotation and the delta rotate about different axes.
        next_[10:13] = (Rotation.from_rotvec([0, .2, 0]) *
                        Rotation.from_rotvec(current[10:13])).as_rotvec()
        next_[0] += 1e-8  # Preserve the high-precision expert target when computing its delta.
        next_[6] = .125
        d = delta_from_states(current, next_)
        np.testing.assert_allclose(d[10:13], [0, .2, 0], atol=2e-7)
        self.assertGreater(d[0], 0)
        self.assertEqual(d[6], .125)
        target = target_from_delta(current, d)
        np.testing.assert_allclose(target, next_.astype(np.float32), atol=2e-7)
        np.testing.assert_array_equal(join14(split14(d, action=True), action=True), d)

    def test_images(self):
        images, state = observe(Task())
        self.assertEqual(set(images), set(CAMERAS))
        self.assertEqual(images["cam_high"].shape, (96, 96, 3))
        self.assertEqual(images["cam_right_wrist"].dtype, np.uint8)
        for name, value in zip(CAMERAS, (255, 127, 0)):
            self.assertTrue((images[name] == value).all())
        self.assertEqual(state.shape, (14,))

    def test_named_chunk(self):
        chunk = np.zeros((1, 16, 14))
        named = split14(chunk, action=True)
        self.assertEqual(action_chunk(named).shape, (16, 14))
        named[ACTION_KEYS[0]] = np.zeros((1, 16, 2))
        with self.assertRaises(ValueError):
            action_chunk(named)
        with self.assertRaises(ValueError):
            action_chunk(np.zeros((1, 14)))
        chunk[0, 1, 5] = np.nan
        with self.assertRaises(ValueError):
            action_chunk(chunk[0])

    def test_native_prefix_and_inputs(self):
        task = Task()
        calls = []
        def infer(obs):
            calls.append(obs)
            return np.zeros((16, 14), np.float32)
        result = run_policy(task, infer, "put the card away", max_steps=9, execution_steps=2)
        self.assertEqual((result.success, result.steps, result.inference_calls), (True, 3, 2))
        self.assertEqual(len(task.calls), 3)
        self.assertEqual(calls[0]["state"]["left_ee_pos"].shape, (1, 1, 3))
        self.assertEqual(calls[0]["video"]["cam_high"].shape, (1, 1, 96, 96, 3))
        self.assertEqual(calls[0]["language"]["annotation.human.action.task_description"],
                         [["put the card away"]])

    def test_historical_native_vs_strict_and_restore(self):
        task = Task()
        result = run_policy(task, lambda obs: np.zeros((16, 14)), "move the card",
                            max_steps=6, score_mode="historical")
        self.assertTrue(result.success)
        self.assertFalse(result.strict_success)
        self.assertEqual(result.steps, 6)
        self.assertEqual(task.observations, 7)
        self.assertNotIn("check_success", task.__dict__)
        task = Task()
        def bad(_):
            raise RuntimeError("model offline")
        with self.assertRaises(RuntimeError):
            run_policy(task, bad, "move the card", max_steps=5, score_mode="historical")
        self.assertNotIn("check_success", task.__dict__)

    def test_condition_once_and_absolute(self):
        task = Task()
        calls = []
        def conditioner(action):
            calls.append(action.copy())
            return action * 2
        gateway = CartesianGateway(task, conditioner)
        action = np.ones(14, dtype=np.float32)
        gateway.step(action)
        gateway.step(action, already_conditioned=True)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(task.calls[0][0], action * 2)
        np.testing.assert_array_equal(task.calls[1][0], action)
        absolute = np.zeros(16)
        absolute[[3, 11]] = 1
        gateway.step_absolute(absolute)
        self.assertEqual(task.calls[-1][1], "ee_servo")
        self.assertEqual(len(calls), 1)
        with self.assertRaises(ValueError):
            gateway.step_absolute(np.zeros(16))
        with self.assertRaises(ValueError):
            gateway.step(np.zeros((2, 14)))
        with self.assertRaises(ValueError):
            run_policy(task, None, "x", max_steps=-1)


if __name__ == "__main__":
    unittest.main()
