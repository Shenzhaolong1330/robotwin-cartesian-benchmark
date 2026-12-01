"""Small deterministic simulation policy for verifying a new RoboTwin checkout."""
import numpy as np


def create(episode):
    """Replace this factory with model loading. It runs once per seeded episode."""
    def infer(observation):
        state = observation["state"]
        assert all(frames.shape == (1, 1, 96, 96, 3) and frames.dtype == np.uint8
                   for frames in observation["video"].values())
        actions = np.zeros((16, 14), dtype=np.float32)
        actions[:, 0] = 0.001  # command +1 mm on the left world-x axis at each step
        actions[:, 6] = state["left_gripper"][0, 0, 0]
        actions[:, 13] = state["right_gripper"][0, 0, 0]
        return actions
    return infer
