"""Versioned temporal task criteria; native predicates remain separate diagnostics."""

from collections import deque

import numpy as np

ACTORS = {
    "shake_bottle": ["bottle"],
    "move_can_pot": ["can", "pot"],
    "beat_block_hammer": ["hammer", "block"],
    "click_bell": ["bell"],
    "move_playingcard_away": ["playingcards"],
    "place_burger_fries": ["hamburg", "frenchfries", "tray"],
    "stack_blocks_three": ["block1", "block2", "block3"],
}


def snapshot(env, task, native):
    positions = {key: np.asarray(getattr(env, key).get_pose().p).tolist() for key in ACTORS[task]}
    actor = getattr(env, ACTORS[task][0])
    contacts = set()
    for contact in env.scene.get_contacts():
        a, b = [body.entity.name for body in contact.bodies]
        if a == actor.get_name() and b in env.robot.gripper_name:
            contacts.add(b)
        if b == actor.get_name() and a in env.robot.gripper_name:
            contacts.add(a)
    bell_evidence = {}
    if task == "click_bell":
        target = np.asarray(env.bell.get_contact_point(0)[:3])
        points = env.get_gripper_actor_contact_position("050_bell")
        bell_evidence = dict(
            bell_top_contact=any(
                np.all(np.abs(np.asarray(point)[:2] - target[:2]) < 0.025)
                and abs(float(point[2]) - target[2]) < 0.03
                for point in points
            ),
            bell_correct_gripper_closed=bool(env.check_arm_function()),
            bell_contact_positions=[np.asarray(point).tolist() for point in points],
            bell_target=target.tolist(),
        )
    return dict(
        **bell_evidence,
        native=bool(native()),
        positions=positions,
        gripper_contacts=len(contacts),
        closed=not (env.robot.is_left_gripper_open() and env.robot.is_right_gripper_open()),
    )


class StrictSuccess:
    version = "task_temporal_v2"

    def __init__(self, task, dt, initial):
        self.task, self.dt, self.initial = task, dt, initial
        self.history = deque(maxlen=max(2, int(np.ceil(1.0 / dt))))
        self.grasped_lift = False
        self.anchor_z = None
        self.direction = 0
        self.excursions = 0
        self.valid_shake_frames = 0
        self.native_seen = False
        self.impact_seen = False
        self.previous = initial
        self.success = False

    def update(self, sample):
        self.native_seen |= sample["native"]
        self.history.append(sample)
        task = self.task
        primary = ACTORS[task][0]
        pos = np.asarray(sample["positions"][primary])
        old = np.asarray(self.previous["positions"][primary])
        speed = np.linalg.norm(pos - old) / self.dt
        lifted = pos[2] > self.initial["positions"][primary][2] + 0.05
        held = sample["gripper_contacts"] >= 2 and sample["closed"]
        self.grasped_lift |= held and lifted
        if task == "shake_bottle":
            if held and lifted:
                self.valid_shake_frames += 1
                if self.anchor_z is None:
                    self.anchor_z = float(pos[2])
                delta = float(pos[2]) - self.anchor_z
                if abs(delta) >= 0.025:
                    direction = 1 if delta > 0 else -1
                    if not self.direction or direction != self.direction:
                        self.excursions += 1
                        self.direction = direction
                    self.anchor_z = float(pos[2])
            else:
                self.anchor_z = None
                self.direction = self.excursions = self.valid_shake_frames = 0
            self.success = (
                self.grasped_lift
                and held
                and lifted
                and self.excursions >= 6
                and self.valid_shake_frames * self.dt >= 0.5
            )
        elif task == "beat_block_hammer":
            self.impact_seen |= sample["native"] and speed > 0.03 and not self.previous["native"]
            self.success = self.impact_seen
        elif task == "click_bell":
            self.success = self.success or (
                not self.initial["native"]
                and sample["native"]
                and sample.get("bell_top_contact", False)
                and sample.get("bell_correct_gripper_closed", False)
            )
        elif len(self.history) == self.history.maxlen:
            stable = all(s["native"] for s in self.history)
            for actor in ACTORS[task]:
                xyz = np.asarray([s["positions"][actor] for s in self.history])
                stable &= np.linalg.norm(xyz.max(0) - xyz.min(0)) <= 0.01
                stable &= xyz[-1, 2] >= self.initial["positions"][actor][2] - 0.03
            if task == "move_can_pot":
                stable &= self.grasped_lift
            self.success = bool(stable and not self.initial["native"])
        self.previous = sample
        return bool(self.success)

    def evidence(self):
        return dict(
            version=self.version,
            strict_success=bool(self.success),
            native_seen=bool(self.native_seen),
            grasped_lift=bool(self.grasped_lift),
            shake_excursions=self.excursions,
            impact_seen=bool(self.impact_seen),
        )
