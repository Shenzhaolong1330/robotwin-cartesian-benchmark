from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import sapien.core as sapien
from mplib import Pose as MplibPose
from scipy.spatial.transform import Rotation as R

from .planner import MplibPlanner


ArmTag = Literal['left', 'right']


def wxyz_to_xyzw(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64)
    return np.concatenate([quat_wxyz[..., 1:4], quat_wxyz[..., 0:1]], axis=-1)


def xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    quat_xyzw = np.asarray(quat_xyzw, dtype=np.float64)
    return np.concatenate([quat_xyzw[..., 3:4], quat_xyzw[..., 0:3]], axis=-1)


def normalize_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64)
    norm = np.linalg.norm(quat_wxyz)
    if norm < 1e-12:
        raise ValueError('Quaternion norm is near zero')
    return quat_wxyz / norm


def quat_wxyz_to_rot(quat_wxyz: np.ndarray) -> R:
    return R.from_quat(wxyz_to_xyzw(normalize_quat_wxyz(quat_wxyz)))


def rot_to_quat_wxyz(rot: R) -> np.ndarray:
    return xyzw_to_wxyz(rot.as_quat())


def clip_vec(vec: np.ndarray, max_norm: float) -> tuple[np.ndarray, bool]:
    vec = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if max_norm <= 0 or norm <= max_norm or norm < 1e-12:
        return vec, False
    return vec * (max_norm / norm), True


def pose_error(target_wxyz: np.ndarray, actual_wxyz: np.ndarray) -> tuple[float, float]:
    target_wxyz = np.asarray(target_wxyz, dtype=np.float64)
    actual_wxyz = np.asarray(actual_wxyz, dtype=np.float64)
    pos_err = float(np.linalg.norm(target_wxyz[:3] - actual_wxyz[:3]))
    target_rot = quat_wxyz_to_rot(target_wxyz[3:7])
    actual_rot = quat_wxyz_to_rot(actual_wxyz[3:7])
    rot_err = float((target_rot * actual_rot.inv()).magnitude())
    return pos_err, rot_err


def apply_world_delta(
    pose_wxyz: np.ndarray,
    delta_pos: np.ndarray,
    delta_rotvec: np.ndarray,
    max_delta_pos: float | None = None,
    max_delta_rot: float | None = None,
) -> tuple[np.ndarray, dict[str, bool]]:
    pose_wxyz = np.asarray(pose_wxyz, dtype=np.float64)
    delta_pos = np.asarray(delta_pos, dtype=np.float64)
    delta_rotvec = np.asarray(delta_rotvec, dtype=np.float64)
    info = {'pos_clipped': False, 'rot_clipped': False}
    if max_delta_pos is not None:
        delta_pos, info['pos_clipped'] = clip_vec(delta_pos, max_delta_pos)
    if max_delta_rot is not None:
        delta_rotvec, info['rot_clipped'] = clip_vec(delta_rotvec, max_delta_rot)

    current_rot = quat_wxyz_to_rot(pose_wxyz[3:7])
    target_rot = R.from_rotvec(delta_rotvec) * current_rot
    target_pose = pose_wxyz.copy()
    target_pose[:3] = target_pose[:3] + delta_pos
    target_pose[3:7] = rot_to_quat_wxyz(target_rot)
    return target_pose.astype(np.float32), info


def step_toward_pose(
    current_wxyz: np.ndarray,
    target_wxyz: np.ndarray,
    fraction: float,
    max_pos_step: float,
    max_rot_step: float,
) -> tuple[np.ndarray, dict[str, bool]]:
    current_wxyz = np.asarray(current_wxyz, dtype=np.float64)
    target_wxyz = np.asarray(target_wxyz, dtype=np.float64)
    fraction = float(np.clip(fraction, 0.0, 1.0))

    step_pos, pos_clipped = clip_vec((target_wxyz[:3] - current_wxyz[:3]) * fraction, max_pos_step)
    current_rot = quat_wxyz_to_rot(current_wxyz[3:7])
    target_rot = quat_wxyz_to_rot(target_wxyz[3:7])
    delta_rotvec = (target_rot * current_rot.inv()).as_rotvec() * fraction
    step_rotvec, rot_clipped = clip_vec(delta_rotvec, max_rot_step)

    next_pose = current_wxyz.copy()
    next_pose[:3] = current_wxyz[:3] + step_pos
    next_pose[3:7] = rot_to_quat_wxyz(R.from_rotvec(step_rotvec) * current_rot)
    return next_pose.astype(np.float32), {'pos_clipped': pos_clipped, 'rot_clipped': rot_clipped}


@dataclass
class ArmContext:
    arm_tag: ArmTag
    entity: object
    mplib_planner: object
    raw_ik_planner: object
    pinocchio_model: object
    link_index: int
    active_qmask: np.ndarray
    joint_to_link_pos: np.ndarray
    joint_to_link_quat: np.ndarray
    arm_joint_names: list[str]
    active_joint_names: list[str]
    arm_indices: list[int]


class EEServoController:
    # Closed-loop EE servo executor built on RoboTwin URDF/SAPIEN/mplib.

    def __init__(self, task_env):
        self.env = task_env
        self.robot = task_env.robot
        self._contexts: dict[str, ArmContext] = {}
        self._commanded_targets: dict[str, np.ndarray] = {}

    @property
    def servo_steps(self) -> int:
        return int(max(1, getattr(self.env, 'ee_servo_steps', 10)))

    @property
    def max_delta_pos(self) -> float:
        return float(getattr(self.env, 'ee_servo_max_delta_pos', 0.05))

    @property
    def max_delta_rot(self) -> float:
        return float(getattr(self.env, 'ee_servo_max_delta_rot', 0.35))

    @property
    def max_joint_step(self) -> float:
        return float(getattr(self.env, 'ee_servo_max_joint_step', 0.08))

    @property
    def max_joint_velocity(self) -> float:
        return float(getattr(self.env, 'ee_servo_max_joint_velocity', 20.0))

    @property
    def ik_threshold(self) -> float:
        return float(getattr(self.env, 'ee_servo_ik_threshold', 0.003))

    @property
    def ik_n_init_qpos(self) -> int:
        return int(max(0, getattr(self.env, 'ee_servo_ik_n_init_qpos', 4)))

    @property
    def hold_pos_eps(self) -> float:
        return float(getattr(self.env, 'ee_servo_hold_pos_eps', 1e-5))

    @property
    def hold_rot_eps(self) -> float:
        return float(getattr(self.env, 'ee_servo_hold_rot_eps', 1e-4))

    @property
    def delta_base(self) -> str:
        mode = str(getattr(self.env, 'ee_servo_delta_base', 'commanded'))
        if mode not in ('commanded', 'live'):
            raise ValueError(f'Unsupported ee_servo_delta_base: {mode}')
        return mode

    def take_action(self, action: np.ndarray, action_type: str) -> dict:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_type == 'ee_delta_servo':
            targets, grippers, parse_info = self._parse_delta_action(action)
        elif action_type == 'ee_servo':
            targets, grippers, parse_info = self._parse_absolute_action(action)
        else:
            raise ValueError(f'Unsupported EE servo action_type: {action_type}')

        info = {
            'action_type': action_type,
            'servo_steps': self.servo_steps,
            'success': False,
            'left': {'ik_success': 0, 'ik_fail': 0, 'pos_clipped': 0, 'rot_clipped': 0, 'joint_clipped': 0},
            'right': {'ik_success': 0, 'ik_fail': 0, 'pos_clipped': 0, 'rot_clipped': 0, 'joint_clipped': 0},
            'parse': parse_info,
            'mean_target_pos_err': '',
            'max_target_pos_err': '',
            'mean_target_rot_err_rad': '',
            'max_target_rot_err_rad': '',
        }
        pos_errs: list[float] = []
        rot_errs: list[float] = []
        start_grippers = {
            'left': float(self.robot.get_left_gripper_val()),
            'right': float(self.robot.get_right_gripper_val()),
        }

        for step_idx in range(self.servo_steps):
            remaining = self.servo_steps - step_idx
            fraction = 1.0 / float(max(1, remaining))
            alpha = float(step_idx + 1) / float(self.servo_steps)
            for arm_tag in ('left', 'right'):
                live_pose = self._get_live_pose(arm_tag)
                subtarget, step_info = step_toward_pose(
                    live_pose,
                    targets[arm_tag],
                    fraction,
                    self.max_delta_pos / float(self.servo_steps),
                    self.max_delta_rot / float(self.servo_steps),
                )
                info[arm_tag]['pos_clipped'] += int(step_info['pos_clipped'])
                info[arm_tag]['rot_clipped'] += int(step_info['rot_clipped'])
                driven = self._drive_arm_to_pose(arm_tag, subtarget)
                if driven['status'] == 'Success':
                    info[arm_tag]['ik_success'] += 1
                    info[arm_tag]['joint_clipped'] += int(driven['joint_clipped'])
                else:
                    info[arm_tag]['ik_fail'] += 1

                gripper = start_grippers[arm_tag] + alpha * (grippers[arm_tag] - start_grippers[arm_tag])
                self.robot.set_gripper(gripper, arm_tag)

            self.env.scene.step()
            self.env._update_render()

            for arm_tag in ('left', 'right'):
                pos_err, rot_err = pose_error(targets[arm_tag], self._get_live_pose(arm_tag))
                pos_errs.append(pos_err)
                rot_errs.append(rot_err)

            if self.env.check_success():
                info['success'] = True
                break

        if pos_errs:
            info['mean_target_pos_err'] = float(np.mean(pos_errs))
            info['max_target_pos_err'] = float(np.max(pos_errs))
        if rot_errs:
            info['mean_target_rot_err_rad'] = float(np.mean(rot_errs))
            info['max_target_rot_err_rad'] = float(np.max(rot_errs))
        return info

    def _parse_delta_action(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float], dict]:
        if action.shape[0] != 14:
            raise ValueError(f'ee_delta_servo expects 14-D action, got {action.shape}')
        if not np.all(np.isfinite(action)):
            raise ValueError(f'ee_delta_servo action has non-finite values: {action}')

        left_base = self._delta_base_pose('left')
        right_base = self._delta_base_pose('right')
        left_target, left_info = apply_world_delta(
            left_base,
            action[0:3],
            action[3:6],
            max_delta_pos=self.max_delta_pos,
            max_delta_rot=self.max_delta_rot,
        )
        right_target, right_info = apply_world_delta(
            right_base,
            action[7:10],
            action[10:13],
            max_delta_pos=self.max_delta_pos,
            max_delta_rot=self.max_delta_rot,
        )
        self._commanded_targets['left'] = left_target.copy()
        self._commanded_targets['right'] = right_target.copy()
        return (
            {'left': left_target, 'right': right_target},
            {'left': float(np.clip(action[6], 0.0, 1.0)), 'right': float(np.clip(action[13], 0.0, 1.0))},
            {'left': left_info, 'right': right_info},
        )

    def _delta_base_pose(self, arm_tag: ArmTag) -> np.ndarray:
        live_pose = self._get_live_pose(arm_tag)
        if self.delta_base == 'live':
            self._commanded_targets[arm_tag] = live_pose.copy()
            return live_pose
        if arm_tag not in self._commanded_targets:
            self._commanded_targets[arm_tag] = live_pose.copy()
        return self._commanded_targets[arm_tag]

    def _parse_absolute_action(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float], dict]:
        if action.shape[0] != 16:
            raise ValueError(f'ee_servo expects 16-D action, got {action.shape}')
        if not np.all(np.isfinite(action)):
            raise ValueError(f'ee_servo action has non-finite values: {action}')

        left_target = action[0:7].astype(np.float32).copy()
        right_target = action[8:15].astype(np.float32).copy()
        left_target[3:7] = normalize_quat_wxyz(left_target[3:7]).astype(np.float32)
        right_target[3:7] = normalize_quat_wxyz(right_target[3:7]).astype(np.float32)
        left_target, left_info = self._clip_absolute_target('left', left_target)
        right_target, right_info = self._clip_absolute_target('right', right_target)
        self._commanded_targets['left'] = left_target.copy()
        self._commanded_targets['right'] = right_target.copy()
        return (
            {'left': left_target, 'right': right_target},
            {'left': float(np.clip(action[7], 0.0, 1.0)), 'right': float(np.clip(action[15], 0.0, 1.0))},
            {'left': left_info, 'right': right_info},
        )

    def _clip_absolute_target(self, arm_tag: ArmTag, target: np.ndarray) -> tuple[np.ndarray, dict[str, bool]]:
        live = self._get_live_pose(arm_tag)
        delta_pos = target[:3] - live[:3]
        live_rot = quat_wxyz_to_rot(live[3:7])
        target_rot = quat_wxyz_to_rot(target[3:7])
        delta_rotvec = (target_rot * live_rot.inv()).as_rotvec()
        return apply_world_delta(
            live,
            delta_pos,
            delta_rotvec,
            max_delta_pos=self.max_delta_pos,
            max_delta_rot=self.max_delta_rot,
        )

    def _drive_arm_to_pose(self, arm_tag: ArmTag, target_pose_wxyz: np.ndarray) -> dict:
        current_pos_err, current_rot_err = pose_error(target_pose_wxyz, self._get_live_pose(arm_tag))
        if current_pos_err < self.hold_pos_eps and current_rot_err < self.hold_rot_eps:
            return {'status': 'Success', 'joint_clipped': False, 'held': True}
        ctx = self._context(arm_tag)
        start_qpos = np.asarray(ctx.entity.get_qpos(), dtype=np.float64)
        target_endlink_pose = self._target_to_mplib_pose(ctx, target_pose_wxyz)
        status, q_goal = self._solve_ik(ctx, target_endlink_pose, start_qpos)
        if status != 'Success' or q_goal is None:
            return {'status': status}

        q_goal = np.asarray(q_goal, dtype=np.float64)
        if q_goal.shape[0] == len(ctx.arm_indices):
            current_arm = start_qpos[ctx.arm_indices]
            target_arm = q_goal
        else:
            current_arm = start_qpos[ctx.arm_indices]
            target_arm = q_goal[ctx.arm_indices]

        q_delta = target_arm - current_arm
        clipped_delta = np.clip(q_delta, -self.max_joint_step, self.max_joint_step)
        joint_clipped = bool(np.any(np.abs(clipped_delta - q_delta) > 1e-8))
        q_cmd = current_arm + clipped_delta
        velocity = np.clip(clipped_delta * 250.0, -self.max_joint_velocity, self.max_joint_velocity)
        self.robot.set_arm_joints(q_cmd, velocity, arm_tag)
        return {'status': 'Success', 'joint_clipped': joint_clipped}

    def _target_to_mplib_pose(self, ctx: ArmContext, target_pose_wxyz: np.ndarray):
        arm_tag = ctx.arm_tag
        target_pose_wxyz = np.asarray(target_pose_wxyz, dtype=np.float64)
        gripper_bias = self.robot.left_gripper_bias if arm_tag == 'left' else self.robot.right_gripper_bias
        delta_matrix = self.robot.left_delta_matrix if arm_tag == 'left' else self.robot.right_delta_matrix
        global_trans_matrix = self.robot.left_global_trans_matrix if arm_tag == 'left' else self.robot.right_global_trans_matrix
        target_rot = quat_wxyz_to_rot(target_pose_wxyz[3:7]).as_matrix()
        joint_rot = R.from_matrix(target_rot @ np.linalg.inv(delta_matrix) @ np.linalg.inv(global_trans_matrix))
        dis = gripper_bias - 0.12
        joint_pos = target_pose_wxyz[:3] - target_rot @ np.array([dis, 0.0, 0.0], dtype=np.float64)
        rel_rot = quat_wxyz_to_rot(ctx.joint_to_link_quat)
        link_pos = joint_pos + joint_rot.apply(ctx.joint_to_link_pos)
        link_quat = rot_to_quat_wxyz(joint_rot * rel_rot)
        return sapien.Pose(link_pos, link_quat)

    def _to_mplib_pose(self, pose):
        if hasattr(pose, 'distance'):
            return pose
        return MplibPose(
            p=np.asarray(pose.p, dtype=np.float64),
            q=np.asarray(pose.q, dtype=np.float64),
        )

    def _solve_ik(self, ctx: ArmContext, target_endlink_pose, start_qpos: np.ndarray):
        base_target_pose = self._world_to_articulation_base_pose(ctx, target_endlink_pose)
        q_goal, success, _error = ctx.pinocchio_model.compute_inverse_kinematics(
            ctx.link_index,
            base_target_pose,
            initial_qpos=start_qpos,
            active_qmask=ctx.active_qmask,
            eps=self.ik_threshold,
            max_iterations=int(getattr(self.env, 'ee_servo_pinocchio_max_iterations', 100)),
            dt=float(getattr(self.env, 'ee_servo_pinocchio_dt', 0.1)),
            damp=float(getattr(self.env, 'ee_servo_pinocchio_damp', 1e-6)),
        )
        if success:
            return 'Success', q_goal

        mplib_target_pose = self._to_mplib_pose(target_endlink_pose)
        status, q_goal = ctx.mplib_planner.planner.IK(
            mplib_target_pose,
            start_qpos,
            n_init_qpos=self.ik_n_init_qpos,
            threshold=self.ik_threshold,
            return_closest=True,
            verbose=False,
        )
        if status == 'Success' and q_goal is not None:
            return status, q_goal
        if ctx.raw_ik_planner is None:
            ctx.raw_ik_planner = self._make_raw_ik_planner(ctx.arm_tag)
        return ctx.raw_ik_planner.IK(
            mplib_target_pose,
            start_qpos,
            n_init_qpos=self.ik_n_init_qpos,
            threshold=self.ik_threshold,
            return_closest=True,
            verbose=False,
        )

    def _world_to_articulation_base_pose(self, ctx: ArmContext, world_pose):
        base_pose = ctx.entity.get_root_pose()
        base_rot = quat_wxyz_to_rot(np.asarray(base_pose.q, dtype=np.float64))
        world_rot = quat_wxyz_to_rot(np.asarray(world_pose.q, dtype=np.float64))
        rel_pos = base_rot.inv().apply(np.asarray(world_pose.p, dtype=np.float64) - np.asarray(base_pose.p, dtype=np.float64))
        rel_rot = base_rot.inv() * world_rot
        return sapien.Pose(rel_pos, rot_to_quat_wxyz(rel_rot))

    def _make_raw_ik_planner(self, arm_tag: ArmTag):
        if arm_tag == 'left':
            helper = MplibPlanner(
                self.robot.left_urdf_path,
                self.robot.left_srdf_path,
                self.robot.left_move_group,
                self.robot.left_entity_origion_pose,
                self.robot.left_entity,
                self.robot.left_planner_type,
                scene=None,
            )
        else:
            helper = MplibPlanner(
                self.robot.right_urdf_path,
                self.robot.right_srdf_path,
                self.robot.right_move_group,
                self.robot.right_entity_origion_pose,
                self.robot.right_entity,
                self.robot.right_planner_type,
                scene=None,
            )
        return helper.planner

    def _context(self, arm_tag: ArmTag) -> ArmContext:
        if arm_tag in self._contexts:
            return self._contexts[arm_tag]
        entity = self.robot.left_entity if arm_tag == 'left' else self.robot.right_entity
        mplib_planner = self.robot.left_mplib_planner if arm_tag == 'left' else self.robot.right_mplib_planner
        arm_joint_names = self.robot.left_arm_joints_name if arm_tag == 'left' else self.robot.right_arm_joints_name
        active_joint_names = [joint.get_name() for joint in entity.get_active_joints()]
        missing = [name for name in arm_joint_names if name not in active_joint_names]
        if missing:
            raise ValueError(f'{arm_tag} arm joints missing from active joints: {missing}')
        if not hasattr(mplib_planner, 'planner') or not hasattr(mplib_planner.planner, 'IK'):
            raise ValueError(f'{arm_tag} mplib planner does not expose IK')
        raw_ik_planner = None
        pinocchio_model = entity.create_pinocchio_model()
        link_names = [link.get_name() for link in entity.get_links()]
        move_group = self.robot.left_move_group if arm_tag == 'left' else self.robot.right_move_group
        if move_group not in link_names:
            raise ValueError(f'{arm_tag} move_group link missing from articulation links: {move_group}')
        link_index = link_names.index(move_group)
        move_group_link = entity.get_links()[link_index]
        ee_joint = self.robot.left_ee if arm_tag == 'left' else self.robot.right_ee
        joint_pose = ee_joint.global_pose
        link_pose = move_group_link.get_pose()
        joint_rot = quat_wxyz_to_rot(np.asarray(joint_pose.q, dtype=np.float64))
        link_rot = quat_wxyz_to_rot(np.asarray(link_pose.q, dtype=np.float64))
        joint_to_link_pos = joint_rot.inv().apply(np.asarray(link_pose.p, dtype=np.float64) - np.asarray(joint_pose.p, dtype=np.float64))
        joint_to_link_quat = rot_to_quat_wxyz(joint_rot.inv() * link_rot)
        active_qmask = np.zeros(len(active_joint_names), dtype=np.int32)
        active_qmask[[active_joint_names.index(name) for name in arm_joint_names]] = 1
        ctx = ArmContext(
            arm_tag=arm_tag,
            entity=entity,
            mplib_planner=mplib_planner,
            raw_ik_planner=raw_ik_planner,
            pinocchio_model=pinocchio_model,
            link_index=link_index,
            active_qmask=active_qmask,
            joint_to_link_pos=joint_to_link_pos,
            joint_to_link_quat=joint_to_link_quat,
            arm_joint_names=list(arm_joint_names),
            active_joint_names=active_joint_names,
            arm_indices=[active_joint_names.index(name) for name in arm_joint_names],
        )
        self._contexts[arm_tag] = ctx
        return ctx

    def _get_live_pose(self, arm_tag: ArmTag) -> np.ndarray:
        if arm_tag == 'left':
            return np.asarray(self.robot.get_left_ee_pose(), dtype=np.float32)
        return np.asarray(self.robot.get_right_ee_pose(), dtype=np.float32)
