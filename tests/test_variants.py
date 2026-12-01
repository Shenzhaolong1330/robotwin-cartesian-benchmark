"""CPU regression checks for the conditioner's ordering and archived physical profiles."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import yaml

from robotwin_benchmark.variants import (
    ActionConditioner, apply_factor_overrides, dynamics_profile, focal_fovy, measure_timing,
)


PROJECT = Path(__file__).resolve().parents[1]


class VariantTests(unittest.TestCase):
    def test_conditioning_order_and_episode_reset(self):
        params = dict(control_delay_steps=1, action_smoothing_alpha=0.5, action_scale=0.8)
        cmd = np.zeros(14, dtype=np.float32)
        cmd[[0, 7]] = [1, -1]
        cmd[[6, 13]] = [0.2, 0.8]
        condition = ActionConditioner(params)
        first = condition(cmd)
        np.testing.assert_allclose(first[[0, 7, 6, 13]], [0, 0, 0.2, 0.8])
        next_cmd = cmd.copy()
        next_cmd[[0, 7, 6, 13]] = [0, 0, 1, 0]
        second = condition(next_cmd)
        third = condition(next_cmd)
        np.testing.assert_allclose(second[[0, 7, 6, 13]], [0.4, -0.4, 0.2, 0.8])
        np.testing.assert_allclose(third[[0, 7, 6, 13]], [0.2, -0.2, 1, 0])
        np.testing.assert_array_equal(ActionConditioner(params)(cmd), first)
        np.testing.assert_allclose(cmd[[0, 7, 6, 13]], [1, -1, 0.2, 0.8])

    def test_geometry_and_drive_config_are_copied(self):
        body = dict(robot_pose=[[0, -0.6, 0, 1, 0, 0, 0]], joint_stiffness=200,
                    joint_damping=50, static_camera_list=[
                        dict(name="head_camera", position=[0, -1, 1], forward=[0,1,0], left=[-1,0,0]),
                        dict(name="front_camera", position=[-2,0,1])])
        args = dict(camera={}, left_embodiment_config=body, right_embodiment_config=body,
                    dual_arm_embodied=False, factor_overrides=dict(
                        head_camera_position_offset_m=[0,0.2,0], head_camera_look_at_xyz_m=[0,0,1],
                        head_camera_fovy_deg=42, dual_arm_base_distance_m=0.51, physics_hz=240,
                        robot_base_translation_xyz_m=[0.08,0,0], controller_gain_scale=4))
        out = apply_factor_overrides(args)
        for side in ("left", "right"):
            resolved = out[f"{side}_embodiment_config"]
            head, front = resolved["static_camera_list"]
            np.testing.assert_allclose(head["position"], [0,-0.8,1])
            np.testing.assert_allclose(head["forward"], [0,1,0])
            np.testing.assert_allclose(head["left"], [-1,0,0])
            np.testing.assert_allclose(front["position"], [-2,0,1])
            self.assertEqual((resolved["joint_stiffness"],resolved["joint_damping"]), (800,100))
            self.assertEqual(resolved["robot_pose"][0][:3], [0.08,-0.6,0])
        self.assertEqual(out["embodiment_dis"], 0.51)
        self.assertEqual(out["camera"]["head_camera_fovy_deg"],42)
        self.assertEqual(body["joint_stiffness"],200)
        with self.assertRaisesRegex(ValueError, "fixed dual-arm"):
            apply_factor_overrides(dict(args,dual_arm_embodied=True))

    def test_nominal_vs_measured_clock(self):
        class Scene:
            def get_timestep(self):
                return 0.004

        request = dynamics_profile(control_hz=30, delay_seconds=0.064, smoothing_tau_s=0.040)
        self.assertEqual(request["ee_servo_steps"],8)
        self.assertEqual(request["control_delay_steps"],2)
        self.assertAlmostEqual(request["action_smoothing_alpha"],0.5654017914929217)
        measured = measure_timing(Scene(), dict(timestep=1/240,ee_servo_steps=8))
        self.assertEqual(measured["actual_control_hz"],31.25)
        self.assertEqual(measured["requested_physics_timestep_s"],1/240)
        self.assertEqual(measured["full_command_interval_s"],0.032)
        self.assertAlmostEqual(focal_fovy(37,0.85),42.97332056557708)

    def test_presets_match_portable_sha_and_archived_dynamics(self):
        root = PROJECT / "configs" / "variants"
        manifest = json.loads((root / "checksums.json").read_text())
        for path in sorted(root.rglob("*.yml")):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             manifest[path.relative_to(PROJECT).as_posix()])
        for path in (root/"dynamics").glob("*.yml"):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))["factor_overrides"]
            result = dynamics_profile(**{k:raw[k] for k in (
                "physics_hz", "control_hz", "delay_seconds", "smoothing_tau_s",
                "controller_gain_scale","action_scale")})
            for k,v in raw.items():
                if k != "record_timestamps":
                    self.assertAlmostEqual(result[k],v,msg=f"{path.name}/{k}")

    def test_frozen_panels(self):
        for suite, count in (("legacy55",55),("ood13",13)):
            path = PROJECT / "configs" / "variants" / suite / "panel.json"
            cells = json.loads(path.read_text())["cells"]
            self.assertEqual(len(cells),count)
            self.assertEqual(len({(c["index"],c["task"],c["body"]) for c in cells}),count)
            self.assertEqual(len({seed for cell in cells for seed in cell["evaluation_seeds"]}),20*count)
            for cell in cells:
                self.assertEqual(len(cell["policy_seeds"]),20)
                data = (PROJECT/cell["config"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(),cell["config_sha256"])


if __name__ == "__main__":
    unittest.main()

