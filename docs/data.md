# Data collection and replay

A clean video tells you what the expert did. An imitation-learning sample must also specify the action that belongs to that observation. This collector keeps the expert’s next absolute target and the robot’s measured pose distinct throughout collection.

| Stage | What happens | Acceptance condition |
|---|---|---|
| Expert plan | Plan a native expert trajectory for one seed and save its joint path. | The planner and native task both report success. |
| Recorded expert | Replay the joint path and record the two end-effector poses and grippers. | The joint replay succeeds and yields a complete sequence of targets. |
| Cartesian demonstration | In a reset scene, compute each request from the current measured pose to the expert’s next absolute target. Save the three images, the live state, the request and the command after conditioning. | The Cartesian rollout satisfies the native task predicate. |
| Independent replay | Recreate the scene at the same seed. Feed the saved executed commands straight into the Cartesian servo, preserving their order. | The new rollout independently satisfies the same predicate. |

A successful seed produces `episode.hdf5`, `input_config.yml` and `receipt.json`. A rejected seed records the failed stage and reason. The two [examples](../examples/data) include the original expert target arrays under `raw/targets.hdf5`. The GIFs use frames from stage three. Independent replay tests task completion. Variation across simulator builds and hardware can affect intermediate motion or a later close call.

## What one training sample contains

| HDF5 field | Meaning |
|---|---|
| `observations/images/{cam_high,cam_right_wrist,cam_left_wrist}` | Three synchronized uint8 RGB arrays, each `T × 96 × 96 × 3`. |
| `observations/qpos` | Measured Cartesian state at the start of a step, `T × 14`. The stored field name is retained for loader compatibility. |
| `action` | Requested Cartesian displacement and next gripper target, `T × 14`. Train the policy on this field. |
| `observations/executed_action` | Command actually sent after scaling, delay and smoothing, `T × 14`. Replay this field directly to apply conditioning exactly once. |
| `observations/timestamp` | Seconds on the nominal control grid. The `measured_servo_timing` attribute gives the simulator clock and effective step interval. |

`training_sample(path, index, horizon=16)` returns the current image dictionary, state and instruction, plus a padded action chunk and a Boolean validity mask. The package uses the recorded rotation convention and camera order in both training and rollout.

## Collect several seeds

```bash
python scripts/collect_seeds.py --robotwin-root "$RW" --task click_bell \
  --config examples/data/dual-ur5-click-bell/input_config.yml \
  --instruction "Click the top of the bell with the robot gripper." \
  --start-seed 800370000 --attempts 30 --episodes 10 --output runs/bell-training
```

Each seed runs in a separate process. `manifest.json` lists accepted episodes with relative paths and digests. Inspect individual receipts when fewer than ten pass. To replay a newly collected episode, point `python -m robotwin_benchmark.replay` at its HDF5 with `--robotwin-root "$RW" --episode`. Two example receipts can be read directly: [bell](../examples/data/dual-ur5-click-bell/receipt.json) and [can](../examples/data/franka-move-can-camera-left/receipt.json).
