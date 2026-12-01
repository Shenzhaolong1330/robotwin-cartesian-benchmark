# Environment variations and evaluation

Each task YAML specifies the two arms, cameras and controller before the scene is built. Use the same configuration for collection and replay. A custom policy can use that configuration on another seed, or run against a frozen scene panel for comparison.

| Change | Configuration and observable effect |
|---|---|
| Head camera geometry | Change the position offset, look-at point, yaw/pitch/roll, or vertical field of view. The scene inspector reads camera intrinsics, extrinsics and world poses from the simulator. |
| Robot bases | Translate the bases, adjust independent arm spacing, or specify the point the bases face. A fixed dual-arm body must preserve the separation encoded in its URDF. |
| Control timing | Set control and physics frequencies. Actual intervals depend on the simulator time step and the integer number of servo substeps. |
| Actuation | Change motion scale, delay, smoothing or joint drive gains. The collector records requests and executed commands separately. Gripper targets are absolute. |

For example, compare standard, raised camera and 40 ms smoothing for dual UR5 on the can task with `robotwin-bench list --panel pair900`. Inspect a single configuration:

```bash
python examples/inspect_variation.py --robotwin-root "$RW" --task move_can_pot \
  --config examples/data/franka-move-can-camera-left/input_config.yml \
  --seed 1930000030 --output runs/franka-camera.json
```

The output includes measured camera parameters, joint gains, the physics and servo clocks, and the calculated response of the action conditioner to a test pulse. The pulse is evaluated offline. To construct consistent control factors from physical units, use `robotwin_benchmark.variants.dynamics_profile`; for example, `smoothing_tau_s=0.040` denotes 40 ms. [Presets and configuration checksums](../configs/README.md)

## Panels

| Name | Settings | What is held fixed |
|---|---:|---|
| `historical-candidates` | 589 | Catalog of candidate task, body and environment settings |
| `historical-admitted` | 136 | Expert-screened subset of that catalog |
| `legacy55` | 55 | Geometric and control variation settings |
| `ood13` | 13 | Out-of-distribution settings, with their original cell indices |
| `pair900` | 3 | Dual UR5 moving a can, across three camera/controller conditions |
| `full7t` | 4 | Four held-out task–body combinations under the seven-task setup |

Each setting specifies 20 evaluation slots. Use the actual index printed by `robotwin-bench list --panel NAME`. For a panel run:

```bash
python scripts/run_panel.py --robotwin-root "$RW" --panel full7t \
  --cells 0,1 --slots 0-19 --policy examples/cartesian_policy.py:create \
  --out-dir runs/full7t-example
```

The example policy demonstrates the interface. Substitute your trained policy to measure task performance. The batch writes the frozen plan, per-slot results and a summary. Report successes over valid episodes, together with initialization errors and missing slots. Compare models on common valid scenes and policy seeds. Native success uses the simulator predicate; strict success uses the task-specific temporal rule where defined. A capped smoke test has its own diagnostic label.
