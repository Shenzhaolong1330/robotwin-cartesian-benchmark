<h1 align="center">RoboTwin Cartesian Benchmark</h1>

<p align="center"><strong>Cartesian demonstrations for cross-embodiment robot learning</strong></p>

<p align="center">
  <a href="README.zh-CN.md">简体中文</a> · <a href="#read-a-demonstration-on-cpu">Quick start</a> · <a href="examples/data">Examples</a> · <a href="#real-robot-data-collection">Real-robot collection</a>
</p>

We built this benchmark to study how robot morphology and differences in dynamic response affect policy learning. It collects dual-arm demonstrations in RoboTwin using the Cartesian controller the policy will use at deployment. Reuse expert trajectories as references, check the resulting commands in a fresh scene, and study how different robots respond to the same action.

## Demonstrations

| Ring the bell · dual UR5 | Move the can beside the pot · dual Franka |
|:---:|:---:|
| ![A pair of UR5 arms rings a tabletop bell, shown from the head and wrist cameras](docs/media/dual-ur5-bell.gif) | ![A pair of Franka arms moves a can beside a pot, shown from three synchronized cameras](docs/media/dual-franka-can.gif) |
| 34 Cartesian steps · 25 Hz nominal | 148 Cartesian steps · 30 Hz nominal |

The GIFs show the **recorded demonstrations**. Each also passed an independent replay of its saved commands in a fresh scene. Both trajectories, their camera frames, configurations and acceptance records are included in [examples/data](examples/data).

## Real-robot data collection

> [!NOTE]
> This simulator follows the same data-collection principle as our real-robot teleoperation setup. We pair the observation before a command with the requested end-effector motion and record the robot's response in subsequent observations. In RoboTwin, the scripted expert supplies the reference trajectory for this process. [Dual-arm teleoperation · X-embodiment](https://github.com/Shenzhaolong1330/dual_arm_teleop/tree/X-embodiment)

## From a waypoint to an executable action

Picture a ruler running down toward the bell. A higher reading means the gripper is closer to the bell. Suppose the original joint replay recorded the expert at **90 → 100 → 110 → 120 mm**. Now follow those waypoints with the Cartesian servo the policy will use. The numbers below are illustrative, with each request sent straight to the servo.

1. **Read where the gripper ended up.** Starting at 90 mm, request +10 mm. In the bell setup, the joint drives have about 40 ms of simulation time to move the arm toward its target. If the gripper moves only 6 mm before the next reading, it is at **96 mm**, 4 mm behind the expert.
2. **Copying the expert's displacement can compound the error.** The expert moves from 100 to 110 mm next. Copying that +10 mm displacement from our current position of 96 mm aims for **106 mm**. Even if the arm moves the full 10 mm, it is still 4 mm behind. If it moves only 6 mm again, the gap grows to **8 mm**.
3. **Measure again before issuing the next command.** Starting at 96 mm, the collector requests **+14 mm** to reach the expert's next waypoint at 110 mm. If the following observation reads 104 mm, the **actual movement was 104 − 96 = 8 mm**. With 120 mm as the next waypoint, the collector requests +16 mm from 104 mm. That includes the expert's next 10 mm plus the 6 mm we still need to make up.

### The control loop during collection

```mermaid
flowchart TD
    R["Expert's next absolute EE pose"] --> E["Compute delta from current EE pose"]
    E -->|"action · requested delta"| C["Command processing: scale, delay, smooth"]
    C -->|"executed_action · servo input"| S["Fixed-step servo: limits and local IK"]
    S -->|"Joint drive targets"| P["RoboTwin physics: robot drives and object contact"]
    P --> O["Next observation: RGB and measured EE pose"]
    O -.->|"Feedback for the next command"| E

    classDef reference fill:#e8f2ff,stroke:#4a79ba,color:#142c4a
    classDef control fill:#fff2dd,stroke:#a56523,color:#422706
    classDef feedback fill:#e5f6ef,stroke:#42816a,color:#153d32
    class R,E reference
    class C,S control
    class P,O feedback
```

Each HDF5 row stores the observation before the command, the requested action (`action`), and the processed command sent to the servo (`observations/executed_action`). The next observation shows how the robot moved. The policy learns to predict the request from its observations. For replay, the collector rebuilds the scene with the same robot, settings, and seed, then sends the stored servo inputs directly. It accepts the demonstration if the task succeeds again. [Data and replay details](docs/data.md)

## How this differs from upstream RoboTwin

| Control path | Where the action label comes from | What execution does |
|---|---|---|
| **Upstream joint (`qpos`)** | The next sampled joint position targets from the expert's drives. | Times the joint trajectory and executes it on the selected embodiment. |
| **Upstream absolute EE (`ee`)** | The next sampled **achieved** end-effector pose, used as an absolute target. | Plans a joint trajectory to each absolute pose. Command duration in simulation follows the planned trajectory. |
| **This benchmark (`ee_delta_servo`)** | A new command computed from the **live pose in the collection rollout** to the expert's next waypoint. | Tracks the target within a configured physics-step budget. The commanded input is saved and tested in a fresh replay. |

The upstream collector verifies the cached expert joint path. Its dataset can provide either joint or EE labels from that recording. This benchmark uses the EE samples as waypoints and collects an additional rollout under the same Cartesian controller used for policy evaluation. [Upstream collection](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/scripts/collect_data.py#L268-L294) · [Upstream label export](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/utils/pkl2hdf5.py#L147-L171)

## When to use this toolkit

- **Train one policy on demonstrations from several robots.** Each arm uses the same world-frame action format: three translation components, a three-component rotation vector, and an absolute gripper target. Both arms together use 14 values, so UR5 and Franka demonstrations can share the same action interface even though their joint layouts differ. [Action conventions](docs/policy.md)
- **Collect demonstrations for the controller you will deploy.** If the original data tells you where the expert's hands went and your policy will output fixed-rate pose increments, use those poses as waypoints. Run them through the deployment servo, record its inputs and the corresponding observations, and check task completion in a fresh replay.
- **Study how controller settings affect behavior.** Hold the scene and action sequence fixed while varying control rate, command delay, or smoothing. Two robots can receive the same “move down 10 mm” command and end the step at different positions because of their drives, inertia, and contact with the object. The observations before and after each command carry information about those dynamics under the chosen control settings. [Controller and scene settings](docs/variations.md)

The bundled demonstrations verify collection and task-level replay on dual UR5 and dual Franka setups. The benefits of joint training and transfer across embodiments need to be measured with trained policies.

## Read a demonstration on CPU

From the repository root, use Python 3.10 or later. This path needs no simulator.

```bash
python -m pip install -e .
python -m robotwin_benchmark.dataset examples/data/dual-ur5-click-bell/episode.hdf5
```

The reader reports `34` frames and `has_executed_action: true`. To get one observation and a training target:

```python
from robotwin_benchmark.dataset import training_sample

sample = training_sample("examples/data/dual-ur5-click-bell/episode.hdf5", index=0, horizon=16)
print(sample["state"].shape, sample["action"].shape)  # (14,), (16, 14)
print(sample["images"]["cam_high"].shape)             # (96, 96, 3)
```

## Replay it in RoboTwin

Use the Python environment of a working Linux RoboTwin 2 installation with SAPIEN, MPlib, cuRobo, OpenCV and the task assets. The example layout puts the RoboTwin checkout next to this repository. The preparation script makes a separate run directory and links to your installed assets. Keep those assets available while it runs.

```bash
python -m pip install --no-build-isolation --no-deps -e .
export RW_SOURCE=../RoboTwin
export RW=../RoboTwin-cartesian
python scripts/prepare_target.py --source "$RW_SOURCE" --output "$RW"
python -m robotwin_benchmark.replay --robotwin-root "$RW" \
  --episode examples/data/dual-ur5-click-bell/episode.hdf5
```

The replay reads the seed, instruction, configuration digest and executed actions attached to the episode. Start with the bell when porting to a new checkout. A change in assets, controller timing or physics can affect the result. [Installation and compatibility](docs/setup.md)

## Collect data or run a model

Collect a fresh bell demonstration. Each collection run writes to a new output directory.

```bash
robotwin-collect --robotwin-root "$RW" --task click_bell \
  --config examples/data/dual-ur5-click-bell/input_config.yml \
  --instruction "Click the top of the bell with the robot gripper." \
  --seed 800370000 --output runs/bell-demo
```

Run the example policy on one frozen scene. It moves the left arm by 1 mm along world x on each step and keeps both grippers at their current opening. Ten steps are enough to check the model connection.

```bash
robotwin-bench run --robotwin-root "$RW" --panel pair900 --cell 0 --slot 0 \
  --policy examples/cartesian_policy.py:create --max-steps 10 --output runs/policy-check.json
```

To connect your model, replace `examples/cartesian_policy.py:create` with your Python policy factory. It receives episode metadata and returns an `infer(observation)` function. Inference takes three RGB views, the instruction and a 14-dimensional state; it returns 16 Cartesian actions. The default runner executes eight actions and requests a new chunk. A ZeroMQ client is included for compatible model servers. [Shapes, coordinates and grippers](docs/policy.md)

## Change what the robot sees and how it moves

Camera position, orientation and field of view; robot bases and arm spacing; and controller rate, delay, smoothing, motion scale and drive gains are configurable. The `pair900` panel shows the same task and body under three conditions. [Configuration guide and available panels](docs/variations.md)

```bash
robotwin-bench list --panel pair900
python examples/inspect_variation.py --robotwin-root "$RW" --task move_can_pot \
  --config examples/data/franka-move-can-camera-left/input_config.yml \
  --seed 1930000030 --output runs/camera-and-controller.json
```

## Repository map

| Directory | Use it for |
|---|---|
| [src/robotwin_benchmark](src/robotwin_benchmark) | Coordinate transforms, controllers, policy transport, data collection and replay |
| [configs](configs) | Task YAMLs, camera/controller presets and frozen scene lists |
| [integrations](integrations) | Target checkout compatibility checks, Cartesian servo and camera integration |
| [examples](examples) | A policy you can replace, two HDF5 demonstrations and a scene inspector |
| [scripts](scripts) | Prepare a checkout, collect seeds in batches and evaluate panels |
| [tests](tests) | CPU regression tests. Run `python -m pip install -e '.[images,transport,test]'` and then `python -m pytest -q`. |

Original project code is available under the [MIT License](LICENSE). The two example recordings and their previews use [CC BY 4.0](examples/data/LICENSE.md). Upstream credits and licenses are listed in [NOTICE.md](NOTICE.md).
