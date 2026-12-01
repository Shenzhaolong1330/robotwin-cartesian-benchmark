# RoboTwin Cartesian Benchmark

A Cartesian control and data collection toolkit for bimanual manipulation in [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin). Plug in a policy that sees three RGB views and both end effectors, change the cameras or controller through YAML, and compare runs on the same scenes.

[简体中文](README.zh-CN.md) · [Policy interface](docs/policy.md) · [Data and replay](docs/data.md) · [Environment variations](docs/variations.md)

| Ring the bell · dual UR5 | Move the can beside the pot · dual Franka |
|:---:|:---:|
| ![A pair of UR5 arms rings a tabletop bell, shown from the head and wrist cameras](docs/media/dual-ur5-bell.gif) | ![A pair of Franka arms moves a can beside a pot, shown from three synchronized cameras](docs/media/dual-franka-can.gif) |
| 34 Cartesian steps · 25 Hz nominal | 148 Cartesian steps · 30 Hz nominal |

The GIFs show the **recorded demonstrations**. Each also passed an independent replay of its saved commands in a fresh scene. Both trajectories, their camera frames, configurations and acceptance records are included in [examples/data](examples/data).

## Why replay comes first

**Teleoperation data should teach a policy how a particular robot responds to an action.** Suppose an operator asks a gripper to move down one centimetre to press a bell. Two robots can receive the same request yet differ in control latency, joint stiffness or contact response. In the next camera frame, one gripper may already have depressed the bell while the other is still approaching it. A policy that generates actions needs to learn this relationship between the current observation, the command and the subsequent observation for the embodiment it controls.

This benchmark applies that principle with a simulated expert supplying the requests. At each control step the collector records the three camera views and measured end-effector state before the action, the requested action (`action`), and the command sent to the servo after delay, smoothing and other configured transformations (`observations/executed_action`). The following images and measured poses show how the robot responded. This keeps intent, controller input and physical motion distinguishable in the training data.

**Independent replay is the acceptance test for action supervision.** The collector recreates the scene with the same embodiment, controller configuration and seed, then sends the saved servo commands in order. A bell demonstration enters the training set only if the task registers another successful press. If replay fails, the images may still help a learner recognize the task, but the action labels lack the evidence needed to teach the policy how to produce that outcome on this robot. The collector excludes the episode from action training. [Data and replay details](docs/data.md)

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
