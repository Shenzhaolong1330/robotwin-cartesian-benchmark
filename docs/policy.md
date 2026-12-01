# Policy interface

The policy factory receives one episode’s metadata, including task, embodiment, instruction, configuration digest and seeds. Return a callable that accepts an observation and produces a chunk of actions. The [example factory](../examples/cartesian_policy.py) is a complete smoke-test policy. An installed Python package can also expose a factory as `module:factory`.

| Input | Shape and convention |
|---|---|
| `obs["video"]` | `cam_high`, `cam_right_wrist`, `cam_left_wrist`. Each is an RGB uint8 array with shape `(1, 1, 96, 96, 3)`. |
| `obs["state"]` | Six keyed arrays for the two end effectors. Flattened left arm first, each arm occupies seven values: world xyz in metres, **absolute** rotation vector in radians, current gripper value. |
| `obs["language"]["annotation.human.action.task_description"]` | Instruction for the current episode, batched as a nested list of strings. |
| Output | A finite `float32[16, 14]` array or the equivalent six named action tensors. Each row is a command for one control step. |

For each arm the output is `[Δx, Δy, Δz, Δrx, Δry, Δrz, gripper_target]`. Translation and rotation increments are in world coordinates. Compose orientation as `R_target = Exp(Δr) @ R_live` using the measured pose at the instant that row executes. Grippers use absolute targets in [0, 1]. To hold a gripper, copy its current value. For zero arm motion, set both position and rotation increments to zero. The native absolute-target servo also accepts 16 values, arranged as `[xyz, qw, qx, qy, qz, gripper]` per arm.

Three clocks matter. One inference produces a 16-row chunk. By default the runner uses eight rows and asks the model for another observation. Each row drives several physics substeps. The run report includes measured simulator timing; panel results should use the full native episode budget.

A compatible model server can replace the local callable. Install transport support with `python -m pip install -e '.[transport]'` and pass `--port 5555` in place of `--policy`. The client resets the server at each episode with the policy seed and body identifier. The registered body IDs are 0 for ALOHA, 1 for dual ARX-X5, 2 for dual Franka Panda, 3 for dual Piper and 4 for dual UR5-WSG. Use `--method-robot-id` for a custom body whose model expects a different registered name. See the [transport implementation](../src/robotwin_benchmark/client.py) for message encoding and reset semantics.
