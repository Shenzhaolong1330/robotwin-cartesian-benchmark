# Connect a RoboTwin checkout

Start with a Linux RoboTwin 2 checkout that can plan an expert trajectory and render head and wrist RGB images. The verified source is [RoboTwin ae507381](https://github.com/RoboTwin-Platform/RoboTwin/commit/ae507381f7124a0332b60dbe3de8be62918cb035), using Python 3.10, SAPIEN 3.0.0b1, MPlib 0.2.1 and cuRobo 0.7.8. Use the same Python interpreter for the benchmark and simulator. Install the robot descriptions, textures and task objects from [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin). The preparation script expects the pinned checkout's task_config layout. Install the Linux patch utility before running it.

## Prepare a run directory

From this repository:

```bash
python -m pip install --no-build-isolation --no-deps -e .
export RW_SOURCE=../RoboTwin
export RW=../RoboTwin-cartesian
python scripts/prepare_target.py --source "$RW_SOURCE" --output "$RW"
python integrations/cartesian/check_compat.py --robotwin-root "$RW"
python integrations/variants/validate_panels.py --robotwin-root "$RW"
```

Use a fresh output directory outside the source checkout. The helper installs the Cartesian servo and camera field-of-view support into the run directory. It links large scene assets and generates cuRobo planner configurations for the chosen location. If you move the environment, prepare a fresh run directory there. With separately installed assets, pass `--assets-dir ../simulation-assets`; the directory should have the same layout as RoboTwin’s `assets`. A separate five-body description set can be supplied with `--embodiments-dir ../embodiments`.

The optional compatibility report compares task predicates, planner helpers and robot descriptions to reference fingerprints. Different RoboTwin forks can have additional reward code in their task constructors. Read the method names and check your task’s success predicate and step budget before making a cross-fork score comparison. The panel validator checks effective physical parameters for all 55 and 13 configurations in those two suites.

## Verify your installation

Choose one visible GPU and replay the bundled bell episode. If the headless driver cannot initialize OIDN, set ROBOTWIN_DENOISER=none before running the command.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m robotwin_benchmark.replay --robotwin-root "$RW" \
  --episode examples/data/dual-ur5-click-bell/episode.hdf5
```

If cameras fail to initialize, run the native RoboTwin camera demo with the same interpreter and verify the driver’s Vulkan support. If planning fails while rendering works, first check the body’s meshes, collision files and the regenerated planner configuration. If replay reports a configuration digest mismatch, use the `input_config.yml` from that episode directory; to study a new variation, collect a new episode under its own configuration.
