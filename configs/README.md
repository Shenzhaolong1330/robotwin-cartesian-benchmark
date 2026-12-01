# Task configurations

Each YAML file describes one RoboTwin environment. The policy and expert collector use the same configuration loader. A panel adds the task instruction, scene seeds, and evaluation settings that turn a configuration into a repeatable benchmark.

| Directory | Contents |
| --- | --- |
| `collection/` | A working dual-UR5 bell-press collection preset. |
| `frozen/` | Four evaluation panels and 562 content-addressed environment YAMLs. Panels can share a YAML while evaluating different tasks or seeds. |
| `variants/spatial/` | 174 presets for changes in camera geometry, robot base position, or arm spacing. |
| `variants/dynamics/` | 120 presets for control rate, delay, smoothing, gain, or motion scale. |
| `variants/aloha_smoothing/` | Five ALOHA smoothing settings, from 0 to 80 ms in 20 ms increments. |
| `variants/legacy55/`, `variants/ood13/` | Two frozen evaluation panels with 55 and 13 cells respectively, including reference physical signatures. |
| `embodiment-registry.yml` | The five robot descriptions supported by the supplied panels. Asset references resolve from the prepared RoboTwin checkout. |

List the panels from the repository root:

```sh
python -m robotwin_benchmark.cli list
python -m robotwin_benchmark.cli list --panel pair900
```

Each panel cell has an explicit `index`, `task`, `body`, `instruction`, repository-relative `config` path, `config_sha256`, and 20 evaluation seeds. The command-line runner takes the listed cell index and zero-based scene slot. The 136 cells in `historical-admitted` are the expert-admitted subset of the 589 entries in `historical-candidates`. Pair900 evaluates one task–body pairing under three conditions. Full7T evaluates four held-out task–body pairings.

For a custom experiment, copy a YAML, change the desired scientific factors, then pass that file with `--config`. For a frozen comparison, use `--panel` so the runner verifies the bytes and selects the corresponding seeds. The 367 variant preset digests are recorded in [checksums.json](variants/checksums.json). The validation command also compares the resolved robot, camera, and control parameters of Legacy55 and OOD13 to their reference signatures:

```sh
python integrations/variants/validate_panels.py --robotwin-root "$RW"
```
