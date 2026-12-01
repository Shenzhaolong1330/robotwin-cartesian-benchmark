"""Compare portable panels with the original effective system configurations, without rendering."""
import argparse
import hashlib
import json
from pathlib import Path

from robotwin_benchmark.variants import resolve_task_config


def physical_scope(args, suite, timestep):
    keys = [
        "left_embodiment_config", "right_embodiment_config", "embodiment_dis",
        "dual_arm_embodied", "camera", "left_robot_file", "right_robot_file",
    ]
    if suite == "ood13":
        keys.append("domain_randomization")
    scope = {key: args.get(key) for key in keys}
    scope.update({key: value for key, value in args.items() if key.startswith("ee_servo_")})
    scope["timestep"] = timestep
    factors = args.get("factor_overrides", {})
    scope["conditioner"] = {key: factors.get(key, default) for key, default in
                            (("action_scale", 1.0), ("control_delay_steps", 0), ("action_smoothing_alpha", 1.0))}
    return scope


def validate(root, project, suite, timestep):
    panel = json.loads((project / "configs" / "variants" / suite / "panel.json").read_text())
    failures = []
    for row in panel["cells"]:
        path = project / row["config"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["config_sha256"]:
            failures.append(f"{suite}/{row['index']} portable YAML digest changed")
            continue
        args = resolve_task_config(root, path, row["task"])
        effective = physical_scope(args, suite, timestep)
        digest = hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()
        if digest != row["physical_scope_sha256"]:
            failures.append(f"{suite}/{row['index']} physical config differs from original reference")
    return len(panel["cells"]), failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--suite", choices=("legacy55", "ood13", "both"), default="both")
    parser.add_argument("--physics-timestep", type=float, default=1/250,
                        help="Compare using the measured original scene timestep (default 0.004 s); for a new simulator, use its scene.get_timestep()")
    options = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    suites = ("legacy55", "ood13") if options.suite == "both" else (options.suite,)
    for suite in suites:
        count, failures = validate(options.robotwin_root, project, suite, options.physics_timestep)
        if failures:
            raise SystemExit("\n".join(failures))
        print(f"{suite}: {count}/{count} YAMLs and per-cell effective physical signatures match")


if __name__ == "__main__":
    main()

