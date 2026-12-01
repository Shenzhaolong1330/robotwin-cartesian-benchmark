"""Check whether the original head-camera FOV hook is present or can be applied."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.robotwin_root.resolve()
    if not (root / "envs/camera/camera.py").is_file():
        raise SystemExit("No envs/camera/camera.py under the supplied RoboTwin root")
    patch = Path(__file__).with_name("head_camera_fovy.patch").resolve()
    for switches, message in (
        (["--reverse"], "Head-camera FOV hook already present."),
        ([], f"Head-camera FOV hook can be applied. From {root}, run: git apply \"{patch}\""),
    ):
        check = subprocess.run(["git", "apply", "--check", *switches, str(patch)],
                               cwd=root, capture_output=True, text=True)
        if check.returncode == 0:
            print(message)
            return
    raise SystemExit("Camera implementation differs. Port the head-only fovy block shown in the patch, "
                     "then verify live intrinsics. The check did not write to the checkout.")


if __name__ == "__main__":
    main()

