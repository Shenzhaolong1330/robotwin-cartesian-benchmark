"""Build a separate Linux RoboTwin checkout for the benchmark, reusing existing assets."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml


KIT = Path(__file__).resolve().parents[1]
BODIES = ("aloha-agilex", "piper", "ARX-X5", "franka-panda", "ur5-wsg")


def link(source, dest):
    dest.symlink_to(source.resolve(strict=True), target_is_directory=source.is_dir())


def robot_assets(source_assets, dest, final, extra):
    if not (source_assets / "objects").is_dir():
        raise FileNotFoundError(f"Install RoboTwin scene assets or pass --assets-dir: {source_assets}/objects")
    assets = dest / "assets"
    assets.mkdir()
    for child in source_assets.iterdir():
        if child.name != "embodiments" and child.is_dir():
            link(child, assets / child.name)
    robots = assets / "embodiments"
    robots.mkdir()
    registry_path = dest / "task_config" / "_embodiment_config.yml"
    registry = yaml.safe_load(registry_path.read_bytes())
    if not isinstance(registry, dict):
        raise ValueError("Invalid RoboTwin embodiment registry.")
    sources = {p.name: p for p in (source_assets / "embodiments").glob("*") if p.is_dir()}
    if extra:
        for body in BODIES:
            p = extra / body
            if not (p / "config.yml").is_file():
                raise FileNotFoundError(p / "config.yml")
            sources[body] = p
    reference = yaml.safe_load((KIT / "configs/embodiment-registry.yml").read_bytes())
    for name, folder in sources.items():
        dst = robots / name
        dst.mkdir()
        for item in folder.iterdir():
            # Generated planner files are written privately from their relocatable templates.
            if item.suffix == ".yml" and (folder / (item.stem + "_tmp.yml")).is_file():
                continue
            link(item, dst / item.name)
        for template in folder.glob("*_tmp.yml"):
            generated = dst / template.name.replace("_tmp.yml", ".yml")
            generated.write_text(template.read_text().replace("${ASSETS_PATH}", str(final)), encoding="utf-8")
        if name in BODIES and (folder / "config.yml").is_file():
            # The historical physical-config digest includes the original relative path spelling.
            registry[name] = reference[name]
    registry_path.write_text(yaml.safe_dump(registry, allow_unicode=True, sort_keys=False), encoding="utf-8")


def patch_camera(root):
    patch = KIT / "integrations/variants/head_camera_fovy.patch"
    # patch(1) operates on the chosen checkout even when it is nested inside another repository.
    operation = ["patch", "--batch", "-p1", "-i", str(patch)]
    reverse = subprocess.run(operation + ["-R", "--dry-run", "--force"], cwd=root, capture_output=True)
    if reverse.returncode != 0:
        subprocess.run(operation + ["--forward", "--dry-run"], cwd=root, check=True)
        subprocess.run(operation + ["--forward"], cwd=root, check=True)



def patch_runtime(root):
    base = root / "envs/_base_task.py"
    source = base.read_text(encoding="utf-8")
    default_denoiser = 'sapien.render.set_ray_tracing_denoiser("oidn")'
    if source.count(default_denoiser) == 1:
        source = source.replace(
            default_denoiser,
            'sapien.render.set_ray_tracing_denoiser(os.environ.get("ROBOTWIN_DENOISER", "oidn"))',
        )
        base.write_text(source, encoding="utf-8")

    # Pass absolute model paths to SAPIEN for both mesh and URDF actors.
    actors = root / "envs/utils/create_actor.py"
    if actors.is_file():
        source = actors.read_text(encoding="utf-8")
        for expression in ('Path("assets/objects") / modelname',
                           'Path("./assets/objects") / modelname',
                           'Path("assets") / "objects" / modelname'):
            source = source.replace(
                f"modeldir = {expression}\n",
                f"modeldir = ({expression}).resolve()\n",
            )
        actors.write_text(source, encoding="utf-8")


def prepare(origin, output, extra, assets):
    for path in ("envs/_base_task.py", "envs/robot/robot.py", "envs/camera/camera.py", "task_config/_embodiment_config.yml"):
        if not (origin / path).is_file():
            raise FileNotFoundError(origin / path)
    if output.exists() or output.is_symlink() or output.is_relative_to(origin):
        raise ValueError("Choose a new path outside the source RoboTwin checkout.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".robotwin-port-", dir=output.parent) as tmp:
        work = Path(tmp) / "checkout"
        work.mkdir()
        shutil.copytree(origin / "envs", work / "envs", ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.bak*", "*.pre_*", "curobo"))
        if (origin / "envs/curobo").exists():
            link(origin / "envs/curobo", work / "envs/curobo")
        shutil.copytree(origin / "task_config", work / "task_config")
        for name in ("script", "scripts", "description", "policy"):
            if (origin / name).exists():
                link(origin / name, work / name)
        robot_assets(assets or origin / "assets", work, output, extra)
        subprocess.run([sys.executable, str(KIT / "integrations/cartesian/install.py"),
                        "--robotwin-root", str(work), "--apply"], check=True)
        patch_camera(work)
        patch_runtime(work)
        work.rename(output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="working RoboTwin 2 checkout with assets")
    parser.add_argument("--output", type=Path, required=True, help="new checkout path; shared source assets must stay mounted")
    parser.add_argument("--embodiments-dir", type=Path, help="the optional extracted five-body companion directory")
    parser.add_argument("--assets-dir", type=Path, help="use scene assets installed in another RoboTwin checkout")
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.output.resolve(),
            args.embodiments_dir.resolve(strict=True) if args.embodiments_dir else None,
            args.assets_dir.resolve(strict=True) if args.assets_dir else None)
