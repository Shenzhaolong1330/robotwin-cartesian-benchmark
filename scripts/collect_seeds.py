"""Collect a bounded range of seeds and publish a training manifest of accepted episodes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def write_manifest(path, index):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def canonical_config(root, config):
    path = Path(config).expanduser()
    if path.is_file():
        return path.resolve()
    native = root / "task_config" / path
    if not native.suffix:
        native = native.with_suffix(".yml")
    return native.resolve(strict=True)


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def collect_batch(robotwin_root, config, task, instruction, start_seed, attempts, episodes, output, *, runner=None):
    """Keep every attempted seed distinct; stop on the target count or the first infrastructure error."""
    if not 1 <= episodes <= attempts or not 0 <= start_seed <= 2**32 - attempts:
        raise ValueError("require 1 <= episodes <= attempts and a candidate range within uint32")
    root = Path(robotwin_root).expanduser().resolve(strict=True)
    config = canonical_config(root, config)
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    (output / "episodes").mkdir()
    index = dict(schema_version=1, status="collecting", task=task, instruction=instruction,
                 configuration=config.name, config_sha256=file_hash(config), start_seed=start_seed,
                 attempts_budget=attempts, requested_episodes=episodes, attempts=[], accepted=[])
    manifest = output / "manifest.json"
    write_manifest(manifest, index)
    run = subprocess.run if runner is None else runner
    for seed in range(start_seed, start_seed + attempts):
        directory = output / "episodes" / f"seed-{seed}"
        receipt_path = directory / "receipt.json"
        log = logs / f"seed-{seed}.log"
        argv = [sys.executable, "-m", "robotwin_benchmark.collection", "--robotwin-root", str(root),
                "--config", str(config), "--task", task, "--instruction", instruction,
                "--seed", str(seed), "--output", str(directory)]
        attempt = dict(seed=seed, status="running", log=log.relative_to(output).as_posix())
        index["attempts"].append(attempt)
        write_manifest(manifest, index)
        try:
            with log.open("xb") as stream:
                exited = run(argv, stdout=stream, stderr=subprocess.STDOUT, check=False)
            attempt["exit_code"] = exited.returncode
            if not receipt_path.is_file():
                raise ValueError("child terminated without a receipt")
            attempt["receipt"] = receipt_path.relative_to(output).as_posix()
            row = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (row.get("seed"), row.get("task"), row.get("config_sha256")) != (seed, task, index["config_sha256"]):
                raise ValueError("child receipt has a different seed, task or input configuration")
            status = row.get("status")
            if status == "rejected" and exited.returncode == 2:
                attempt.update(status="rejected", stage=row["stage"], reason=row["reason"])
            elif status == "accepted" and exited.returncode == 0:
                episode = directory / "episode.hdf5"
                if row.get("episode") != episode.name or not episode.is_file() or row.get("sha256") != file_hash(episode):
                    raise ValueError("accepted episode file or SHA-256 does not match the receipt")
                attempt["status"] = "accepted"
                index["accepted"].append(dict(seed=seed, episode=episode.relative_to(output).as_posix(),
                                              frames=row["corrective_frames"], sha256=row["sha256"],
                                              receipt=attempt["receipt"]))
            else:
                raise ValueError(row.get("reason") or f"unexpected child status {status!r} and exit code {exited.returncode}")
        except Exception as exc:
            attempt.update(status="error", reason=str(exc))
            index["status"] = "error"
            write_manifest(manifest, index)
            return index
        except KeyboardInterrupt:
            attempt["status"] = "interrupted"
            index["status"] = "interrupted"
            write_manifest(manifest, index)
            raise
        write_manifest(manifest, index)
        if len(index["accepted"]) == episodes:
            break
    index["status"] = "complete" if len(index["accepted"]) == episodes else "attempts_exhausted"
    write_manifest(manifest, index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--start-seed", type=int, required=True)
    parser.add_argument("--attempts", type=int, required=True, help="maximum number of candidate seeds")
    parser.add_argument("--episodes", type=int, required=True, help="target number of accepted episodes")
    parser.add_argument("--output", type=Path, required=True, help="new batch directory")
    args = parser.parse_args()
    index = collect_batch(**vars(args))
    print(f"{index['status']}: {len(index['accepted'])}/{index['requested_episodes']} accepted; "
          f"{args.output.resolve() / 'manifest.json'}")
    return {"complete": 0, "attempts_exhausted": 2, "error": 1}[index["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
