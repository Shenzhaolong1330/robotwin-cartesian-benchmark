"""Run frozen RoboTwin panel slots sequentially and count only valid policy episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from robotwin_benchmark.panels import PANELS, read_panel, select
from robotwin_benchmark.cli import policy_name

RUNNABLE_PANELS = tuple(name for name in PANELS if name != "historical-candidates")


def selected(text):
    """Accept comma-separated integers or inclusive ranges (e.g. 0,3-5)."""
    if text is None:
        return None
    result = set()
    for token in text.split(","):
        ends = token.strip().split("-")
        if len(ends) not in (1, 2) or any(not end.isdecimal() for end in ends):
            raise ValueError(f"Expected non-negative indices or ranges, got {token!r}")
        first, last = int(ends[0]), int(ends[-1])
        if last < first or last > 1_000_000:
            raise ValueError(f"Invalid or unreasonably large index range {token!r}")
        result.update(range(first, last + 1))
    return result


def plan_slots(kit, panel_name, cells, slots):
    entries = read_panel(kit, panel_name)
    available = {row["index"] for row in entries}
    if cells is not None and cells - available:
        raise ValueError(f"Unknown original cell indices {sorted(cells - available)}")
    plan = []
    for row in entries:
        cell = row["index"]
        if cells is not None and cell not in cells:
            continue
        # select checks the cell config hash. Historical cells without an explicit
        # policy-seed list use consecutively numbered noise seeds starting at slot 0.
        _, _, _, first_policy_seed = select(kit, panel_name, cell, 0)
        scenes = row["evaluation_seeds"]
        policies = row.get("policy_seeds")
        if policies is not None and len(policies) != len(scenes):
            raise ValueError(f"Cell {cell} has inconsistent scene and policy seed lists")
        if slots is not None and slots - set(range(len(scenes))):
            raise ValueError(f"Requested slot is outside cell {cell}'s {len(scenes)} frozen episodes")
        for slot, scene_seed in enumerate(scenes):
            if slots is None or slot in slots:
                plan.append(dict(panel=panel_name, cell=cell, slot=slot, task=row["task"], body=row["body"],
                                 scene_seed=scene_seed,
                                 policy_seed=first_policy_seed + slot if policies is None else policies[slot],
                                 config_sha256=row["config_sha256"]))
    if not plan:
        raise ValueError("No frozen cells/slots selected")
    return plan


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temp, path)


def classify(path, returncode, expected):
    if not path.is_file():
        return dict(outcome="missing_result", detail=f"child returned {returncode} without a result file")
    try:
        with path.open(encoding="utf-8") as stream:
            episode = json.load(stream)
    except (OSError, UnicodeError, ValueError) as error:
        return dict(outcome="invalid_result", detail=str(error))
    if not isinstance(episode, dict):
        return dict(outcome="invalid_result", detail="episode JSON must be an object")
    for key in ("panel", "cell", "slot", "scene_seed", "policy_seed", "config_sha256", "task", "body"):
        wanted = expected[key]
        if key in episode and episode[key] != wanted:
            return dict(outcome="invalid_result", detail=f"{key} differs from the frozen slot")
        if episode.get("status") == "completed" and key not in episode:
            return dict(outcome="invalid_result", detail=f"missing {key} for a completed episode")
    if episode.get("status") == "error":
        if returncode == 0:
            return dict(outcome="invalid_result", detail="error report with successful child exit status")
        phase = episode.get("stage")
        outcome = {"init": "init_error", "policy": "execution_error", "rollout": "execution_error",
                   "close": "execution_error", "environment": "setup_error", "inputs": "setup_error"}.get(
                       phase, "unclassified_error")
        return dict(outcome=outcome, stage=phase, error_type=episode.get("error_type"),
                    detail=str(episode.get("error", "")))
    native = episode.get("native_success")
    strict = episode.get("strict_success")
    if (returncode != 0 or episode.get("status") != "completed"
            or type(native) is not bool or "strict_success" not in episode
            or (strict is not None and type(strict) is not bool)
            or type(episode.get("scene_seed")) is not int or type(episode.get("policy_seed")) is not int):
        return dict(outcome="invalid_result", detail="incomplete success/identity fields or inconsistent exit status")
    return dict(outcome="valid", native_success=native, strict_success=strict,
                reported_policy_seed=episode["policy_seed"])


def progress(args, records, total, status):
    counts = {key: 0 for key in ("valid","init_error","execution_error","setup_error","unclassified_error",
                                  "missing_result","invalid_result")}
    successful = strict_successful = strict_valid = 0
    for record in records:
        counts[record["outcome"]] += 1
        if record["outcome"] == "valid":
            successful += int(record["native_success"])
            strict = record["strict_success"]
            strict_valid += int(strict is not None)
            strict_successful += int(strict is True)
    return dict(status=status, panel=args.panel, diagnostic_step_cap=args.max_steps,
                mode="diagnostic-capped" if args.max_steps is not None else "panel-default-budget",
                planned=total, attempted=len(records), pending=total-len(records), **counts,
                native={"success": successful, "valid": counts["valid"]},
                strict={"success": strict_successful, "valid": strict_valid})


def run(args, command_prefix=None):
    kit = args.kit_dir.resolve(strict=True)
    robotwin = args.robotwin_root.resolve(strict=True)
    panel_path = kit/PANELS[args.panel]
    raw = panel_path.read_bytes()
    slots = plan_slots(kit, args.panel, selected(args.cells), selected(args.slots))
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    if args.port is not None and not 1 <= args.port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/"episodes").mkdir()
    settings = ["--policy", args.policy] if args.policy else ["--port", str(args.port)]
    if args.max_steps is not None:
        settings += ["--max-steps",str(args.max_steps)]
        print(f"Diagnostic run: --max-steps {args.max_steps}; these metrics use a capped budget.", flush=True)
    write_json(out/"plan.json", dict(panel=args.panel,panel_sha256=hashlib.sha256(raw).hexdigest(),
        diagnostic_step_cap=args.max_steps, policy=policy_name(args.policy), slots=slots))
    records = []
    summary = progress(args, records, len(slots), "running")
    write_json(out/"summary.json", summary)
    prefix = command_prefix or [sys.executable,"-m","robotwin_benchmark.cli","run"]
    with (out/"episodes.jsonl").open("x", encoding="utf-8") as log:
        try:
            for index, slot in enumerate(slots):
                name = f"cell_{slot['cell']:04d}_slot_{slot['slot']:02d}"
                result = out/"episodes"/(name + ".json")
                child_args = [*prefix,"--kit-dir",str(kit),"--robotwin-root",str(robotwin),
                              "--panel",args.panel,"--cell",str(slot["cell"]),"--slot",str(slot["slot"]),
                              *settings,"--output",str(result)]
                print(f"[{index+1}/{len(slots)}] {name}",flush=True)
                with result.with_suffix(".log").open("xb") as child_log:
                    code = subprocess.run(child_args, stdout=child_log, stderr=subprocess.STDOUT).returncode
                outcome = classify(result, code, slot)
                record = dict(**slot, **outcome, returncode=code, result=str(result.relative_to(out)))
                records.append(record)
                log.write(json.dumps(record, ensure_ascii=False)+"\n")
                log.flush()
                summary = progress(args, records, len(slots), "running")
                write_json(out/"summary.json",summary)
                if (record["outcome"] in ("missing_result","invalid_result","setup_error","unclassified_error")
                        or record.get("stage") == "policy"):
                    print(f"Stopping on {record['outcome']}. See {result.with_suffix('.log')}",file=sys.stderr)
                    break
        except BaseException:
            write_json(out/"summary.json",progress(args, records, len(slots), "interrupted"))
            raise
    done = len(records) == len(slots)
    errors = any(r["outcome"] != "valid" for r in records)
    status = "finished_with_errors" if errors else "finished"
    if not done or records[-1]["outcome"] in ("setup_error","unclassified_error","missing_result","invalid_result"):
        status = "stopped_on_error"
    summary = progress(args, records, len(slots), status)
    write_json(out/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return 0 if done and not errors else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit-dir",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--robotwin-root",type=Path,required=True)
    parser.add_argument("--panel",choices=RUNNABLE_PANELS,required=True)
    parser.add_argument("--cells",help="original cell indices, e.g. 0,3-6; default: all")
    parser.add_argument("--slots",help="zero-based slot indices, e.g. 0-19; default: all")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--policy",help="same PATH.py:factory policy as the single-slot CLI")
    policy.add_argument("--port",type=int,help="existing policy server port")
    parser.add_argument("--max-steps",type=int,help="diagnostic step cap; recorded in every batch summary")
    parser.add_argument("--out-dir",type=Path, required=True,help="new batch output directory")
    args = parser.parse_args()
    try:
        return run(args)
    except (FileExistsError,FileNotFoundError,ValueError) as error:
        parser.exit(2,f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())

