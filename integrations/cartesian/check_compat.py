"""Compare a target checkout against the measured Cartesian/task reference, read-only."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import yaml
from ast_identity import method_digest


def method_fingerprints(path, names):
    if not path.is_file():
        return {}
    classes = {n.name: n for n in ast.parse(path.read_text(encoding="utf-8")).body
               if isinstance(n, ast.ClassDef)}
    found = {}
    for key in names:
        cls_name, method_name = key.split(".")
        cls = classes.get(cls_name)
        if cls is None:
            continue
        for method in cls.body:
            if isinstance(method, ast.FunctionDef) and method.name == method_name:
                # Exclude location, comments, decorators, annotations and docstrings;
                # include the executable function body and callable defaults.
                found[key] = method_digest(method, include_signature=False)
    return found


def compare(root, ref):
    changed = []
    for filename, methods in ref["methods"].items():
        observed = method_fingerprints(root / filename, methods)
        for name, expected in methods.items():
            if observed.get(name) != expected:
                changed.append(f"{filename}  {name}")
    for filename, expected in ref["body_files"].items():
        path = root / filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changed.append(filename)
    limit_path = root / "task_config/_eval_step_limit.yml"
    limits = yaml.safe_load(limit_path.read_text(encoding="utf-8")) if limit_path.exists() else {}
    for task, expected in ref["step_limits"].items():
        if limits.get(task) != expected:
            changed.append(f"step limit: {task}, expected {expected}, target {limits.get(task)}")
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", required=True, type=Path)
    parser.add_argument("--strict", action="store_true", help="exit 1 for any source or asset mismatch")
    args = parser.parse_args()
    ref = json.loads(Path(__file__).with_name("reference_compat.json").read_text(encoding="utf-8"))
    changed = compare(args.robotwin_root, ref)
    if changed:
        print("Inspection required for historical equivalence:")
        for item in changed:
            print("  " + item)
    else:
        print("Compared robot geometry, task predicates, expert/servo helpers and budgets match the reference.")
    if args.strict and changed:
        raise SystemExit(1)
