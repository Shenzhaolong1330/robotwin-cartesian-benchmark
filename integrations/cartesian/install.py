"""Install the benchmark's narrow ee_servo hooks in a RoboTwin 2.x checkout."""
import argparse
import ast
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from ast_identity import method_digest

IMPORT = "from .robot.ee_servo import EEServoController"
SETUP = """        self.ee_servo_controller = None
        self.ee_servo_last_info = {}
        self.ee_servo_steps = kwags.get('ee_servo_steps', 10)
        self.ee_servo_max_delta_pos = kwags.get('ee_servo_max_delta_pos', 0.05)
        self.ee_servo_max_delta_rot = kwags.get('ee_servo_max_delta_rot', 0.35)
        self.ee_servo_max_joint_step = kwags.get('ee_servo_max_joint_step', 0.08)
        self.ee_servo_max_joint_velocity = kwags.get('ee_servo_max_joint_velocity', 20.0)
        self.ee_servo_ik_threshold = kwags.get('ee_servo_ik_threshold', 0.003)
        self.ee_servo_ik_n_init_qpos = kwags.get('ee_servo_ik_n_init_qpos', 4)
        self.ee_servo_delta_base = kwags.get('ee_servo_delta_base', 'commanded')"""
STEP = """        if action_type in ('ee_delta_servo', 'ee_servo'):
            if self.ee_servo_controller is None:
                self.ee_servo_controller = EEServoController(self)
            self.ee_servo_last_info = self.ee_servo_controller.take_action(action, action_type)
            if self.ee_servo_last_info.get('success', False):
                self.eval_success = True
                self.get_obs() # update obs
                if (self.eval_video_path is not None):
                    self.eval_video_ffmpeg.stdin.write(self.now_obs['observation']['head_camera']['rgb'].tobytes())
                return
            self._update_render()
            if self.render_freq:
                self.viewer.render()
            return"""


def one(nodes, description):
    nodes = list(nodes)
    if len(nodes) != 1:
        raise ValueError(f"Unsupported checkout: expected exactly one {description}, found {len(nodes)}")
    return nodes[0]


def cached_replay_hooks(text):
    """Restore two-pass expert replay only for known before/after implementations."""
    spec = {
        "grasp_actor": "630021e1f2f3a207c58f36f1e23ebd172fb9b97358841f6b545212d94a8f4ec0",
        "place_actor": "ebe51874107b97bbdc65910e2a28ff99e0e5d9e579245e9f52f72ec05e3238c2",
    }
    def methods(source, cls_name):
        cls = one((n for n in ast.parse(source).body
                   if isinstance(n, ast.ClassDef) and n.name == cls_name), cls_name)
        return {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name in spec}
    reference = Path(__file__).with_name("cached_replay_methods.py.txt").read_text(encoding="utf-8")
    originals = methods(reference, "CachedReplayReference")
    targets = methods(text, "Base_Task")
    output = text.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in text else "\n"
    for name, target in sorted(targets.items(), key=lambda item: item[1].lineno, reverse=True):
        original = originals[name]
        current = method_digest(target, include_signature=True)
        if current == method_digest(original, include_signature=True):
            continue
        if current != spec[name]:
            print(f"Custom {name}: two-pass expert replay requires manual compatibility review", file=sys.stderr)
            continue
        ref_lines = reference.splitlines()
        start, stop = original.body[0].lineno - 1, original.end_lineno
        output[target.body[0].lineno - 1:target.end_lineno] = [s + newline for s in ref_lines[start:stop]]
    return "".join(output)


def patched_base(text):
    # Only change an exact native layout; keep the target's other methods intact.
    newline = "\r\n" if "\r\n" in text else "\n"
    source = text.replace("\r\n", "\n")
    present = [block in source for block in (IMPORT, SETUP, STEP)]
    if all(present):
        return text
    if any(present) or "ee_delta_servo" in source or "self.ee_servo_controller" in source:
        raise ValueError("Unrecognized pre-existing Cartesian changes. Compare with the bundled hooks.")
    tree = ast.parse(source)
    base = one((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Base_Task"), "Base_Task")
    def method(name):
        return one((n for n in base.body if getattr(n, "name", None) == name), name)

    init = method("_init_task_env_")
    step = method("take_action")
    if init.args.kwarg is None or init.args.kwarg.arg != "kwags":
        raise ValueError("Unsupported setup_demo keyword forwarding")
    import_anchor = one((n for n in tree.body if isinstance(n, ast.ImportFrom)
                         and n.module == "robot" and n.level == 1
                         and any(a.name == "Robot" for a in n.names)), "Robot import")
    def assignment(fn, target, value):
        return one((n for n in fn.body if isinstance(n, ast.Assign)
                    and any(ast.unparse(t) == target for t in n.targets)
                    and ast.unparse(n.value) == value), target + " = " + value)
    setup_anchor = assignment(init, "self.need_topp", "True")
    control_anchor = assignment(step, "actions", "np.array([action])")
    prologue = "\n".join(source.splitlines()[step.lineno:control_anchor.lineno - 1])
    if any(s not in prologue for s in ("self.eval_success", "self.take_action_cnt", "self._update_render()")):
        raise ValueError("Native step prologue changed; inspect the action budget/render hooks.")
    lines = source.splitlines(keepends=True)
    for index, block in sorted(((import_anchor.end_lineno, IMPORT),
                                (setup_anchor.end_lineno, SETUP),
                                (control_anchor.lineno - 1, STEP + "\n")), reverse=True):
        lines.insert(index, block + "\n")
    patched = "".join(lines)
    # Change the type annotation too, on native forks with a Literal annotation.
    action_type = next((a for a in step.args.args if a.arg == "action_type"), None)
    if action_type is None:
        raise ValueError("take_action lacks action_type")
    annotation = action_type.annotation
    if isinstance(annotation, ast.Subscript) and ast.unparse(annotation.value) == "Literal":
        old = ast.get_source_segment(source, annotation)
        if ast.unparse(annotation.slice) == "('qpos', 'ee')":
            line = next(line for line in patched.splitlines() if "def take_action(self," in line and old in line)
            patched = patched.replace(line, line.replace(old, "Literal['qpos', 'ee', 'ee_delta_servo', 'ee_servo']"), 1)
    compile(patched, "_base_task.py", "exec")
    return patched.replace("\n", newline)


def install(root, apply=False):
    base = root / "envs/_base_task.py"
    servo = root / "envs/robot/ee_servo.py"
    # Refuse redirected code files to avoid editing another checkout through links.
    for path in (base, servo):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Target path is outside the checkout: {path}")
    native = base.read_bytes()
    patched = cached_replay_hooks(patched_base(native.decode("utf-8")))
    compile(patched, str(base), "exec")
    new_base = patched.encode("utf-8")
    payload = Path(__file__).with_name("ee_servo.py").read_bytes()
    if servo.exists() and servo.read_bytes() != payload:
        raise ValueError(f"Existing servo differs from this release: {servo}")
    planner = (root / "envs/robot/planner.py").read_text(encoding="utf-8")
    robot = (root / "envs/robot/robot.py").read_text(encoding="utf-8")
    if "class MplibPlanner" not in planner or any(token not in robot for token in (
            "left_mplib_planner", "right_mplib_planner", "def get_left_ee_pose", "def get_right_ee_pose")):
        raise ValueError("RoboTwin must expose the mplib planners and world-frame EE accessors")
    changed = []
    if not servo.exists():
        changed.append(servo)
    if new_base != native:
        changed.append(base)
    if apply:
        if servo in changed:
            with servo.open("xb") as f:
                f.write(payload)
        if base in changed:
            with NamedTemporaryFile(dir=base.parent, prefix=".ee-servo-", delete=False) as tmp:
                tmp.write(new_base)
                staged = Path(tmp.name)
            try:
                staged.chmod(base.stat().st_mode)
                if base.read_bytes() != native:
                    raise RuntimeError("Target changed during preparation; run check again")
                os.replace(staged, base)
            finally:
                staged.unlink(missing_ok=True)
    return [str(path.relative_to(root)) for path in changed]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", required=True, type=Path)
    parser.add_argument("--apply", action="store_true", help="write changes (default checks only)")
    args = parser.parse_args()
    changed = install(args.robotwin_root.resolve(), apply=args.apply)
    print(("installed: " if args.apply else "would install: ") + ", ".join(changed) if changed else "already installed")
