"""Inspect frozen benchmark panels or execute one policy episode in a target RoboTwin."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid

from .panels import PANELS, kit_path, read_panel, select


BODY_IDS = {"aloha_agilex": 0, "arx_x5_arx_x5": 1, "franka_panda_franka_panda": 2,
            "piper_piper": 3, "ur5_wsg_ur5_wsg": 4}


def resolve_factory_path(spec):
    module, sep, factory = spec.rpartition(":")
    if sep and module.endswith(".py"):
        return f"{Path(module).resolve(strict=True)}:{factory}"
    launch_dir = str(Path.cwd())
    if launch_dir not in sys.path:
        sys.path.append(launch_dir)
    return spec


def policy_name(spec):
    """Use portable names in shared reports while resolving file paths at launch."""
    if spec is None:
        return "local-zmq"
    module, separator, factory = spec.rpartition(":")
    if separator and module.endswith(".py"):
        return f"{Path(module).name}:{factory}"
    return spec


def body_identity(embodiment, expected, override):
    names = embodiment if len(embodiment) == 1 else embodiment[:2]
    body = "_".join(str(name).lower().replace("-", "_") for name in names)
    if expected is not None and body != expected:
        raise ValueError(f"Frozen body {expected!r} does not match configured embodiment {body!r}")
    known = BODY_IDS.get(body)
    if override is not None and (override < 0 or known is not None and known != override):
        raise ValueError(f"Invalid model body ID {override} for {body!r} (registered ID {known})")
    return body, known if override is None else override


def load_factory(spec):
    module, sep, name = spec.rpartition(":")
    if not sep or not name.isidentifier():
        raise ValueError("A policy plug-in must use module:factory or model.py:factory")
    if module.endswith(".py"):
        file = Path(module).resolve(strict=True)
        # Keep the plug-in directory available for siblings imported during prediction.
        sys.path.insert(0, str(file.parent))
        info = importlib.util.spec_from_file_location("_robotwin_user_policy", file)
        mod = importlib.util.module_from_spec(info)
        sys.modules[info.name] = mod
        info.loader.exec_module(mod)
    else:
        mod = importlib.import_module(module)
    return getattr(mod, name)


def bind_simulator(root):
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "script"), str(root / "description/utils")]
    if "envs" in sys.modules and not Path(sys.modules["envs"].__file__).resolve().is_relative_to(root):
        raise RuntimeError("An envs module for a different checkout has already been imported")
    import sapien
    if "," in os.environ.get("CUDA_VISIBLE_DEVICES",""):
        raise ValueError("Select a single simulator GPU with CUDA_VISIBLE_DEVICES")

    def create_scene(engine, config=None):
        if config is not None:
            sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")])
    # Match the original simulator's explicit device selection. This CLI owns the process.
    sapien.Engine.create_scene = create_scene


def _save(path, report):
    if not path:
        return
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def run(args):
    from .policy import run_policy
    from .variants import ActionConditioner, measure_timing, resolve_task_config

    output = args.output.resolve() if args.output else None
    if output:
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "error", "stage": "inputs", "panel": args.panel, "cell": args.cell,
              "slot": args.slot, "execution_steps": args.execution_steps, "requested_max_steps": args.max_steps}
    try:
        root = args.robotwin_root.resolve(strict=True)
        if args.panel:
            if args.cell is None or any(x is not None for x in (args.seed, args.instruction, args.task, args.policy_seed)):
                raise ValueError("Select a frozen scene with --cell and --slot; its task, instruction and seeds come from the panel")
            cell, config, seed, policy_seed = select(kit_path(args.kit_dir), args.panel, args.cell, args.slot)
            task, instruction, body = cell["task"], cell["instruction"], cell["body"]
        else:
            if args.task is None or args.seed is None or not args.instruction or args.cell is not None or args.slot != 0:
                raise ValueError("--config requires --task, --seed and --instruction")
            task, instruction, body = args.task, args.instruction, None
            config = args.config.resolve(strict=True)
            seed, policy_seed = args.seed, args.policy_seed if args.policy_seed is not None else args.seed
        if not task.isidentifier() or not 0 <= seed < 2**32 or args.max_steps is not None and args.max_steps < 1:
            raise ValueError("Invalid task name, seed or step limit")
        score = args.score_mode or ("historical" if args.panel else "native")
        model = policy_name(args.policy)
        report.update(task=task, body=body, instruction=instruction, scene_seed=seed, policy_seed=policy_seed,
                      config_sha256=sha256(config.read_bytes()).hexdigest(), score_mode=score, policy=model)
        factory_spec = resolve_factory_path(args.policy) if args.policy else None
        report["stage"] = "environment"
        bind_simulator(root)
        kwargs = resolve_task_config(root, config, task)
        body, model_body_id = body_identity(kwargs["embodiment"], body, args.method_robot_id)
        report.update(body=body, method_robot_id=model_body_id)
        module = importlib.import_module("envs." + task)
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError("Native task resolved outside --robotwin-root")
        env = getattr(module, task)()
        with ExitStack() as cleanup:
            report["stage"] = "init"
            try:
                env.setup_demo(now_ep_num=args.slot, seed=seed, is_test=True, **kwargs)
            except BaseException:
                try:
                    env.close_env()
                except Exception:
                    pass
                raise
            cleanup.callback(env.close_env)
            env.set_instruction(instruction)
            report["timing"] = measure_timing(env.scene, kwargs)
            report["native_step_budget"] = int(env.step_lim)
            report["step_budget"] = min(int(env.step_lim),args.max_steps) if args.max_steps else int(env.step_lim)
            report["budget_capped"] = report["step_budget"] < int(env.step_lim)
            report["stage"] = "policy"
            if factory_spec:
                policy = load_factory(factory_spec)(dict(report))
                infer = cleanup.enter_context(policy) if hasattr(policy, "__enter__") else policy
                if not callable(infer):
                    raise TypeError("The factory must return an infer(observation) callable")
            else:
                from .client import PolicyClient
                client = PolicyClient(args.port)
                cleanup.callback(client.close)
                client.reset(uuid.uuid4().hex, policy_seed, method_robot_id=model_body_id,
                             method_context_id=args.method_context_id)
                infer = client.action
            report["stage"] = "rollout"
            result = run_policy(env, infer, instruction, max_steps=report["step_budget"],
                                execution_steps=args.execution_steps,
                                conditioner=ActionConditioner(kwargs.get("factor_overrides")), score_mode=score)
            values = asdict(result)
            report.update(native_success=values.pop("success"), **values)
            report["stage"] = "close"
        report.update(status="completed",stage="completed")
    except Exception as exc:
        report.update(error_type=type(exc).__name__, error=str(exc))
        _save(output, report)
        raise
    _save(output, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="show panel sizes or list the cells of one panel")
    ls.add_argument("--kit-dir", type=Path)
    ls.add_argument("--panel", choices=PANELS)
    job = sub.add_parser("run", help="run one episode; outputs Native and optionally strict success")
    job.add_argument("--kit-dir", type=Path)
    job.add_argument("--robotwin-root", type=Path, required=True)
    mode = job.add_mutually_exclusive_group(required=True)
    mode.add_argument("--panel", choices=PANELS)
    mode.add_argument("--config", type=Path)
    job.add_argument("--cell", type=int)
    job.add_argument("--slot", type=int, default=0)
    job.add_argument("--task")
    job.add_argument("--seed", type=int)
    job.add_argument("--policy-seed", type=int)
    job.add_argument("--instruction")
    policy = job.add_mutually_exclusive_group(required=True)
    policy.add_argument("--policy", help="local module:factory or path.py:factory")
    policy.add_argument("--port", type=int, help="local original GR00T-compatible ZeroMQ REP server")
    job.add_argument("--method-context-id", type=int, help="optional pre-registered context in model server")
    job.add_argument("--method-robot-id", type=int, help="trained model ID for a custom unregistered embodiment")
    job.add_argument("--score-mode", choices=("native","historical"))
    job.add_argument("--execution-steps", type=int, default=8, choices=range(1,17),metavar="1..16")
    job.add_argument("--max-steps", type=int)
    job.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        return run(args)
    root = kit_path(args.kit_dir)
    if args.panel:
        for c in read_panel(root, args.panel):
            print(c["index"], c["task"], c["body"], c["category"], len(c["evaluation_seeds"]), sep="\t")
    else:
        for name in PANELS:
            cells = read_panel(root,name)
            print(name, len(cells), sum(len(c["evaluation_seeds"]) for c in cells), sep="\t")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
