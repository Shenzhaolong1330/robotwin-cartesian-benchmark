"""Portable evaluation panels. Public cell IDs are not always dense."""
from hashlib import sha256
import json
from pathlib import Path

PANELS = {
    **{name: f"configs/frozen/{name}.json" for name in
       ("historical-candidates", "historical-admitted", "full7t", "pair900")},
    **{name: f"configs/variants/{name}/panel.json" for name in ("legacy55","ood13")},
}


def kit_path(path=None):
    candidates = [Path(path)] if path else [Path.cwd(), Path(__file__).resolve().parents[2]]
    for folder in candidates:
        if (folder / PANELS["full7t"]).is_file():
            return folder.resolve()
    raise ValueError("Pass --kit-dir pointing at the unpacked project, which contains configs/.")


def read_panel(root, name):
    return json.loads((root / PANELS[name]).read_bytes())["cells"]


def select(root, panel, index, slot):
    cells = read_panel(root, panel)
    choices = [cell for cell in cells if cell["index"] == index]
    if len(choices) != 1:
        raise ValueError(f"Cell {index} not in {panel}; available: {[c['index'] for c in cells]}")
    cell = choices[0]
    if not 0 <= slot < len(cell["evaluation_seeds"]):
        raise ValueError(f"Evaluation slot out of bounds: {slot}")
    config = (root / cell["config"]).resolve(strict=True)
    if not config.is_relative_to(root) or sha256(config.read_bytes()).hexdigest() != cell["config_sha256"]:
        raise ValueError(f"Portable config integrity mismatch for {panel} cell {index}")
    policy_seed = (cell["policy_seeds"][slot] if "policy_seeds" in cell else
                   420000 + 100 * index + slot)
    return cell, config, cell["evaluation_seeds"][slot], policy_seed
