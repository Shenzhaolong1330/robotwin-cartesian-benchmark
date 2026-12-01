from pathlib import Path

import pytest
from robotwin_benchmark.panels import PANELS, read_panel, select


ROOT = Path(__file__).resolve().parents[1]


def test_release_catalogs_and_admission():
    expected = {"historical-candidates": 589, "historical-admitted": 136,
                "full7t": 4, "pair900": 3, "legacy55": 55, "ood13": 13}
    assert set(expected) == set(PANELS)
    for name, n in expected.items():
        cells = read_panel(ROOT, name)
        assert len(cells) == n
        assert len({c["index"] for c in cells}) == n
        for cell in cells:
            _, cfg, seed, _ = select(ROOT, name, cell["index"], 19)
            assert cfg.is_file() and len(set(cell["evaluation_seeds"])) == 20
            assert seed == cell["evaluation_seeds"][-1]
    candidates = {c["index"]: c for c in read_panel(ROOT, "historical-candidates")}
    for cell in read_panel(ROOT, "historical-admitted"):
        original = candidates[cell["index"]]
        assert original["task"] == cell["task"] and original["config_sha256"] == cell["config_sha256"]
        assert original["evaluation_seeds"] == cell["evaluation_seeds"]
    with pytest.raises(ValueError):
        select(ROOT, "full7t", 0, -1)


def test_pair900_and_full7t_preserve_independent_identity():
    pair, _, _, pair_policy_seed = select(ROOT, "pair900", 0, 0)
    held, _, _, held_policy_seed = select(ROOT, "full7t", 0, 0)
    assert pair["body"] == "ur5_wsg_ur5_wsg" and pair["task"] == "move_can_pot"
    assert held["body"] == "piper_piper" and held["task"] == "beat_block_hammer"
    assert pair_policy_seed != held_policy_seed
