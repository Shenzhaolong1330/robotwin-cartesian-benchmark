"""Run the batch launcher with simulated per-seed child exits (CPU only)."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

spec = spec_from_file_location("collect_seeds_cli", Path(__file__).resolve().parents[1] / "scripts" / "collect_seeds.py")
batch = module_from_spec(spec)
spec.loader.exec_module(batch)


def test_manifest_keeps_only_verified_accepted_episodes(tmp_path):
    cfg = tmp_path / "cell.yml"
    cfg.write_text("example: true")
    calls = []
    def child(argv, **opts):
        assert argv[:3] == [batch.sys.executable, "-m", "robotwin_benchmark.collection"]
        seed = int(argv[argv.index("--seed") + 1])
        calls.append(seed)
        dest = Path(argv[argv.index("--output") + 1])
        dest.mkdir()
        receipt = dict(seed=seed, config_sha256=batch.file_hash(cfg), task="test")
        if seed == 101:
            receipt.update(status="rejected", stage="corrective", reason="native predicate")
            code = 2
        else:
            data = str(seed).encode()
            (dest / "episode.hdf5").write_bytes(data)
            receipt.update(status="accepted", episode="episode.hdf5", corrective_frames=1,
                           sha256=sha256(data).hexdigest())
            code = 0
        (dest / "receipt.json").write_text(json.dumps(receipt))
        return CompletedProcess(argv, code)

    out = tmp_path / "output"
    result = batch.collect_batch(tmp_path, cfg, "test", "Lift.", 100, 8, 2, out, runner=child)
    assert calls == [100, 101, 102] and result["status"] == "complete"
    assert [x["seed"] for x in result["accepted"]] == [100, 102]
    for item in result["accepted"]:
        assert (out / item["receipt"]).is_file() and (out / item["episode"]).is_file()
    assert json.loads((out / "manifest.json").read_text()) == result
    with pytest.raises(FileExistsError):
        batch.collect_batch(tmp_path, cfg, "test", "Lift.", 100, 8, 2, out, runner=child)


def test_infrastructure_exit_stops_before_next_seed(tmp_path):
    cfg = tmp_path / "test.yml"
    cfg.write_text("test: true")
    error = batch.collect_batch(tmp_path, cfg, "t", "x", 0, 3, 2, tmp_path / "r",
                                runner=lambda *a, **kw: CompletedProcess(a[0], 1))
    assert error["status"] == "error"
    assert error["accepted"] == []
    assert len(error["attempts"]) == 1 and error["attempts"][0]["status"] == "error"
    assert "without a receipt" in error["attempts"][0]["reason"]
