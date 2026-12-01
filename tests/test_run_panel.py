"""Drive the sequential batch runner with a temporary stand-in for the single-slot process."""
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_panel.py"
spec = spec_from_file_location("run_panel", SCRIPT)
runner = module_from_spec(spec)
spec.loader.exec_module(runner)

CHILD = r'''
import hashlib,json,pathlib,sys
opts = dict(zip(sys.argv[1::2],sys.argv[2::2]))
cell,slot = int(opts["--cell"]),int(opts["--slot"])
out = pathlib.Path(opts["--output"])
if slot == 4:
    raise SystemExit(22)
r=dict(panel=opts["--panel"],cell=cell,slot=slot,task="demo",body="arm",
       config_sha256=hashlib.sha256(b"test").hexdigest(),scene_seed=100+cell*10+slot,
       policy_seed=420000+100*cell+slot,status="completed",stage="completed",
       native_success=(slot==0),strict_success=None)
if slot in (2,3):
    r.update(status="error",stage="init" if slot==2 else "rollout",error_type="TestError",error="synthetic")
if slot == 5:
    r["scene_seed"] += 1
out.write_text(json.dumps(r))
sys.exit(0 if r["status"]=="completed" else 1)
'''


class PanelBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/"configs/frozen").mkdir(parents=True)
        (self.root/"test.yml").write_bytes(b"test")
        rows = [dict(index=c,task="demo",body="arm",config="test.yml",
                     config_sha256=hashlib.sha256(b"test").hexdigest(),
                     evaluation_seeds=[100+c*10+i for i in range(6)]) for c in (9,3)]
        (self.root/"configs/frozen/historical-admitted.json").write_text(json.dumps(dict(cells=rows)))
        self.fake = self.root/"single.py"
        self.fake.write_text(CHILD)

    def job(self, slots, cells="9"):
        args=Namespace(kit_dir=self.root,robotwin_root=self.root,out_dir=self.root/"out",
                       panel="historical-admitted",cells=cells,slots=slots,port=5555,
                       policy=None,max_steps=1)
        with redirect_stderr(io.StringIO()),redirect_stdout(io.StringIO()):
            code=runner.run(args,command_prefix=[sys.executable,str(self.fake)])
        report=json.loads((args.out_dir/"summary.json").read_text())
        return code,report

    def test_native_strict_and_error_denominators(self):
        code,report=self.job("0-3",cells="3,9")
        self.assertEqual(code,1)
        self.assertEqual((report["planned"], report["valid"],report["init_error"],report["execution_error"]),
                         (8,4,2,2))
        self.assertEqual(report["native"],dict(success=2,valid=4))
        self.assertEqual(report["strict"],dict(success=0,valid=0))
        self.assertEqual(report["diagnostic_step_cap"],1)
        lines=[json.loads(x) for x in (self.root/"out/episodes.jsonl").read_text().splitlines()]
        self.assertEqual([x["cell"] for x in lines],[9]*4+[3]*4)
        self.assertEqual(lines[0]["policy_seed"],420900)
        with self.assertRaises(FileExistsError):
            self.job("0")  # Previously issued results cannot be mixed into a fresh batch.

    def test_missing_output_stops_with_pending(self):
        _,report=self.job("4,5")
        self.assertEqual((report["missing_result"],report["attempted"],report["pending"]), (1,1,1))
        self.assertEqual(report["status"],"stopped_on_error")

    def test_foreign_scene_excluded(self):
        _,report=self.job("5")
        self.assertEqual(report["invalid_result"],1)
        self.assertEqual(report["valid"],0)

    def test_rejects_bad_selections_before_creating_output(self):
        with self.assertRaisesRegex(ValueError,"Unknown original cell"):
            self.job("0",cells="7")
        with self.assertRaisesRegex(ValueError,"outside"):
            self.job("30")
        self.assertFalse((self.root/"out").exists())


if __name__ == "__main__":
    unittest.main()

