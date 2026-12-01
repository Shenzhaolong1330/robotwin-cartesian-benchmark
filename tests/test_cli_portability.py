import importlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import yaml

from robotwin_benchmark.cli import body_identity, load_factory, resolve_factory_path
from robotwin_benchmark.panels import PANELS, kit_path, read_panel


class CliPortability(unittest.TestCase):
    def test_all_panel_bodies_match_their_config_and_historical_id(self):
        kit = kit_path(Path(__file__).resolve().parents[1])
        seen = {}
        for panel in PANELS:
            for cell in read_panel(kit, panel):
                config = yaml.safe_load((kit / cell["config"]).read_bytes())
                body, identity = body_identity(config["embodiment"], cell["body"], None)
                seen[body] = identity
        self.assertEqual(seen, {"aloha_agilex": 0, "arx_x5_arx_x5": 1, "franka_panda_franka_panda": 2,
                               "piper_piper": 3, "ur5_wsg_ur5_wsg": 4})

    def test_custom_body_id(self):
        self.assertEqual(body_identity(["research-arm"], None, 8), ("research_arm", 8))
        self.assertEqual(body_identity(["research-arm"], None, None), ("research_arm", None))
        with self.assertRaises(ValueError):
            body_identity(["piper", "piper", 0.6], "piper_piper", 0)
        with self.assertRaises(ValueError):
            body_identity(["aloha-agilex"], "piper_piper", None)

    def test_plugin_imports_target_and_lazy_sibling_after_target_chdir(self):
        cwd = Path.cwd()
        with TemporaryDirectory() as folder, mock.patch.object(sys, "path", list(sys.path)), mock.patch.dict(sys.modules):
            base = Path(folder)
            plugin, simulator = base / "model", base / "sim"
            plugin.mkdir()
            simulator.mkdir()
            (simulator / "kit_test_env.py").write_text("tag = 3")
            (plugin / "kit_test_helper.py").write_text("tag = 4")
            (plugin / "policy.py").write_text("import kit_test_env\ndef create():\n import kit_test_helper\n return kit_test_env.tag + kit_test_helper.tag\n")
            try:
                os.chdir(base)
                spec = resolve_factory_path("model/policy.py:create")
                os.chdir(simulator)
                sys.path.insert(0, str(simulator))
                importlib.invalidate_caches()
                self.assertEqual(load_factory(spec)(), 7)
            finally:
                os.chdir(cwd)
