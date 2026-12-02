"""Configuration must preserve task distinctions and command-line path selection."""
import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from spatial_manifolds.common.config import configuration, file_path
from spatial_manifolds.common import paths
from spatial_manifolds.data.binning import get_bin_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_distinct_scientific_scales_are_preserved(self):
        self.assertEqual(get_bin_config("OF1")[("P_x", "P_y")]["smooth_sigma"], 1.5)
        self.assertEqual(get_bin_config("VR")["P"]["smooth_sigma"], 2.5)
        self.assertEqual(get_bin_config("VR")["P"]["bounds"], (0.0, 200.0))
        self.assertEqual(get_bin_config("MCVR")["P"]["bounds"], (0.0, 230.0))
        self.assertEqual(get_bin_config("OF1"), get_bin_config("OF2"))
        self.assertEqual(get_bin_config("MCVR")["P"]["num_bins"], 100)

    def test_shared_settings_are_resolved_from_paper_configuration(self):
        from spatial_manifolds.anchoring.classifier import SMOOTH_SIGMA
        from spatial_manifolds.data.session import BS, TL
        self.assertEqual(SMOOTH_SIGMA, paths.parameter("anchoring", "smooth_sigma"))
        self.assertEqual(BS, paths.parameter("behaviour", "position_bin_cm"))
        self.assertEqual(TL, paths.parameter("behaviour", "track_length_cm"))
        with self.assertRaises(KeyError):
            paths.parameter("behaviour", "missing_setting")

    def test_file_templates_preserve_session_formatting(self):
        # Check every template's syntax; its arguments are supplied at the call site.
        import string
        for name, template in configuration("files.toml")["files"].items():
            with self.subTest(file=name):
                list(string.Formatter().parse(template))
        self.assertEqual(file_path("main_md"), "main.md")

    def test_command_options_are_not_frozen_by_file_catalog_import(self):
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder) / "paths.toml"
            local.write_text('[paths]\nresults = "' + folder + '/outputs"\n')
            code = (
                "import argparse\n"
                "import generate_figures, run_analysis, compare_results\n"
                "from _bootstrap import configure\n"
                f"configure(argparse.Namespace(config={str(local)!r}, ))\n"
                "from spatial_manifolds.common import paths\n"
                f"assert paths.RESULTS_ROOT == __import__('pathlib').Path({str((Path(folder) / 'outputs').resolve())!r}), paths.RESULTS_ROOT\n"
            )
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]))
            env.pop("SPATIAL_RESULTS", None)
            result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_no_machine_specific_paths_in_executable_code(self):
        for folder in (ROOT / "src", ROOT / "scripts", ROOT / "paper"):
            for file in folder.rglob("*.py"):
                for node in ast.walk(ast.parse(file.read_text())):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        with self.subTest(file=file, line=node.lineno):
                            self.assertFalse(node.value.startswith(("/Users/", "/Volumes/", "/home/", "/mnt/")))
