"""Check atlas selection without loading volumes or opening a graphics window."""
import ast
from configparser import ConfigParser
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from spatial_manifolds.curation.atlas import brainrender_atlas

ROOT = Path(__file__).resolve().parents[1]


class AtlasTests(unittest.TestCase):
    def test_exact_version_is_linked_and_environment_is_isolated(self):
        with tempfile.TemporaryDirectory() as folder:
            atlas = Path(folder) / "allen_mouse_10um_v1.2"
            atlas.mkdir()
            (atlas / "sentinel").write_text("unchanged")
            (atlas.parent / "allen_mouse_10um_v2.0").mkdir()
            alias = Path(folder) / "atlas-link"
            alias.symlink_to(atlas, target_is_directory=True)
            with patch.dict(os.environ, {"BRAINGLOBE_CONFIG_DIR": "existing-settings"}):
                with brainrender_atlas(alias) as (name, env):
                    self.assertEqual(name, "allen_mouse_10um")
                    root = Path(env["BRAINGLOBE_CONFIG_DIR"])
                    config = ConfigParser()
                    config.read(root / "bg_config.conf")
                    visible = list(Path(config["default_dirs"]["brainglobe_dir"]).glob(name + "_v*"))
                    self.assertEqual(len(visible), 1)
                    self.assertTrue(visible[0].is_symlink())
                    self.assertEqual(visible[0].resolve(), atlas.resolve())
                    self.assertEqual(os.environ["BRAINGLOBE_CONFIG_DIR"], "existing-settings")
                self.assertFalse(root.exists())
            self.assertEqual((atlas / "sentinel").read_text(), "unchanged")

    def test_missing_atlas_fails_before_rendering(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                with brainrender_atlas(Path(folder) / "missing_v1.2"):
                    self.fail("A missing atlas must not start a renderer or download.")

    def test_figure_passes_configured_atlas_to_subprocess(self):
        source = ast.parse((ROOT / "paper/figure_code/fig3_anatomy.py").read_text())
        function = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "render_brain")
        module = ast.Module(body=[function], type_ignores=[])
        with tempfile.TemporaryDirectory() as folder:
            atlas = Path(folder) / "allen_mouse_10um_v1.2"
            atlas.mkdir()
            output = Path(folder) / "render.png"

            def run(command, **kwargs):
                self.assertEqual(command[-1], "allen_mouse_10um")
                child = ast.parse(command[2])
                scene = next(n for n in ast.walk(child) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "Scene")
                options = {kw.arg: kw.value for kw in scene.keywords}
                self.assertEqual(ast.unparse(options["atlas_name"]), "sys.argv[1]")
                self.assertIs(ast.literal_eval(options["check_latest"]), False)
                self.assertEqual((Path(kwargs["env"]["BRAINGLOBE_CONFIG_DIR"]) / atlas.name).resolve(), atlas.resolve())
                output.write_bytes(b"test render")

            namespace = dict(
                os=os, sys=sys, subprocess=SimpleNamespace(run=run),
                _paths=SimpleNamespace(ATLAS_ROOT=atlas), brainrender_atlas=brainrender_atlas,
                DC_PATH="contacts.csv", REGION_GREY={1: .96, 3: .8, 4: .69}, COL_CONTACT="#ff6500",
            )
            exec(compile(module, "figure_render_test", "exec"), namespace)
            self.assertEqual(namespace["render_brain"](25, str(output)), str(output))
