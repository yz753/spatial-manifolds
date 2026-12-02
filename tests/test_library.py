"""Keep scientific methods independent of study runs and their saved outputs."""

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/spatial_manifolds"


class LibraryTests(unittest.TestCase):
    def test_library_does_not_import_study_programs_or_parse_arguments(self):
        for file in PACKAGE.rglob("*.py"):
            with self.subTest(module=file.relative_to(PACKAGE)):
                for node in ast.walk(ast.parse(file.read_text())):
                    if isinstance(node, ast.ImportFrom):
                        names = [node.module or ""]
                    elif isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    else:
                        names = []
                    self.assertFalse(
                        any(
                            name == "scripts"
                            or name.startswith("scripts.")
                            or name in {"_execution", "_assets"}
                            for name in names
                        )
                    )
                    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                        self.assertNotEqual((node.value.id, node.attr), ("sys", "argv"))

    def test_all_methods_import_without_recordings_or_saved_results(self):
        with tempfile.TemporaryDirectory() as folder:
            result_root = Path(folder) / "results"
            env = dict(os.environ)
            env.update(
                PYTHONPATH=str(ROOT / "src"),
                SPATIAL_RESULTS=str(result_root),
                SPATIAL_MANIFOLDS_CONFIG=str(Path(folder) / "no-config.toml"),
                MPLBACKEND="Agg",
                MPLCONFIGDIR=str(Path(folder) / "cache/matplotlib"),
                NUMBA_CACHE_DIR=str(Path(folder) / "cache/numba"),
                XDG_CACHE_HOME=str(Path(folder) / "cache"),
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
            )
            code = (
                "from pathlib import Path\n"
                "import importlib\n"
                f"root = Path({str(PACKAGE)!r})\n"
                'for file in sorted(root.rglob("*.py")):\n'
                '    if file.name == "__init__.py": continue\n'
                '    module = "spatial_manifolds." + ".".join(file.relative_to(root).with_suffix("").parts)\n'
                "    importlib.import_module(module)\n"
                'print("all scientific modules imported")\n'
            )
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=folder,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("all scientific modules imported", result.stdout)
            self.assertFalse(result_root.exists(), "Importing methods must not create analysis outputs.")

    def test_anatomy_uses_original_atlas_labels_before_applying_rules(self):
        import pandas as pd
        from spatial_manifolds.common import paths
        from spatial_manifolds.curation import anatomy

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "classification").mkdir()
            pd.DataFrame(
                {
                    "cell_class_of1": ["GC"],
                    "brain_region": ["relabelled"],
                    "brain_region_atlas": ["ENTm"],
                    "coord_SCs_x": [-3000],
                    "coord_SCs_y": [2000],
                }
            ).to_csv(folder / "classification/cell_classifications_v2.csv", index=False)
            pd.DataFrame(
                {
                    "mouse": [1],
                    "shank_id": [0],
                    "coord_SCs_x": [-3000],
                }
            ).to_csv(folder / "classification/device_contact_id_annotations.csv", index=False)
            anatomy._tables.cache_clear()
            try:
                with patch.object(paths, "DATA_ROOT", folder):
                    self.assertEqual(anatomy.CUR.brain_region.tolist(), ["ENTm"])
                    self.assertEqual(anatomy.SH.loc[(1, 0)], 3000)
            finally:
                anatomy._tables.cache_clear()
