"""Check the few behaviours that matter for running paper commands."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from spatial_manifolds.common import paths
import _reference as reference
from _execution import execute_script

import run_analysis


class CommandTests(unittest.TestCase):
    def test_selected_analyses_keep_paper_order(self):
        names = [name for name, _, _ in run_analysis.select_steps(["labels", "contacts"])]
        self.assertEqual(names, ["contacts", "labels"])

    def test_registered_analysis_programs_exist(self):
        for name, script, _ in run_analysis.select_steps(None):
            with self.subTest(analysis=name):
                self.assertTrue((paths.REPO_ROOT / script).is_file(), script)

    def test_program_imports_topics_from_its_working_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "imports.py"
            script.write_text(
                "import numpy as np\n"
                "from spatial_manifolds.common import paths\n"
                "from spatial_manifolds.manifold.toroidal import circ_mean\n"
                "from spatial_manifolds.grid.scores import GridScorer\n"
                "from spatial_manifolds.connectivity.cross_correlograms import _CCH_inner\n"
                "from spatial_manifolds.curation.paper_units import curate\n"
                "from spatial_manifolds.glms.metrics import poisson_pseudoR2\n"
                "from spatial_manifolds.decoding.decoder import circ_err_cm\n"
                "assert (paths.REPO_ROOT / 'configs/paper.toml').is_file()\n"
                "assert np.isclose(circ_mean(np.array([-0.2, 0.2])), 0)\n"
                "assert circ_err_cm(np.array([0]), np.array([99]), n_pos=100)[0] == 2\n"
                "print('topic imports work')\n"
            )
            with patch.object(paths, "RUN_ROOT", root), patch.object(paths, "WORK_ROOT", root / "work"):
                log = execute_script(script)
            self.assertIn("topic imports work", log.read_text())

    def test_unknown_analysis_fails_before_execution(self):
        with self.assertRaisesRegex(ValueError, "Unknown analyses"):
            run_analysis.select_steps(["not_an_analysis"])

    def test_failure_stops_later_analyses(self):
        steps = [("first", "first.py", []), ("second", "second.py", [])]
        with patch.object(run_analysis, "execute_script", side_effect=RuntimeError("failed")) as execute:
            with self.assertRaisesRegex(RuntimeError, "failed"):
                run_analysis.run_steps(steps)
        self.assertEqual(execute.call_count, 1)

    def test_requested_steps_are_run_again_without_a_cache(self):
        steps = [("example", "example.py", [])]
        with patch.object(run_analysis, "execute_script") as execute:
            run_analysis.run_steps(steps)
            run_analysis.run_steps(steps)
        self.assertEqual(execute.call_count, 2)

    def test_full_reanalysis_does_not_overwrite_existing_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "reference"
            (archive / "analysis").mkdir(parents=True)
            (archive / "analysis/result.csv").write_text("archived result")
            run = root / "run"
            data = run / "analysis"
            data.mkdir(parents=True)
            result = data / "result.csv"
            result.write_text("keep me")
            with (
                patch.object(paths, "REFERENCE_ROOT", archive),
                patch.object(paths, "RUN_ROOT", run),
                patch.object(paths, "WORK_ROOT", run / ".work"),
                patch.object(paths, "DATA_ROOT", data),
            ):
                with self.assertRaisesRegex(RuntimeError, "empty analysis directory"):
                    run_analysis.prepare_analysis(full_run=True)
                self.assertEqual(result.read_text(), "keep me")
                with self.assertRaisesRegex(RuntimeError, "not empty"):
                    reference.prepare()
            self.assertEqual(result.read_text(), "keep me")

    def test_subprocess_failure_reports_the_log(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "fail.py"
            script.write_text("print('unreadable recording', flush=True)\nraise SystemExit(3)\n")
            with patch.object(paths, "RUN_ROOT", root), patch.object(paths, "WORK_ROOT", root / "work"):
                with self.assertRaisesRegex(RuntimeError, "unreadable recording"):
                    execute_script(script)
            self.assertIn("unreadable recording", (root / "logs/fail.log").read_text())

    def test_import_ignores_code_and_rejects_traversal(self):
        self.assertIsNone(reference.reference_destination("scripts/figures/AnchorDynamics2026/example.py"))
        self.assertEqual(
            reference.reference_destination("data/population_state/table.csv"),
            Path("analysis/population_state/table.csv"),
        )
        with self.assertRaises(ValueError):
            reference.reference_destination("data/../../outside.csv")

    def test_local_import_and_preparation_leave_source_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "original"
            (original / "data").mkdir(parents=True)
            (original / str(reference.PAPER_FOLDER)).mkdir(parents=True)
            source = original / "data/example.csv"
            source.write_text("value\n1\n")
            archive = root / "reference"
            run = root / "run"
            with (
                patch.object(paths, "REFERENCE_ROOT", archive),
                patch.object(paths, "RUN_ROOT", run),
                patch.object(paths, "DATA_ROOT", run / "analysis"),
                patch.object(reference, "stage_assets"),
            ):
                reference.import_reference(original)
                reference.prepare()
            self.assertEqual(source.read_text(), "value\n1\n")
            self.assertEqual((run / "analysis/example.csv").read_text(), source.read_text())
            self.assertIn(str(original), (run / "input_source.txt").read_text())
