"""Check cluster job coverage, batch boundaries and failure-safe staging."""

import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from analysis_jobs import (
    ALL_SESSIONS,
    MULTISHANK_SESSIONS,
    BORDER_SESSIONS,
    ASSAYS,
    Job,
    classification_directory,
    make_jobs,
    sessions,
)
import run_eddie
from eddie import submit as backend
from spatial_manifolds.common.config import file_path


class EddieTests(unittest.TestCase):
    def test_original_cohorts_remain_distinct(self):
        self.assertEqual(len(sessions(ALL_SESSIONS)), 91)
        self.assertEqual(len(sessions(MULTISHANK_SESSIONS)), 50)
        self.assertEqual(len(sessions(BORDER_SESSIONS)), 81)
        self.assertIn((25, 26), sessions(MULTISHANK_SESSIONS))
        self.assertNotIn((25, 26), sessions(ALL_SESSIONS))
        self.assertIn((28, 25), sessions(BORDER_SESSIONS))
        self.assertNotIn((28, 25), sessions(ALL_SESSIONS))

    def test_all_original_programs_and_exact_batch_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = classification_directory(root, 29, 23)
            directory.mkdir(parents=True)
            pd.DataFrame({"cluster_id": range(51)}).to_csv(
                file_path("encoding_classification", root=directory, mouse=29, day=23), index=False
            )
            (directory / file_path("batch_complete")).touch()
            jobs = make_jobs("encoding_all_assays", root, root / "scratch", 29, 23)
            jobs += make_jobs("shifted_border_scores", root, root / "scratch", 29, 23)
            self.assertEqual(set(j.assay for j in jobs), {*ASSAYS, "encoding_parameter_validation", "shifted_border_scores"})
            batches = [j for j in jobs if j.assay == "encoding_cell_number_vr"]
            self.assertEqual([j.args[j.args.index("--cell_start") + 1] for j in batches], ["0", "50"])
            self.assertEqual([j.args[j.args.index("--cell_end") + 1] for j in batches], ["50", "51"])
            self.assertEqual(len([j for j in jobs if j.assay == "encoding_pairwise_vr"]), 11)
            self.assertEqual(len([j for j in jobs if j.assay == "encoding_medial_lateral_non_grid_open_field"]), 2)
            for job in jobs:
                self.assertEqual(job.cores, 16)
                self.assertEqual(job.memory_gb, 16 if job.assay == "shifted_border_scores" else 19)

    def test_no_old_result_table_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(FileNotFoundError, "classify"):
                make_jobs("encoding_cell_number_vr", root, root, 29, 23)

    def test_preview_never_submits(self):
        with patch.object(run_eddie, "qsub") as submit, contextlib.redirect_stdout(io.StringIO()) as output:
            run_eddie.main(["--analysis", "shifted_border_scores", "--mouse", "29", "--day", "23"])
        submit.assert_not_called()
        self.assertIn("2 compute jobs + 2 stage-out jobs previewed; nothing submitted", output.getvalue())

    def test_qsub_uses_returned_job_id_and_propagates_failure(self):
        with patch.object(
            backend.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "12345\n", "")
        ) as call:
            self.assertEqual(run_eddie.qsub(Path("stage.sh"), Path("logs"), hold="9876"), "12345")
            self.assertIn("-hold_jid", call.call_args.args[0])
            self.assertIn("9876", call.call_args.args[0])
            self.assertTrue(call.call_args.kwargs["check"])
        with patch.object(backend.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "qsub")):
            with self.assertRaises(subprocess.CalledProcessError):
                run_eddie.qsub(Path("compute.sh"), Path("logs"))

    def test_shell_quoting_and_staging_only_successful_outputs(self):
        job = Job("shifted_border_scores", "test_border", "scripts.grid.compute_shifted_border_scores", ())
        with tempfile.TemporaryDirectory(prefix="eddie ' space ") as folder:
            root = Path(folder)
            scratch, persistent = root / "scratch", root / "persistent"
            compute = run_eddie.compute_script(
                job, scratch, root / "paths ' local.toml", Path("/bin/false")
            )
            checked = subprocess.run(["bash", "-n"], input=compute, text=True, capture_output=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            failed = subprocess.run(["bash"], input=compute, text=True, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((scratch / job.directory / ".complete").exists())
            stage = run_eddie.stage_script(job, scratch, persistent)
            failed_stage = subprocess.run(["bash"], input=stage, text=True, capture_output=True)
            self.assertNotEqual(failed_stage.returncode, 0)
            self.assertFalse(persistent.exists())
            output = scratch / job.directory
            output.mkdir(parents=True, exist_ok=True)
            (output / "cell.csv").write_text("value\n1\n")
            (output / "partial.csv.tmp").write_text("partial")
            (output / ".complete").touch()
            passed = subprocess.run(["bash"], input=stage, text=True, capture_output=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertEqual((persistent / job.directory / "cell.csv").read_text(), "value\n1\n")
            self.assertFalse((persistent / job.directory / "partial.csv.tmp").exists())
            (output / "cell.csv").write_text("changed")
            subprocess.run(["bash"], input=stage, text=True, check=True)
            self.assertEqual((persistent / job.directory / "cell.csv").read_text(), "value\n1\n")

    def test_scheduler_calls_portable_analysis_command(self):
        job = Job('classify_cell_types', 'classification_w2', None, ('--worker', '2', '--workers', '8'))
        content = run_eddie.compute_script(job, Path('/tmp/scratch'), Path('/tmp/paths.toml'), Path('/bin/python'))
        self.assertIn('scripts/run_analysis.py', content)
        self.assertIn('--analysis classify_cell_types --worker 2 --workers 8', content)
        self.assertNotIn('--output-dir', content)

    def test_ordinary_analysis_can_be_submitted_as_workers(self):
        with patch.object(run_eddie, 'qsub') as submit, contextlib.redirect_stdout(io.StringIO()) as output:
            run_eddie.main(['--analysis', 'classify_cell_types', '--workers', '3'])
        submit.assert_not_called()
        self.assertIn('3 compute jobs + 0 stage-out jobs previewed', output.getvalue())
