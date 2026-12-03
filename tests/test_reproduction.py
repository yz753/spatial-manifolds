"""Check paper-build ordering and failure handling without running recordings."""

from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import reproduce_paper
from analysis_jobs import ADDITIONAL_STEPS, PAPER_STEPS, WORKER_STEPS
from spatial_manifolds.common import paths


class ReproductionTests(unittest.TestCase):
    def test_paper_order_workers_reports_figures_and_all_formats(self):
        calls = []
        def command(script, *args):
            calls.append((script, list(args)))
        def report(script, *args, **kwargs):
            calls.append((str(script.relative_to(paths.REPO_ROOT)), kwargs))
        with (
            patch.object(reproduce_paper, "check_inputs_and_outputs") as check,
            patch.object(reproduce_paper, "command", side_effect=command),
            patch.object(reproduce_paper, "execute_script", side_effect=report),
        ):
            reproduce_paper.main(["--workers", "8"])
        check.assert_called_once()
        analysis_calls = [args for script, args in calls if script == "scripts/run_analysis.py"]
        self.assertEqual([args[1] for args in analysis_calls], [name for name, script, _ in PAPER_STEPS if not script.startswith("scripts/stats/")])
        self.assertFalse({args[1] for args in analysis_calls} & {name for name, _, _ in ADDITIONAL_STEPS})
        for args in analysis_calls:
            if args[1] in WORKER_STEPS or args[1] == "merge_anchoring_labels":
                self.assertEqual(args[2:], ["--workers", "8"])
            else:
                self.assertEqual(args[2:], [])
            self.assertNotIn("--worker", args)
        rate = calls.index(("scripts/run_statistics.py", ["--figure", "paper"]))
        figures = calls.index(("scripts/generate_figures.py", ["--figure", "paper", "--both"]))
        cache = calls.index(("scripts/run_analysis.py", ["--analysis", "graphical_abstract_cache"]))
        graphical = next(i for i, (script, _) in enumerate(calls) if script.endswith("graphical_abstract.py"))
        self.assertLess(rate, figures)
        self.assertTrue(figures < cache < graphical)
        self.assertEqual(calls[graphical + 1:], [
            ("scripts/build_manuscript.py", ["--format", name]) for name in ("cell", "nature", "docx")
        ])

    def test_failure_stops_before_consumers_or_later_builds(self):
        for failing in ("merge_cell_types", "scripts/run_statistics.py", "scripts/generate_figures.py", "scripts/build_manuscript.py"):
            calls = []
            def command(script, *args):
                calls.append((script, args))
                if failing == script or failing in args:
                    raise subprocess.CalledProcessError(1, ["python", script, *args])
            with (
                self.subTest(failing=failing),
                patch.object(reproduce_paper, "check_inputs_and_outputs"),
                patch.object(reproduce_paper, "command", side_effect=command),
                patch.object(reproduce_paper, "execute_script"),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                reproduce_paper.main([])
            self.assertTrue(failing == calls[-1][0] or failing in calls[-1][1])
            if failing == "merge_cell_types":
                self.assertEqual([args[1] for _, args in calls], ["probe_contacts", "classify_cell_types", "merge_cell_types"])

    def test_check_and_invalid_workers_never_start_work(self):
        with (
            patch.object(reproduce_paper, "check_inputs_and_outputs") as check,
            patch.object(reproduce_paper, "reproduce_paper") as run,
        ):
            reproduce_paper.main(["--check"])
            check.assert_called_once()
            run.assert_not_called()
            check.reset_mock()
            with self.assertRaises(SystemExit):
                reproduce_paper.main(["--workers", "0"])
            check.assert_not_called()
            run.assert_not_called()

    def test_single_format_and_config_are_forwarded(self):
        with (
            patch.object(reproduce_paper, "check_inputs_and_outputs"),
            patch.object(reproduce_paper, "configure") as configure,
            patch.object(reproduce_paper, "reproduce_paper") as run,
        ):
            reproduce_paper.main(["--format", "docx", "--config", "custom.toml"])
        self.assertEqual(configure.call_args.args[0].config, "custom.toml")
        run.assert_called_once_with(1, ("docx",))

    def test_commands_use_this_checkout_and_propagate_failure(self):
        with patch.object(reproduce_paper.subprocess, "run") as run:
            reproduce_paper.command("scripts/run_analysis.py", "--analysis", "probe_contacts")
        self.assertEqual(run.call_args.args[0][1], str(reproduce_paper.ROOT / "scripts/run_analysis.py"))
        self.assertEqual(run.call_args.kwargs, {"cwd": reproduce_paper.ROOT, "check": True})

    def test_preflight_needs_supplied_inputs_but_no_derived_tables(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            inputs = {key: root / key for key in ("lfp", "eye", "atlas", "histology", "eye_crops", "cluster_anatomy")}
            for key, path in inputs.items():
                if key in ("eye_crops", "cluster_anatomy"):
                    path.write_text("input")
                else:
                    path.mkdir()
            (inputs["histology"] / "sections.png").write_bytes(b"image")
            (root / "configs").mkdir()
            (root / "configs/figures.json").write_text(json.dumps({
                "fig01": {"group": "main", "required_external_inputs": {"histology": ["sections.png"]},
                          "required_derived_inputs": ["not_built_yet.csv"]},
                "fige01": {"group": "extra", "required_external_inputs": {"histology": ["extra.png"]}},
            }))
            stack.enter_context(patch("run_analysis.check_inputs"))
            stack.enter_context(patch.object(paths, "configured", side_effect=inputs.__getitem__))
            stack.enter_context(patch.object(paths, "REPO_ROOT", root))
            output_names = ("DATA_ROOT", "STATS_ROOT", "WORK_ROOT", "FIGURES_ROOT", "MANUSCRIPT_ROOT")
            for name in output_names:
                stack.enter_context(patch.object(paths, name, root / name))
            reproduce_paper.check_inputs_and_outputs()
            self.assertFalse(any((root / name).exists() for name in output_names))
            inputs["eye_crops"].unlink()
            with self.assertRaisesRegex(FileNotFoundError, "eye_crops"):
                reproduce_paper.check_inputs_and_outputs()
            inputs["eye_crops"].write_text("input")
            for name in output_names:
                output = root / name
                output.mkdir()
                saved = output / "existing.csv"
                saved.write_text("keep this result")
                with self.subTest(output=name), self.assertRaisesRegex(FileExistsError, "fresh output"):
                    reproduce_paper.check_inputs_and_outputs()
                self.assertEqual(saved.read_text(), "keep this result")
                saved.unlink()
            reproduce_paper.check_inputs_and_outputs()
