"""Check saved inference, figure boundaries and statistics dispatch."""

import ast
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import statsmodels.formula.api as smf

import run_statistics
from spatial_manifolds.common import paths
from spatial_manifolds.statistics import results
from stats.pupil import stats


class StatisticsTests(unittest.TestCase):
    def test_model_and_test_results_roundtrip_without_fitting(self):
        rng = np.random.default_rng(7)
        data = pd.DataFrame({"x": np.arange(30), "y": np.arange(30) * 0.2 + rng.normal(size=30)})
        model = smf.ols("y ~ x", data).fit()
        test = wilcoxon(data.y - data.x)
        with tempfile.TemporaryDirectory() as folder, patch.object(paths, "STATS_ROOT", Path(folder)):
            values = {}
            results.save_result(values, "model", model)
            results.save_result(values, "paired", test)
            results.save_result(values, "array", np.array([np.nan, 2.0]))
            results.save_result(values, "nested", (model, 12.5))
            results.write_values("roundtrip", values)
            with patch.object(smf, "ols", side_effect=AssertionError("reader fitted a model")):
                saved = results.read_values("roundtrip")
            pd.testing.assert_series_equal(model.params, saved["model"].params)
            pd.testing.assert_series_equal(model.pvalues, saved["model"].pvalues)
            pd.testing.assert_frame_equal(model.cov_params(), saved["model"].cov_params())
            pd.testing.assert_frame_equal(model.conf_int(), saved["model"].conf_int())
            self.assertEqual(saved["paired"].pvalue, test.pvalue)
            self.assertEqual(saved["nested"][1], 12.5)
            np.testing.assert_array_equal(saved["array"], [np.nan, 2.0])
            self.assertIn("estimate", pd.read_csv(Path(folder) / "roundtrip.csv"))

    def test_results_snapshot_mutable_values_and_reject_key_collisions(self):
        values = {}
        data = np.array([1.0, 2.0])
        results.save_result(values, "contrast", data)
        data[0] = 100
        np.testing.assert_array_equal(values["contrast"], [1.0, 2.0])
        results.save_result(values, "contrast", np.array([1.0, 2.0]))
        with self.assertRaisesRegex(ValueError, "Different results"):
            results.save_result(values, "contrast", data)

    def test_pupil_mouse_intercept_and_finite_pair_filter(self):
        rng = np.random.default_rng(41)
        mouse = np.repeat(np.arange(8), 5)
        values = 0.2 + np.repeat(rng.normal(0, 0.7, 8), 5) + rng.normal(0, 0.4, 40)
        values[2] = np.nan
        valid = np.isfinite(values)
        d = pd.DataFrame({"y": values[valid], "mouse": mouse[valid]})
        reference = smf.mixedlm("y ~ 1", d, groups=d.mouse).fit(reml=False)
        got = stats(values, mouse)
        self.assertEqual(got["n"], 39)
        self.assertEqual(got["n_mice"], 8)
        self.assertAlmostEqual(got["p_me"], reference.pvalues["Intercept"])
        self.assertAlmostEqual(got["p"], wilcoxon(values[valid]).pvalue)
        self.assertTrue(np.isnan(stats(values[:4], mouse[:4])["p"]))

    def test_figure_sources_have_no_group_tests_or_inferential_fits(self):
        tests = {
            "wilcoxon",
            "mannwhitneyu",
            "ttest_rel",
            "ttest_ind",
            "binomtest",
            "fisher_exact",
            "kstest",
            "multipletests",
            "hboot",
            "silverman",
            "shuffle_enrichment",
        }
        for source in (paths.REPO_ROOT / "paper/figure_code").glob("*.py"):
            tree = ast.parse(source.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func)
                    self.assertNotIn(name, tests, f"{source.name}:{node.lineno}")
                    self.assertFalse(name.startswith("smf."), f"{source.name}:{node.lineno}")

    def test_paper_measurement_scripts_do_not_run_group_tests(self):
        from analysis_jobs import PAPER_STEPS

        group_tests = {
            "wilcoxon",
            "mannwhitneyu",
            "ttest_rel",
            "ttest_1samp",
            "binomtest",
            "fisher_exact",
            "kruskal",
            "mixedlm",
            "hboot",
        }
        for _, script, _ in PAPER_STEPS:
            if script.startswith("scripts/stats/"):
                continue
            for node in ast.walk(ast.parse((paths.REPO_ROOT / script).read_text())):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func).split(".")[-1]
                    self.assertNotIn(name, group_tests, f"{script}:{node.lineno}")

    def test_all_statistical_catalogue_steps_are_in_paper_statistics(self):
        from analysis_jobs import PAPER_STEPS

        registry = json.loads((paths.REPO_ROOT / "configs/figures.json").read_text())
        paper = run_statistics.selected_jobs(registry, "paper")
        for name, script, args in PAPER_STEPS:
            if script.startswith("scripts/stats/"):
                self.assertIn(name, paper)
                self.assertEqual((script, list(args)), run_statistics.JOBS[name][:2])

    def test_failed_statistics_remove_partial_and_stale_reports(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(paths, "STATS_ROOT", Path(folder)):
            report = Path(folder) / "fig2_supp_rate.json"
            table = report.with_suffix(".csv")
            report.write_text("old result")
            table.write_text("old table")

            def fail(*args, **kwargs):
                report.write_text("partial result")
                table.write_text("partial table")
                raise RuntimeError("fit failed")

            with patch.object(run_statistics, "execute_script", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "fit failed"):
                    run_statistics.main(["--analysis", "fig2_supp_rate"])
            self.assertFalse(report.exists())
            self.assertFalse(table.exists())

    def test_declared_statistics_cover_every_registered_reader(self):
        registry = json.loads((paths.REPO_ROOT / "configs/figures.json").read_text())
        for ident, spec in registry.items():
            required = {
                filename for name in spec.get("statistics", []) for filename in run_statistics.JOBS[name][2]
            }
            for script in [spec["script"], *spec.get("prerequisites", [])]:
                tree = ast.parse((paths.REPO_ROOT / script).read_text())
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id in {"read_value", "read_table", "read_values"}
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                    ):
                        suffix = ".csv" if node.func.id == "read_table" else ".json"
                        self.assertIn(node.args[0].value + suffix, required, ident)

    def test_stats_selection_is_separate_and_dependencies_are_deduplicated(self):
        registry = json.loads((paths.REPO_ROOT / "configs/figures.json").read_text())
        paper = run_statistics.selected_jobs(registry, "paper")
        extra = run_statistics.selected_jobs(registry, "extra")
        self.assertEqual(len(paper), len(set(paper)))
        self.assertFalse(set(paper) & set(extra))
        self.assertLess(paper.index("anatomical_gradient_controls"), paper.index("fig3_anatomy"))
        self.assertTrue(set(run_statistics.PAPER_REPORTS) <= set(paper))
        self.assertNotIn("pupil_disengagement", paper)

    def test_missing_reports_stop_before_drawing(self):
        registry = {"fig06": {"statistics": ["pupil_state"]}}
        with tempfile.TemporaryDirectory() as folder, patch.object(paths, "STATS_ROOT", Path(folder)):
            with self.assertRaisesRegex(FileNotFoundError, "run_statistics.py"):
                run_statistics.check_statistics(registry, ["fig06"])
            for filename in run_statistics.JOBS["pupil_state"][2]:
                (Path(folder) / filename).write_text("pvalue\n0.1\n")
            run_statistics.check_statistics(registry, ["fig06"])

    def test_failure_stops_statistics_before_later_programs(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            stack.enter_context(patch.object(paths, "STATS_ROOT", Path(folder)))
            execute = stack.enter_context(
                patch.object(run_statistics, "execute_script", side_effect=RuntimeError("failed comparison"))
            )
            with self.assertRaisesRegex(RuntimeError, "failed comparison"):
                run_statistics.main(["--figure", "paper"])
            execute.assert_called_once()

    def test_incomplete_statistical_program_is_not_successful(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(paths, "STATS_ROOT", Path(folder)),
            patch.object(run_statistics, "execute_script"),
        ):
            with self.assertRaisesRegex(RuntimeError, "did not produce"):
                run_statistics.main(["--analysis", "pupil_state"])
