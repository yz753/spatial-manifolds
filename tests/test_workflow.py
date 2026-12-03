"""Keep the public workflow complete and dispatchable without running recordings."""

from pathlib import Path
import re
import shlex
import unittest
from unittest.mock import patch

import analysis_jobs
import run_analysis
from spatial_manifolds.common import paths


class WorkflowTests(unittest.TestCase):
    def test_guides_partition_analyses_in_catalogue_order(self):
        scopes = {}
        for filename, steps in (
            ("analysis_workflow_readme.md", analysis_jobs.PAPER_STEPS),
            ("additional_analyses.md", analysis_jobs.ADDITIONAL_STEPS),
        ):
            guide = (paths.REPO_ROOT / filename).read_text()
            names = re.findall(r"^python scripts/run_analysis.py --analysis (\w+)", guide, re.M)
            # Eddie's single-batch example is separate from the ordinary catalogue.
            names = [name for name in names if name not in analysis_jobs.ANALYSES]
            self.assertEqual(names, [name for name, script, _ in steps if not (filename == "analysis_workflow_readme.md" and script.startswith("scripts/stats/"))])
            scopes[filename] = set(names)
        self.assertFalse(set.intersection(*scopes.values()))
        self.assertEqual(set.union(*scopes.values()), {name for name, script, _ in analysis_jobs.STEPS} - {name for name, script, _ in analysis_jobs.PAPER_STEPS if script.startswith("scripts/stats/")})

    def test_eddie_jobs_are_documented_with_aims_in_additional_guide(self):
        guide = (paths.REPO_ROOT / "additional_analyses.md").read_text()
        eddie = set(re.findall(r"^python scripts/run_eddie.py --analysis (\w+)", guide, re.M))
        self.assertTrue(set(analysis_jobs.ANALYSES) - {"encoding_all_assays"} <= eddie)
        table = guide.split("## 1.", 1)[1].split("## 2.", 1)[0]
        self.assertIn("| Analysis | Aim |", table)
        for name in analysis_jobs.ANALYSES:
            self.assertRegex(table, rf"\| `{name}` \| [^|]+ \|")
        for name, _, _ in analysis_jobs.STEPS:
            self.assertNotIn(f"| `{name}` |", table)
        self.assertIn("All remaining analyses run on the local machine.", table)

    def test_guides_use_separate_complete_figure_sets(self):
        import json
        from generate_figures import select_figures

        figures = json.loads((paths.REPO_ROOT / "configs/figures.json").read_text())
        for filename, extra in (("analysis_workflow_readme.md", False), ("additional_analyses.md", True)):
            guide = (paths.REPO_ROOT / filename).read_text()
            selections = re.findall(r"^python scripts/generate_figures.py --figure (\w+) --both$", guide, re.M)
            ids = [ident for selection in selections for ident in select_figures(figures, selection)]
            self.assertEqual(ids, [ident for ident, spec in figures.items() if (spec["group"] == "extra") == extra])
            self.assertNotIn("--figure all --both", guide)
            formats = set(re.findall(r"^python scripts/build_manuscript.py --format (\w+)$", guide, re.M))
            self.assertEqual(formats, {"extra"} if extra else {"cell", "nature", "docx"})
        main = (paths.REPO_ROOT / "README.md").read_text()
        self.assertIn("](analysis_workflow_readme.md)", main)
        self.assertIn("](additional_analyses.md)", main)

    def test_every_documented_scientific_command_dispatches_without_computation(self):
        guide = "\n".join((paths.REPO_ROOT / name).read_text() for name in ("analysis_workflow_readme.md", "additional_analyses.md"))
        commands = re.findall(r"^(?:NULL=1 )?python scripts/run_analysis.py (.+)$", guide, re.M)
        for command in commands:
            with (
                self.subTest(command=command),
                patch.object(run_analysis, "prepare_analysis"),
                patch.object(run_analysis, "run_steps") as run_steps,
                patch.object(run_analysis, "run_batch") as run_batch,
            ):
                run_analysis.main(shlex.split(command))
                self.assertEqual(run_steps.call_count + run_batch.call_count, 1)

    def test_additional_dependencies_and_worker_arguments(self):
        order = {name: i for i, (name, _, _) in enumerate(analysis_jobs.STEPS)}
        for producer, consumer in (
            ("extract_waveforms", "merge_waveforms"),
            ("legacy_cell_classifications", "attractor_population_cache"),
            ("merge_waveforms", "exclude_isi_violations_before_anatomy"),
            ("exclude_isi_violations_before_anatomy", "estimate_anatomical_boundaries"),
            ("estimate_anatomical_boundaries", "apply_anatomical_regions"),
            ("apply_anatomical_regions", "exclude_isi_violations_after_anatomy"),
            ("exclude_isi_violations_after_anatomy", "anchoring_labels"),
            ("attractor_noise_calibration", "attractor_session_simulation"),
            ("attractor_population_cache", "attractor_noise_calibration"),
            ("trial_rate_map_summaries", "trial_map_shift_null"),
            ("pupil_and_gaze", "theta_frequency_amplitude"),
            ("theta_frequency_amplitude", "spike_theta_phase_locking"),
            ("gamma_events", "gamma_event_statistics"),
            ("theta_frequency_amplitude", "regional_speed_theta_coupling"),
            ("speed_gain_by_state", "speed_gain_summary"),
            ("anatomical_gradient_controls", "population_agreement_predictors"),
            ("theta_frequency_amplitude", "speed_tuning"),
            ("speed_tuning", "unexpected_speed_firing"),
            ("attractor_population_cache", "attractor_population_search"),
            ("attractor_population_search", "attractor_search_position_controls"),
            ("attractor_population_search", "attractor_search_drift_controls"),
            ("attractor_population_search", "attractor_recruited_cell_examples"),
            ("grid_drift_vs_remapping", "grid_phase_diffusion_model"),
            ("manifold_trial_maps", "manifold_track_alignment"),
            ("manifold_time_binned_activity", "manifold_embeddings_and_topology"),
            ("theta_cycle_spectra", "theta_spectral_components"),
            ("theta_spectral_components", "theta_components_position_decoding"),
            ("speed_theta_sliding_windows", "speed_theta_time_course"),
            ("encoding_vr_linear_nonlinear", "merge_vr_linear_nonlinear"),
            ("multicontext_anchoring_labels", "multicontext_anchoring"),
            ("multicontext_stop_learning", "multicontext_anchoring"),
        ):
            with self.subTest(producer=producer, consumer=consumer):
                self.assertLess(order[producer], order[consumer])
        self.assertEqual(analysis_jobs.step_arguments("encoding_vr_linear_nonlinear"), ["0", "1"])
        self.assertEqual(analysis_jobs.step_arguments("merge_vr_linear_nonlinear"), [])
        for name in analysis_jobs.WORKER_STEPS - {"classify_cell_types", "monosynaptic_connections"}:
            self.assertEqual(analysis_jobs.step_arguments(name, 2, 3), ["2", "3"])

    def test_all_study_programs_are_accounted_for(self):
        registered = {script for _, script, _ in analysis_jobs.STEPS}
        registered |= {"scripts/encoding/" + program + ".py" for program, *_ in analysis_jobs.ASSAYS.values()}
        registered |= {
            "scripts/encoding/classify_cells.py",
            "scripts/encoding/parameter_validation.py",
            "scripts/grid/compute_shifted_border_scores.py",
        }
        documented_helpers = {
            "scripts/curation/view_waveforms.py",
        }
        from run_statistics import JOBS
        registered |= {program for program, _, _ in JOBS.values()}
        programs = {
            str(p.relative_to(paths.REPO_ROOT))
            for p in (paths.REPO_ROOT / "scripts").glob("*/*.py")
            if p.parent.name not in {"eddie", "manuscript"} and p.name != "__init__.py"
        }
        self.assertEqual(programs - registered, documented_helpers)
        for program in registered:
            self.assertTrue((paths.REPO_ROOT / program).is_file(), program)

    def test_public_names_are_unique_and_old_ambiguous_commands_are_rejected(self):
        names = [name for name, _, _ in analysis_jobs.STEPS] + list(analysis_jobs.ANALYSES)
        self.assertEqual(len(names), len(set(names)))
        for old in (
            "extra_vr",
            "extra_of",
            "medlat_vr",
            "monosyn",
            "theta_extra",
            "attractor_s001",
            "fig4_controls",
            "eye",
            "adi",
        ):
            self.assertNotIn(old, names)

    def test_unapproved_manuscript_reconstructions_are_not_runnable(self):
        names = {name for name, _, _ in analysis_jobs.STEPS}
        for name, script in (
            ("pupil_calibration", "scripts/stats/pupil_calibration.py"),
            ("pupil_performance", "scripts/stats/pupil_performance.py"),
        ):
            self.assertNotIn(name, names)
            self.assertFalse((paths.REPO_ROOT / script).exists())
