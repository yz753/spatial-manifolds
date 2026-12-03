"""Check the few behaviours that matter for running paper commands."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from spatial_manifolds.common import paths
import _assets as assets
from _execution import execute_script

import run_analysis


class CommandTests(unittest.TestCase):
    def test_selected_analyses_keep_paper_order(self):
        names = [name for name, _, _ in run_analysis.select_steps(["anchoring_labels", "probe_contacts"])]
        self.assertEqual(names, ["probe_contacts", "anchoring_labels"])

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
            with patch.object(paths, "LOG_ROOT", root / "logs"), patch.object(paths, "WORK_ROOT", root / "work"):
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

    def test_omitted_worker_launches_concurrent_processes_and_waits_even_on_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                script = root / "worker.py"
                script.write_text(
                    "import argparse, time\n"
                    "from pathlib import Path\n"
                    "p = argparse.ArgumentParser()\n"
                    "p.add_argument('--worker', type=int)\n"
                    "p.add_argument('--workers', type=int)\n"
                    "a = p.parse_args()\n"
                    "root = Path(__file__).parent\n"
                    "(root / f'started_{a.worker}').touch()\n"
                    "deadline = time.monotonic() + 10\n"
                    "while len(list(root.glob('started_*'))) != a.workers:\n"
                    "    if time.monotonic() > deadline:\n"
                    "        raise RuntimeError('workers did not start concurrently')\n"
                    "    time.sleep(0.01)\n"
                    "print(f'worker {a.worker} of {a.workers}', flush=True)\n"
                    f"if {fail!r} and a.worker == 0:\n"
                    "    raise RuntimeError('deliberate worker failure')\n"
                    "time.sleep(0.1)\n"
                    "(root / f'finished_{a.worker}').touch()\n"
                )
                with (
                    patch.object(run_analysis, "STEPS", [("classify_cell_types", str(script), [])]),
                    patch.object(run_analysis, "prepare_analysis"),
                    patch.object(paths, "LOG_ROOT", root / "logs"),
                    patch.object(paths, "WORK_ROOT", root / "work"),
                    patch.object(paths, "STATS_ROOT", root / "stats"),
                ):
                    args = ["--analysis", "classify_cell_types", "--workers", "8"]
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "deliberate worker failure"):
                            run_analysis.main(args)
                    else:
                        run_analysis.main(args)
                self.assertEqual(len(list(root.glob("started_*"))), 8)
                expected = set(range(1 if fail else 0, 8))
                self.assertEqual({int(p.name.split('_')[1]) for p in root.glob("finished_*")}, expected)
                self.assertEqual(len(list((root / "logs").glob("*.log"))), 8)
                for worker in range(8):
                    log = root / f"logs/classify_cell_types_w{worker}.log"
                    self.assertIn(f"worker {worker} of 8", log.read_text())

    def test_explicit_worker_runs_only_that_part_for_every_supported_analysis(self):
        for name in run_analysis.WORKER_STEPS:
            with (
                self.subTest(analysis=name),
                patch.object(run_analysis, "prepare_analysis"),
                patch.object(run_analysis, "execute_script") as execute,
                patch.object(run_analysis, "run_workers") as launch_all,
            ):
                run_analysis.main(["--analysis", name, "--worker", "3", "--workers", "8"])
                launch_all.assert_not_called()
                execute.assert_called_once()
                expected = (["--worker", "3", "--workers", "8"] if name == "classify_cell_types"
                            else (["batch"] if name == "monosynaptic_connections" else []) + ["3", "8"])
                self.assertEqual(execute.call_args.args[1], expected)
                self.assertEqual(execute.call_args.kwargs["log_name"], f"{name}_w3")

    def test_no_worker_options_runs_one_complete_worker(self):
        with (
            patch.object(run_analysis, "prepare_analysis"),
            patch.object(run_analysis, "execute_script") as execute,
            patch.object(run_analysis, "run_workers") as launch_all,
        ):
            run_analysis.main(["--analysis", "classify_cell_types"])
        launch_all.assert_not_called()
        execute.assert_called_once()
        self.assertEqual(execute.call_args.args[1], ["--worker", "0", "--workers", "1"])

    def test_worker_check_launches_nothing(self):
        with (
            patch.object(run_analysis, "prepare_analysis") as prepare,
            patch.object(run_analysis, "execute_script") as execute,
            patch.object(run_analysis, "run_workers") as launch_all,
            patch.object(run_analysis, "check_inputs") as check,
        ):
            run_analysis.main(["--analysis", "classify_cell_types", "--workers", "8", "--check"])
        check.assert_called_once()
        prepare.assert_not_called()
        execute.assert_not_called()
        launch_all.assert_not_called()

    def test_invalid_worker_options_fail_before_creating_outputs(self):
        for name, options in (
            ("classify_cell_types", ["--workers", "0"]),
            ("classify_cell_types", ["--workers", "-1"]),
            ("classify_cell_types", ["--workers", "8", "--worker", "-1"]),
            ("classify_cell_types", ["--workers", "8", "--worker", "8"]),
            ("probe_contacts", ["--workers", "8"]),
        ):
            with (
                self.subTest(analysis=name, options=options),
                patch.object(run_analysis, "prepare_analysis") as prepare,
                patch.object(run_analysis, "execute_script") as execute,
                patch.object(run_analysis, "run_workers") as launch_all,
            ):
                with self.assertRaises(ValueError):
                    run_analysis.main(["--analysis", name, *options])
                prepare.assert_not_called()
                execute.assert_not_called()
                launch_all.assert_not_called()

    def test_merge_worker_count_does_not_launch_parallel_merges(self):
        with (
            patch.object(run_analysis, "prepare_analysis"),
            patch.object(run_analysis, "execute_script") as execute,
            patch.object(run_analysis, "run_workers") as launch_all,
        ):
            run_analysis.main(["--analysis", "merge_anchoring_labels", "--workers", "8"])
        launch_all.assert_not_called()
        execute.assert_called_once()
        self.assertEqual(execute.call_args.args[1], ["--workers", "8"])
        self.assertEqual(execute.call_args.kwargs["log_name"], "merge_anchoring_labels")

    def test_session_batches_do_not_launch_workers(self):
        with patch.object(run_analysis, "run_batch") as run_batch:
            args = ["--analysis", "classify_encoding_cells", "--mouse", "20", "--day", "14"]
            run_analysis.main(args)
            run_batch.assert_called_once()
            run_batch.reset_mock()
            for options in (["--workers", "8"], ["--worker", "0"]):
                with self.assertRaises(SystemExit) as error:
                    run_analysis.main([*args, *options])
                self.assertEqual(error.exception.code, 2)
            run_batch.assert_not_called()

    def test_no_implicit_full_dataset_run(self):
        with patch.object(run_analysis, "run_steps") as execute:
            with self.assertRaises(SystemExit) as exc:
                run_analysis.main([])
        self.assertEqual(exc.exception.code, 2)
        execute.assert_not_called()

    def test_subprocess_failure_reports_the_log(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "fail.py"
            script.write_text("print('unreadable recording', flush=True)\nraise SystemExit(3)\n")
            with patch.object(paths, "LOG_ROOT", root / "logs"), patch.object(paths, "WORK_ROOT", root / "work"):
                with self.assertRaisesRegex(RuntimeError, "unreadable recording"):
                    execute_script(script)
            self.assertIn("unreadable recording", (root / "logs/fail.log").read_text())

    def test_preparing_output_folders_does_not_import_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch.object(paths, "DATA_ROOT", root / "analysis"),
                patch.object(paths, "WORK_ROOT", root / ".work"),
                patch.object(paths, "STATS_ROOT", root / "stats"),
            ):
                run_analysis.prepare_analysis()
            self.assertTrue((root / "analysis/population_state").is_dir())
            self.assertFalse(any(p.is_file() for p in root.rglob("*")))

    def test_assets_only_stage_authored_illustrations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "paper/assets").mkdir(parents=True)
            (root / "paper/assets/schematic.svg").write_text("drawing")
            (root / "results/old").mkdir(parents=True)
            (root / "results/old/table.csv").write_text("old results")
            with patch.object(paths, "REPO_ROOT", root), patch.object(paths, "WORK_ROOT", root / "work"):
                assets.stage_assets()
            self.assertEqual([p.name for p in (root / "work").iterdir()], ["schematic.svg"])

    def test_analysis_consumers_follow_their_producers(self):
        order = {name: i for i, (name, _, _) in enumerate(run_analysis.STEPS)}
        for producer, consumer in (
            ("classify_cell_types", "merge_cell_types"), ("merge_cell_types", "preserve_atlas_regions"),
            ("anchoring_labels", "merge_anchoring_labels"), ("merge_anchoring_labels", "cell_population_agreement"), ("pupil_and_gaze", "anchoring_dependence_by_cell_type"), ("unit_summary", "regional_anchoring_behaviour"),
            ("regional_anchoring_behaviour", "gamma_events"), ("attractor_population_cache", "attractor_reliability"),
            ("attractor_population_cache", "attractor_multibump"), ("encoding_open_field_tuning", "merge_open_field_tuning"), ("merge_open_field_tuning", "open_field_tuning_examples"),
        ):
            with self.subTest(producer=producer, consumer=consumer):
                self.assertLess(order[producer], order[consumer])

    def test_waveforms_and_connectivity_run_the_full_dataset(self):
        arguments = {name: args for name, _, args in run_analysis.STEPS}
        self.assertEqual(arguments["extract_waveforms"], ["0", "1"])
        self.assertEqual(arguments["monosynaptic_connections"], ["batch", "0", "1"])

    def test_input_check_does_not_create_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            nwb = root / "recordings"
            session = nwb / "M20/D14/VR"
            session.mkdir(parents=True)
            (session / "test_beh.nwb").write_bytes(b"")
            with (
                patch.object(paths, "NWB_ROOT", nwb),
                patch.object(paths, "DATA_ROOT", root / "outputs"),
            ):
                run_analysis.check_inputs(run_analysis.select_steps(["probe_contacts"]))
            self.assertFalse((root / "outputs").exists())

    def test_input_check_rejects_empty_recording_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(paths, "NWB_ROOT", Path(folder)):
                with self.assertRaisesRegex(FileNotFoundError, "No VR behaviour"):
                    run_analysis.check_inputs(run_analysis.select_steps(["probe_contacts"]))

    def test_failed_batch_does_not_get_completion_marker(self):
        from analysis_jobs import single_batch
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'batch'
            job = single_batch('encoding_cell_number_vr', 29, 23, 0, 2)
            with patch.object(run_analysis, 'execute_script', side_effect=RuntimeError('fit failed')):
                with self.assertRaisesRegex(RuntimeError, 'fit failed'):
                    run_analysis.run_batch(job, output)
            self.assertFalse((output / '.complete').exists())

    def test_statistics_transcript_uses_stats_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / 'stats.py'
            script.write_text("print('estimate = 0.25')\n")
            with patch.object(paths, 'STATS_ROOT', root / 'stats'), patch.object(paths, 'WORK_ROOT', root / 'work'):
                output = execute_script(script, statistics=True)
            self.assertEqual(output, root / 'stats/stats.txt')
            self.assertIn('estimate = 0.25', output.read_text())

    def test_manuscript_builder_uses_publication_paths(self):
        import json
        import build_manuscript
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            figure = root / 'paper/figures/main/fig01.pdf'
            figure.parent.mkdir(parents=True)
            figure.write_bytes(b'figure')
            (root / 'configs').mkdir()
            (root / 'work').mkdir()
            (root / 'configs/figures.json').write_text(json.dumps({'fig01': {'group': 'main', 'output': 'composite.pdf'}}))
            for name, value in {'REPO_ROOT': root, 'WORK_ROOT': root / 'work',
                                'FIGURES_ROOT': root / 'paper/figures', 'MANUSCRIPT_ROOT': root / 'paper/manuscript/build'}.items():
                stack.enter_context(patch.object(paths, name, value))
            stack.enter_context(patch('_assets.stage_manuscript_sources'))
            stack.enter_context(patch.object(sys, 'argv', ['build_manuscript.py', '--format', 'cell']))
            def build(script):
                self.assertEqual(script, root / 'scripts/manuscript/build_cell_pdf.py')
                (root / 'work/AnchorDynamics2026_Cell_mockup.pdf').write_bytes(b'manuscript')
            stack.enter_context(patch('_execution.execute_script', side_effect=build))
            build_manuscript.main()
            self.assertEqual((root / 'paper/manuscript/build/AnchorDynamics2026_Cell_mockup.pdf').read_bytes(), b'manuscript')
            self.assertFalse((root / 'results/manuscript').exists())

    def test_anchoring_collection_requires_successful_workers(self):
        from anchoring import merge_labels
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(paths, 'DATA_ROOT', root), patch.object(sys, 'argv', ['merge_labels.py', '--workers', '2']):
                with self.assertRaisesRegex(RuntimeError, 'has not completed'):
                    merge_labels.main()
            self.assertFalse((root / 'population_state/anchoring_cells.csv').exists())
