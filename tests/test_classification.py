"""Preserve v2 criteria and seeded shuffles while distributing session workloads."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import pynapple as nap
from curation import classify_cells as program
from spatial_manifolds.curation import classification as methods


class ClassificationTests(unittest.TestCase):
    def test_criteria_and_exclusions(self):
        cells = pd.DataFrame(
            {
                "n_spikes": [1000, 1000, 1000, 499, 1000],
                "bombcell_label": ["good", "mua", "good", "good", "noise"],
                "grid_sig": [True, False, True, True, True],
                "si_sig": [True, True, False, True, True],
            }
        )
        self.assertEqual(methods.classify(cells).tolist(), ["GC", "NGS", "NS", "LOW", "EXCL"])

    def test_worker_sessions_are_disjoint_and_complete(self):
        sessions = [(20, d, s) for d in (14, 15, 16) for s in ("OF1", "OF2")]
        with (
            patch.object(program, "sessions", return_value=sessions),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            visited = []
            for worker in range(3):
                with patch.object(
                    program, "compute_session", return_value=pd.DataFrame({"a": [1]})
                ) as compute:
                    program.main(["--worker", str(worker), "--workers", "3"])
                visited.extend(call.args for call in compute.call_args_list)
        self.assertEqual(sorted(visited), sorted(sessions))
        self.assertEqual(len(visited), len(set(visited)))

    def test_shuffle_topup_matches_one_complete_pool(self):
        spikes = nap.Ts(t=np.linspace(0, 120, 80))
        whole = methods._make_shuffles(spikes, 25, 24, "OF1", 7, 0, 5)
        parts = methods._make_shuffles(spikes, 25, 24, "OF1", 7, 0, 2)
        parts += methods._make_shuffles(spikes, 25, 24, "OF1", 7, 2, 5)
        for a, b in zip(whole, parts):
            np.testing.assert_array_equal(a.t, b.t)

    def test_missing_worker_cannot_publish_a_partial_table(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / "classification.csv"
            old.write_text("existing result")
            with (
                patch.object(program, "sessions", return_value=[(20, 14, "OF1")]),
                patch.object(program, "_null_paths", return_value=("", str(root / "missing.parquet"))),
                patch.object(program, "OUT_CSV", str(old)),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "Missing classification worker"):
                    program.collect()
            self.assertEqual(old.read_text(), "existing result")

    def test_complete_collection_preserves_session_classes(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            for session, grid in [("OF1", True), ("OF2", False)]:
                row = dict(
                    mouse=20,
                    day=14,
                    session=session,
                    cluster_id=3,
                    n_shuffles=methods.N_SHUFFLES,
                    n_spikes=1000,
                    bombcell_label="good",
                    grid_sig=grid,
                    si_sig=True,
                    grid_score=0.8 if grid else 0.1,
                    spatial_information=1.0,
                    border_score=0.2,
                    hd_mean_vector_length=0.3,
                    peak_rate=10.0,
                    mean_rate=2.0,
                )
                pd.DataFrame([row]).to_parquet(root / (session + ".parquet"))
            output = root / "classes.csv"
            with (
                patch.object(program, "sessions", return_value=[(20, 14, "OF1"), (20, 14, "OF2")]),
                patch.object(
                    program, "_null_paths", side_effect=lambda m, d, s: ("", str(root / (s + ".parquet")))
                ),
                patch.object(program, "OUT_CSV", str(output)),
            ):
                program.collect()
            result = pd.read_csv(output)
            self.assertEqual(result.cell_class_of1.tolist(), ["GC"])
            self.assertEqual(result.cell_class_of2.tolist(), ["NGS"])
            self.assertEqual(result.gc_in.tolist(), ["OF1"])
