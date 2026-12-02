"""Check the original state transitions, shank assignment and legacy output handling."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from spatial_manifolds.pupil.statistics import transition_indices
from spatial_manifolds.curation.shanks import reconstruct_shank_id
from curation import build_legacy_classifications as legacy


class RestoredAnalysisTests(unittest.TestCase):
    def test_state_pure_transitions_include_last_complete_window(self):
        self.assertEqual(transition_indices([0] * 4 + [1] * 4, True), [4])
        self.assertEqual(transition_indices([0] * 4 + [1] * 4, False), [])
        self.assertEqual(transition_indices([0] * 4 + [1] * 3 + [0], True), [])
        self.assertEqual(transition_indices([1] * 4 + [0] * 4, False), [4])
        with self.assertRaises(ValueError):
            transition_indices([0, 1], True, 0)

    def test_probe_reversal_is_mouse_specific(self):
        original = pd.DataFrame({"probe_x": [0.0, 250.0, 500.0, 750.0]})
        flipped = reconstruct_shank_id(original, 21, "probe_x")
        self.assertEqual(flipped.shank_id.tolist(), [3, 2, 1, 0])
        self.assertEqual(original.probe_x.tolist(), [0.0, 250.0, 500.0, 750.0])
        self.assertEqual(reconstruct_shank_id(original, 20, "probe_x").shank_id.tolist(), [0, 1, 2, 3])

    def test_legacy_missing_inputs_do_not_publish_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with (
                patch.object(legacy, "MOUSE_DAYS", {20: [14]}),
                patch.object(
                    legacy, "check_session_inputs", side_effect=FileNotFoundError("required scores")
                ),
                patch.object(legacy.paths, "DATA_ROOT", directory),
                patch.object(legacy, "build_session") as build,
            ):
                with self.assertRaises(FileNotFoundError):
                    legacy.main()
                build.assert_not_called()
            self.assertEqual(list(directory.iterdir()), [])

    def test_legacy_table_outputs_both_regional_variants(self):
        def build(mouse, day, use_brain_regions, source_path):
            return pd.DataFrame(
                dict(
                    mouse=[mouse],
                    day=[day],
                    cluster_id=[1],
                    travel=[-4],
                    cell_type=["GC"],
                    grid_module=[0],
                    shank_id=[1],
                )
            )

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with (
                patch.object(legacy, "MOUSE_DAYS", {20: [14]}),
                patch.object(legacy, "check_session_inputs"),
                patch.object(legacy.paths, "DATA_ROOT", directory),
                patch.object(legacy, "build_session", side_effect=build) as call,
            ):
                legacy.main()
            self.assertEqual([c.args[2] for c in call.call_args_list], [True, False])
            for name in ("cell_classifications.csv", "cell_classifications_no_regions.csv"):
                table = pd.read_csv(directory / "classification" / name)
                self.assertEqual(table.travel.tolist(), [-4])
