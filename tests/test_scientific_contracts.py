import unittest
import numpy as np
import pandas as pd
from spatial_manifolds.behaviour.trials import clip_trials_to_window, align_original_trials
from spatial_manifolds.curation.policy import paper_inclusion, isi_exclusion


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.trials = pd.DataFrame(
            {"number": [71, 72, 73, 74], "start": [-5.0, 10.0, 20.0, 90.0], "end": [5.0, 20.0, 30.0, 110.0]}
        )

    def test_complete_trials_and_original_ids(self):
        out, ids = clip_trials_to_window(self.trials, 0, 100)
        self.assertEqual(out.number.tolist(), [1, 2])
        self.assertEqual(out.orig_number.tolist(), [72, 73])
        self.assertEqual(ids.tolist(), [72, 73])

    def test_join_uses_original_ids_and_requested_order(self):
        out = align_original_trials(self.trials, [73, 72])
        self.assertEqual(out.start.tolist(), [20, 10])
        self.assertEqual(out.orig_number.tolist(), [73, 72])

    def test_unknown_ids_are_not_silently_dropped(self):
        with self.assertRaises(ValueError):
            align_original_trials(self.trials, [1, 2])

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            align_original_trials(self.trials, [72, 72])

    def test_recording_boundaries_are_inclusive(self):
        out, _ = clip_trials_to_window(self.trials, 10, 30)
        self.assertEqual(len(out), 2)

    def test_invalid_intervals_are_rejected(self):
        with self.assertRaises(ValueError):
            clip_trials_to_window(self.trials, 100, 0)
        bad = self.trials.copy()
        bad.loc[1, "end"] = 0
        with self.assertRaises(ValueError):
            clip_trials_to_window(bad, 0, 100)


class CurationTests(unittest.TestCase):
    def test_paper_population_includes_ns_and_excludes_excl(self):
        frame = pd.DataFrame(
            {
                "cell_class_of1": ["GC", "NGS", "NS", "EXCL", "GC"],
                "brain_region": ["ENTm1", "ENTm2", "ENTm3", "ENTm1", "VISp"],
            }
        )
        self.assertEqual(paper_inclusion(frame).tolist(), [True, True, True, False, False])

    def test_missing_region_is_not_mec(self):
        frame = pd.DataFrame({"cell_class_of1": ["GC"], "brain_region": [None]})
        self.assertFalse(paper_inclusion(frame).iloc[0])

    def test_isi_boundary_either_session_and_nan(self):
        np.testing.assert_array_equal(
            isi_exclusion([10, 10.1, 0, np.nan], [0, 0, 11, 0]), [False, True, True, False]
        )
