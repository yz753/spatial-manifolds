from pathlib import Path
import json
import unittest
import numpy as np
from spatial_manifolds.anchoring import classifier as anchoring


class AnchoringTests(unittest.TestCase):
    def setUp(self):
        anchoring._NULL_CACHE = {}
        anchoring._NULL_DIRTY = set()

    def test_labels_match_original_implementation(self):
        fixture = json.loads((Path(__file__).parent / "fixtures/anchoring_reference.json").read_text())
        raw = np.asarray(fixture["rate_maps"], dtype=float)
        expected = np.asarray([np.nan if v is None else v for v in fixture["labels"]])
        labels, *_ = anchoring.trial_cluster_labels(raw)
        np.testing.assert_equal(labels, expected)

    def test_missing_occupancy_is_not_zero_firing(self):
        row = np.array([2.0, 2.0, np.nan, 2.0, 2.0])
        smooth = anchoring.smooth_nanaware(row)
        np.testing.assert_allclose(smooth, 2.0)

    def test_too_few_trials_remain_unclassified(self):
        labels, *_ = anchoring.trial_cluster_labels(np.ones((3, 20)))
        self.assertTrue(np.isnan(labels).all())
