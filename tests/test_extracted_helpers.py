"""Shared numerical helpers must work without lab data."""

import unittest
import numpy as np
from spatial_manifolds.decoding import decoder as decoding
from spatial_manifolds.pupil import measurements as pupil


class ExtractedHelperTests(unittest.TestCase):
    def test_decoder_recovers_strong_single_bin_signals(self):
        rates = np.array([[50.0, 1.0], [1.0, 50.0]])
        decoded, likelihoods = decoding.decode(np.array([[12, 0], [0, 12]]), rates)
        np.testing.assert_array_equal(decoded, [0, 1])
        self.assertTrue(np.isfinite(likelihoods).all())

    def test_circular_error_wraps_at_track_boundary(self):
        errors = decoding.circ_err_cm(np.array([0, 99]), np.array([99, 0]), n_pos=100)
        np.testing.assert_array_equal(errors, [2.0, 2.0])

    def test_constant_eye_trace_has_no_movement_artifacts(self):
        x, y, radius = np.full(300, 20.0), np.full(300, 30.0), np.full(300, 8.0)
        bad, corrected_x, corrected_y, spikes, steps = pupil.head_movement(x, y, radius)
        self.assertFalse(bad.any())
        self.assertEqual((spikes, steps), (0, 0))
        np.testing.assert_array_equal(corrected_x, x)
        np.testing.assert_array_equal(corrected_y, y)
