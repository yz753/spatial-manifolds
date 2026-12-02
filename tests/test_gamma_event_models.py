"""Synthetic checks for the explicitly reconstructed gamma-event models."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
import pandas as pd

from stats import gamma_event_models as gamma


class GammaEventModelTests(unittest.TestCase):
    def test_known_effects_and_shared_nested_cohort(self):
        rng = np.random.default_rng(52)
        trials, positions = [], []
        for session in range(10):
            intercept = rng.normal(0, 0.3)
            for trial in range(48):
                uncued, anch = trial % 2, (trial // 2) % 2
                speed, theta, amplitude = rng.normal(30, 5), rng.normal(8, 0.5), rng.normal()
                common = dict(
                    mouse=session // 2,
                    day=session % 2,
                    trial=trial,
                    ttype="nb" if uncued else "b",
                    anch=bool(anch),
                    speed=speed,
                    theta_hz=theta,
                )
                for band in gamma.BANDS:
                    common[f"{band}_ev"] = (
                        3
                        + intercept
                        + 0.4 * uncued
                        + 0.2 * anch
                        + 0.03 * speed
                        + 0.1 * theta
                        + 0.15 * amplitude
                        + rng.normal(0, 0.06)
                    )
                    common[f"{band}_pow"] = amplitude
                trials.append(common)
            for band in gamma.BANDS:
                for pos in (22.5, 62.5, 82.5, 92.5, 102.5, 142.5):
                    zone = 80 <= pos <= 110
                    for cue in (0, 1):
                        for anch in (0, 1):
                            speed, amplitude = rng.normal(30, 5), rng.normal()
                            positions.append(
                                dict(
                                    mouse=session // 2,
                                    day=session % 2,
                                    band=band,
                                    pos=pos,
                                    ttype="nb" if cue else "b",
                                    anch=bool(anch),
                                    speed=speed,
                                    power=amplitude,
                                    n=int(rng.integers(200, 1000)),
                                    ev_rate=3
                                    + intercept
                                    + 0.7 * zone
                                    + 0.1 * cue
                                    + 0.2 * anch
                                    + 0.03 * speed
                                    + 0.15 * amplitude
                                    + rng.normal(0, 0.05),
                                )
                            )
        trials = pd.DataFrame(trials)
        trials.loc[0, "fast_gamma_pow"] = np.nan
        with redirect_stdout(StringIO()):
            coefficients, profiles, peaks = gamma.fit_all(trials, pd.DataFrame(positions))
        self.assertEqual(len(coefficients[["band", "model"]].drop_duplicates()), 10)
        self.assertTrue(coefficients.converged.all())
        for band in gamma.BANDS:
            group = coefficients[coefficients.band == band]
            cue = group[(group.model == "cue_speed_theta_amplitude") & (group.term == "uncued")].iloc[0]
            self.assertAlmostEqual(cue.estimate, 0.4, delta=0.04)
            zone = group[(group.model == "reward_zone") & (group.term == "reward_zone")].iloc[0]
            self.assertAlmostEqual(zone.estimate, 0.7, delta=0.04)
            counts = group[group.model.str.startswith("cue")].n_rows.unique()
            self.assertEqual(counts.tolist(), [479 if band == "fast_gamma" else 480])
        self.assertEqual(len(peaks), 20)
        self.assertTrue(profiles.ev_rate.notna().all())

    def test_labels_and_duplicate_trials_are_rejected(self):
        row = dict(
            mouse=20,
            day=14,
            trial=1,
            ttype="b",
            anch="False",
            speed=20,
            theta_hz=8,
            slow_gamma_ev=0.1,
            fast_gamma_ev=0.2,
            slow_gamma_pow=0.5,
            fast_gamma_pow=0.6,
        )
        with redirect_stdout(StringIO()):
            parsed = gamma.prepare_table(pd.DataFrame([row]))
        self.assertEqual(parsed.anchored.tolist(), [0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gamma.prepare_table(pd.DataFrame([row, row]))
        with self.assertRaisesRegex(ValueError, "explicit"):
            gamma.prepare_table(pd.DataFrame([dict(row, anch="unknown")]))

    def test_unidentifiable_model_is_not_reported_as_success(self):
        data = pd.DataFrame(
            dict(session=["a", "a", "b", "b", "c", "c"], mouse=[1] * 6, y=[1, 2, 1, 2, 1, 2], cue=[0] * 6)
        )
        with self.assertRaisesRegex(ValueError, "not identifiable"):
            gamma.fit_model(data, "y ~ cue", "slow_gamma", "test")
