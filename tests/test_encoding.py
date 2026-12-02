"""Tests of the original Poisson XGBoost encoding contract."""

import unittest
from unittest.mock import patch
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from spatial_manifolds.encoding.xgboost import MLencoding
from spatial_manifolds.encoding import classification


class EncodingTests(unittest.TestCase):
    def test_original_poisson_model_and_200_rounds(self):
        model = MLencoding()
        self.assertEqual(model.params["objective"], "count:poisson")
        self.assertEqual(model.params["seed"], 2925)
        with patch.object(xgb, "train") as fit, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(np.arange(12).reshape(-1, 1), np.ones(12))
        self.assertEqual(fit.call_args.args[2], 200)
        self.assertEqual(fit.call_args.args[0]["learning_rate"], 0.05)

    def test_contiguous_cv_matches_direct_xgboost_fits(self):
        rng = np.random.default_rng(15)
        x = rng.normal(size=(90, 2))
        y = rng.poisson(np.exp(x[:, 0] * 0.3 + 0.5)).astype(float)
        model = MLencoding(cov_history=True, window=10, max_time=100, n_filters=5)
        model.set_params({"nthread": 1})
        design, _ = model.get_all_with_history(x, y)
        self.assertEqual(design.shape, (90, 12))
        np.testing.assert_array_equal(design[:, :2], x)
        expected = np.zeros(90)
        expected_scores = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for start in (0, 30, 60):
                test = np.arange(start, start + 30)
                train = np.setdiff1d(np.arange(90), test)
                fitted = xgb.train(model.params, xgb.DMatrix(design[train], label=y[train]), 200)
                expected[test] = fitted.predict(xgb.DMatrix(design[test]))
                eps = np.spacing(1)
                ll = lambda values: np.sum(y[test] * np.log(eps + values) - values)
                expected_scores.append(
                    1 - (ll(y[test]) - ll(expected[test])) / (ll(y[test]) - ll(y[train].mean()))
                )
            actual, scores = model.fit_cv(x, y, n_cv=3, verbose=0, continuous_folds=True)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
        np.testing.assert_allclose(scores, expected_scores, rtol=1e-12)

    def test_history_filters_are_causal_and_normalised(self):
        model = MLencoding(cov_history=True, window=10, max_time=100, n_filters=5)
        impulse = np.zeros((30, 1))
        impulse[12] = 1
        history = model.temporal_filter(impulse, 5)
        np.testing.assert_array_equal(history[:12], 0)
        np.testing.assert_allclose(history.sum(axis=0), 1)
        for k in range(5):
            np.testing.assert_allclose(history[12:22, k], model.raised_cosine_filter(10, k, 5))

    def test_original_of_union_and_grid_precedence(self):
        all1 = pd.DataFrame(
            {
                "cluster_id": [1, 2, 3],
                "grid_score": [0.8, -0.1, 0.1],
                "spatial_information_score": [1.0, 0.8, 0.7],
            }
        )
        all2 = all1.copy()
        all2["grid_score"] = [0.1, 0.9, 0.2]

        def classify(*args, session, **kwargs):
            table = all1 if session == "OF1" else all2
            gc = [1] if session == "OF1" else [2]
            ngs = [2, 3] if session == "OF1" else [1, 3]
            return (
                table[table.cluster_id.isin(gc)],
                table[table.cluster_id.isin(ngs)],
                None,
                None,
                None,
                table,
            )

        with patch.object(classification, "cell_classification_of1", side_effect=classify):
            grid, spatial, _ = classification.classify_cells_both_sessions(29, 23)
        self.assertEqual(grid.cluster_id.tolist(), [1, 2])
        self.assertEqual(spatial.cluster_id.tolist(), [3])
        self.assertEqual(grid.classified_by.tolist(), ["OF1", "OF2"])
        self.assertEqual(grid.grid_score_best.tolist(), [0.8, 0.9])
