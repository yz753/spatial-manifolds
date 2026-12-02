"""Check numeric comparison catches changes without hiding missing outputs."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from compare_results import compare_arrays, compare_tables, compare_directories


class ComparisonTests(unittest.TestCase):
    def test_roundoff_nonfinite_and_integer_changes(self):
        self.assertEqual(compare_arrays([1., np.nan, np.inf], [1., np.nan, np.inf], 1e-9, 1e-12)["status"], "exact")
        self.assertEqual(compare_arrays([1.], [1. + 1e-11], 1e-9, 1e-12)["status"], "within_tolerance")
        self.assertEqual(compare_arrays([np.inf], [-np.inf], 1e-9, 1e-12)["status"], "different")
        self.assertEqual(compare_arrays(np.array([2**60], dtype=np.int64), np.array([2**60 + 1], dtype=np.int64), 1e-9, 1e-12)["status"], "different")

    def test_tables_use_explicit_unique_keys(self):
        a = pd.DataFrame({"id": [1, 2], "value": [10., 20.]})
        b = a.iloc[::-1]
        self.assertTrue(all(v["status"] == "exact" for v in compare_tables(a, b, ["id"], 0, 0).values()))
        self.assertEqual(compare_tables(a, b, [], 0, 0)["value"]["status"], "different")
        with self.assertRaises(ValueError):
            compare_tables(pd.concat([a, a]), b, ["id"], 0, 0)

    def test_missing_and_object_arrays_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / "old", Path(folder) / "new"
            old.mkdir(); new.mkdir()
            np.save(old / "missing.npy", [1])
            for p in (old, new):
                np.savez(p / "arrays.npz", numeric=[1., 2.], objects=np.array([{"x": 1}], dtype=object))
            result = compare_directories(old, new, {"rtol": 0, "atol": 0})
            self.assertEqual(result["missing.npy"]["file"]["status"], "different")
            self.assertEqual(result["arrays.npz"]["numeric"]["status"], "exact")
            self.assertEqual(result["arrays.npz"]["objects"]["status"], "uncompared")

    def test_uniquely_named_moved_results_match_without_guessing_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / 'old', Path(folder) / 'new'
            old.mkdir(); (new / 'classification').mkdir(parents=True)
            for path in (old / 'cells.csv', new / 'classification/cells.csv'):
                pd.DataFrame({'value': [1., 2.]}).to_csv(path, index=False)
            result = compare_directories(old, new, {'rtol': 0, 'atol': 0})
            self.assertEqual(set(result), {'classification/cells.csv'})
            self.assertEqual(result['classification/cells.csv']['value']['status'], 'exact')
            (new / 'other').mkdir()
            pd.DataFrame({'value': [1., 2.]}).to_csv(new / 'other/cells.csv', index=False)
            result = compare_directories(old, new, {'rtol': 0, 'atol': 0})
            self.assertEqual(result['cells.csv']['file']['status'], 'different')
