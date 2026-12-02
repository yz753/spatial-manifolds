#!/usr/bin/env python3
"""Compare saved numeric results with an earlier analysis directory."""
import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _bootstrap import add_options, configure
from spatial_manifolds.common.config import configuration

import numpy as np
import pandas as pd


def compare_arrays(before, after, rtol, atol):
    """Compare every element, including missing/nonfinite values and exact integers."""
    a, b = np.asarray(before), np.asarray(after)
    if a.shape != b.shape:
        return {"status": "different", "reason": f"shape {a.shape} -> {b.shape}"}
    numeric = a.dtype.kind in "biufc" and b.dtype.kind in "biufc"
    if numeric:
        if a.dtype.kind in "biu" and b.dtype.kind in "biu":
            same = a == b
            close = same
        else:
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            close = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        finite = np.isfinite(a) & np.isfinite(b)
        # Cast before subtraction to avoid unsigned wraparound.
        delta = np.abs(a[finite].astype(np.complex128) - b[finite].astype(np.complex128))
        maximum = float(delta.max()) if delta.size else 0.0
        if a.dtype.kind in "biu" and b.dtype.kind in "biu":
            maximum = max((abs(int(x) - int(y)) for x, y in zip(a[~same], b[~same])), default=0)
        elif not np.isfinite(maximum):
            maximum = str(maximum)
    else:
        if a.dtype.kind == "O" or b.dtype.kind == "O":
            # Tabular strings/missing values are safe; nested pickle objects aren't.
            if any(isinstance(v, (dict, list, tuple, np.ndarray)) for v in list(a.ravel()) + list(b.ravel())):
                return {"status": "uncompared", "reason": "nested object values"}
        same = (a == b) | (pd.isna(a) & pd.isna(b))
        close = same
        maximum = None
    return {
        "status": "exact" if bool(np.all(same)) else "within_tolerance" if bool(np.all(close)) else "different",
        "elements": int(a.size),
        "different_elements": int(np.count_nonzero(~close)),
        "max_absolute_difference": maximum,
    }


def compare_tables(before, after, keys, rtol, atol):
    if set(before.columns) != set(after.columns):
        return {"table": {"status": "different", "reason": "column names differ"}}
    if keys:
        for table in (before, after):
            if not set(keys).issubset(table.columns) or table.duplicated(keys).any():
                raise ValueError(f"Missing or non-unique row keys: {keys}")
        before = before.sort_values(keys, kind="stable").reset_index(drop=True)
        after = after.sort_values(keys, kind="stable").reset_index(drop=True)
    return {
        str(column): compare_arrays(before[column].to_numpy(), after[column].to_numpy(), rtol, atol)
        for column in before.columns
    }


def compare_file(before, after, keys, rtol, atol):
    suffix = before.suffix.lower()
    if suffix in (".csv", ".parquet"):
        read = pd.read_csv if suffix == ".csv" else pd.read_parquet
        return compare_tables(read(before), read(after), keys, rtol, atol)
    if suffix == ".npy":
        return {"array": compare_arrays(np.load(before, allow_pickle=False), np.load(after, allow_pickle=False), rtol, atol)}
    if suffix == ".npz":
        with np.load(before, allow_pickle=False) as a, np.load(after, allow_pickle=False) as b:
            results = {}
            for key in sorted(set(a.files) | set(b.files)):
                if key not in a.files or key not in b.files:
                    results[key] = {"status": "different", "reason": "array missing from one file"}
                    continue
                try:
                    results[key] = compare_arrays(a[key], b[key], rtol, atol)
                except ValueError as exc:
                    results[key] = {"status": "uncompared", "reason": str(exc)}
            return results
    return {"file": {"status": "uncompared", "reason": f"unsupported format {suffix}"}}


def compare_directories(reference, candidate, settings):
    if not reference.is_dir() or not candidate.is_dir():
        raise FileNotFoundError("Both reference and candidate analysis directories must exist.")
    inventory = lambda root: {str(p.relative_to(root)): p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")}
    old, new = inventory(reference), inventory(candidate)
    # Reorganisation can move a result without changing its filename. Match only
    # unique unmatched basenames; never guess between repeated session filenames.
    old_only, new_only = set(old) - set(new), set(new) - set(old)
    from collections import Counter
    old_counts = Counter(Path(n).name for n in old_only)
    new_counts = Counter(Path(n).name for n in new_only)
    by_name = {Path(n).name: n for n in old_only if old_counts[Path(n).name] == 1}
    for name in sorted(new_only):
        base = Path(name).name
        if new_counts[base] == 1 and base in by_name:
            old[name] = old.pop(by_name[base])
    results = {}
    for name in sorted(set(old) | set(new)):
        if name not in old or name not in new:
            results[name] = {"file": {"status": "different", "reason": "new file" if name not in old else "missing file"}}
            continue
        try:
            results[name] = compare_file(old[name], new[name], settings.get("table_keys", {}).get(name, []), settings["rtol"], settings["atol"])
        except (OSError, ValueError, TypeError, ImportError) as exc:
            results[name] = {"file": {"status": "uncompared", "reason": str(exc)}}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--reference", type=Path, required=True, help="Earlier analysis directory to compare against (read-only)")
    parser.add_argument("--candidate", type=Path, help="New analysis directory; defaults to results/analysis")
    parser.add_argument("--report", type=Path, help="Optional JSON report; otherwise print it")
    args = parser.parse_args()
    configure(args)
    # Configure before importing paths: the command's --config must apply.
    from spatial_manifolds.common import paths
    results = compare_directories(
        args.reference,
        args.candidate or paths.DATA_ROOT,
        configuration("comparison.toml"),
    )
    counts = {}
    for entries in results.values():
        for entry in entries.values():
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    report = json.dumps({"counts": counts, "files": results}, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(report + "\n")
        print(json.dumps(counts))
    else:
        print(report)
    if counts.get("different"):
        raise SystemExit(1)
    if counts.get("uncompared") or not results:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
