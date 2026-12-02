"""Collect all requested anchoring workers; fail if a worker has not finished."""

import argparse
import os
from pathlib import Path
import pandas as pd
from spatial_manifolds.common import paths
from spatial_manifolds.common.config import file_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", required=True, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    root = Path(file_path("population_state", root=paths.DATA_ROOT))
    for w in range(args.workers):
        marker = Path(file_path("anchoring_worker_complete", root=root, worker=w))
        if not marker.is_file() or marker.read_text().strip() != str(args.workers):
            raise RuntimeError(f"Anchoring worker {w}/{args.workers} has not completed: {marker}")
    tables = {}
    for stem in ("anchoring_cells", "anchoring_trials"):
        inputs = [Path(file_path(stem + "_w_w_csv", root=root, w=w)) for w in range(args.workers)]
        for source in inputs:
            if not source.is_file():
                raise FileNotFoundError(f"Missing worker output: {source}")
        tables[stem] = pd.concat([pd.read_csv(source) for source in inputs], ignore_index=True)
    for stem, table in tables.items():
        dest = root / file_path("stem_csv", stem=stem)
        table.to_csv(str(dest) + ".tmp", index=False)
        os.replace(str(dest) + ".tmp", dest)


if __name__ == "__main__":
    main()
