"""Recalculate the original cell ordering used to size Eddie assay batches."""

import argparse
import os
from pathlib import Path
from spatial_manifolds.common.config import file_path
from spatial_manifolds.encoding.classification import classify_cells_both_sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mouse", required=True, type=int)
    parser.add_argument("--day", required=True, type=int)
    parser.add_argument("--data_path", required=True)
    args = parser.parse_args()
    _, _, cells = classify_cells_both_sessions(args.mouse, args.day)
    if cells.empty:
        raise ValueError("No cells classified; check both OF sessions and tuning-score inputs.")
    if cells.cluster_id.duplicated().any():
        raise ValueError("Classification contains duplicate cluster IDs.")
    root = Path(args.data_path)
    root.mkdir(parents=True, exist_ok=True)
    output = file_path("encoding_classification", root=root, mouse=args.mouse, day=args.day)
    cells.to_csv(output + ".tmp", index=False)
    os.replace(output + ".tmp", output)


if __name__ == "__main__":
    main()
