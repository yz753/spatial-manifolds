#!/usr/bin/env python3
"""Run the paper analyses in the order shown in analysis_steps.py."""

import argparse
import shutil

from _bootstrap import add_options, configure
from analysis_steps import STEPS
from _execution import execute_script


def select_steps(names=None):
    """An explicit selection keeps the paper's order; no hidden prerequisites."""
    if names is None:
        return STEPS
    unknown = set(names) - {name for name, _, _ in STEPS}
    if unknown:
        raise ValueError(f"Unknown analyses: {sorted(unknown)}. Use --list to see the names.")
    return [step for step in STEPS if step[0] in names]


def prepare_analysis(full_run):
    """Start full reanalysis without archived result caches."""
    from spatial_manifolds.common import paths
    from _reference import stage_assets

    populated = paths.DATA_ROOT.exists() and any(paths.DATA_ROOT.iterdir())
    if full_run and populated:
        raise RuntimeError("Full reanalysis needs an empty analysis directory. Choose a new --run name.")
    if not populated:
        initial = paths.REFERENCE_ROOT / "analysis/cell_classifications.csv"
        if not initial.is_file():
            raise FileNotFoundError(
                f"Missing first-pass classification input: {initial}. Import the reference inputs first."
            )
        # Some retained programs expect their output directories to exist.
        for folder in (paths.REFERENCE_ROOT / "analysis").rglob("*"):
            if folder.is_dir():
                (paths.DATA_ROOT / folder.relative_to(paths.REFERENCE_ROOT / "analysis")).mkdir(
                    parents=True, exist_ok=True
                )
        paths.DATA_ROOT.mkdir(parents=True, exist_ok=True)
        shutil.copy2(initial, paths.DATA_ROOT / initial.name)
        (paths.RUN_ROOT / "input_source.txt").write_text(
            "recordings\nStarting input: archived first-pass classification table; other results come from analysis scripts.\n"
        )
    stage_assets()


def run_steps(steps):
    from spatial_manifolds.common import paths

    for name, script, arguments in steps:
        execute_script(paths.REPO_ROOT / script, arguments, log_name=name)
        if name == "labels":
            # The label program writes one worker's tables; publish their usual names.
            import pandas as pd

            for stem in ("anchoring_cells", "anchoring_trials"):
                parts = sorted((paths.DATA_ROOT / "population_state").glob(stem + "_w*.csv"))
                if len(parts) != 1:
                    raise RuntimeError(f"Expected one labels worker table for {stem}; found {len(parts)}.")
                pd.read_csv(parts[0]).to_csv(
                    paths.DATA_ROOT / "population_state" / f"{stem}.csv", index=False
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--list", action="store_true", help="Show the ordered analysis steps")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        help="Run only these steps; their earlier inputs must already exist",
    )
    args = parser.parse_args()
    configure(args)
    from spatial_manifolds.common import paths

    if args.list:
        for name, script, _ in STEPS:
            print(f"{name}: {script}")
        return
    steps = select_steps(args.only)
    if args.only is None:
        for label, root in [("NWB", paths.NWB_ROOT), ("LFP", paths.LFP_ROOT)]:
            if not root.is_dir():
                raise FileNotFoundError(
                    f"{label} recordings are unavailable at {root}. Set configs/paths.local.toml."
                )
    prepare_analysis(full_run=args.only is None)
    run_steps(steps)
    print(f"Completed {len(steps)} requested analyses. Outputs: {paths.DATA_ROOT}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
