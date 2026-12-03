#!/usr/bin/env python3
"""Run one explicitly selected scientific workload, locally or inside a cluster job."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _bootstrap import add_options, configure
from _execution import execute_script
from analysis_jobs import (
    STEPS,
    ANALYSES,
    WORKER_STEPS,
    single_batch,
    step_arguments,
)
from spatial_manifolds.common.config import file_path


def select_steps(names=None):
    if names is None:
        return STEPS
    unknown = set(names) - {name for name, _, _ in STEPS}
    if unknown:
        raise ValueError(f"Unknown analyses: {sorted(unknown)}. Use --list.")
    return [step for step in STEPS if step[0] in names]


def prepare_analysis():
    from spatial_manifolds.common import paths

    paths.DATA_ROOT.mkdir(parents=True, exist_ok=True)
    for folder in paths.LAYOUT["analysis_subdirs"]:
        (paths.DATA_ROOT / folder).mkdir(parents=True, exist_ok=True)
    paths.STATS_ROOT.mkdir(parents=True, exist_ok=True)
    paths.WORK_ROOT.mkdir(parents=True, exist_ok=True)


def check_inputs(steps):
    """Basic input availability, not a full per-analysis input validation."""
    from spatial_manifolds.common import paths

    names = {name for name, _, _ in steps}
    missing = []
    if not paths.NWB_ROOT.is_dir():
        missing.append(f"nwb: {paths.NWB_ROOT}")
    elif not next(paths.NWB_ROOT.glob(file_path("check_vr_recordings")), None):
        missing.append(f"No VR behaviour NWB files under {paths.NWB_ROOT}")
    if names & {"extract_waveforms", "merge_waveforms"} and not next(
        paths.NWB_ROOT.glob(file_path("check_sorting_analyzers")), None
    ):
        missing.append(f"No sorting-analyzer directories under {paths.NWB_ROOT}")
    for name, script, _ in steps:
        if not (paths.REPO_ROOT / script).is_file():
            missing.append(f"{name}: missing program {script}")
    if missing:
        raise FileNotFoundError("\n".join(missing))
    print("Input locations available. File contents and numerical results are not validated by --check.")


def run_steps(steps):
    from spatial_manifolds.common import paths

    for name, script, arguments in steps:
        execute_script(
            paths.REPO_ROOT / script, arguments, log_name=name
        )


def run_workers(step, workers):
    """Launch all worker processes and wait for them; propagate any failure."""
    name, script, _ = step
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_steps, [(f"{name}_w{worker}", script, step_arguments(name, worker, workers))])
            for worker in range(workers)
        ]
        for future in futures:
            future.result()


def run_batch(job, output=None, resume=False):
    from spatial_manifolds.common import paths

    folder = Path(output).expanduser().resolve() if output else paths.DATA_ROOT / job.directory
    marker = folder / file_path("batch_complete")
    if folder.exists() and any(folder.iterdir()):
        if not resume:
            raise FileExistsError(
                f"Existing output: {folder}. Use --resume only for the same unchanged calculation."
            )
        if marker.is_file():
            print(f"Already complete: {folder}")
            return
    folder.mkdir(parents=True, exist_ok=True)
    args = list(job.args)
    if job.assay == "shifted_border_scores":
        args += ["--source_path", str(paths.NWB_ROOT), "--output_path", str(folder)]
    else:
        args += ["--data_path", str(folder)]
    script = paths.REPO_ROOT / (job.module.replace(".", "/") + ".py")
    execute_script(script, args, log_name=job.name)
    if not any(folder.glob("*.csv")) and not any(folder.glob("*.parquet")):
        raise RuntimeError(f"Analysis returned without any batch results: {folder}")
    marker.touch()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument(
        "--list", action="store_true", help="List commands in dependency order; execute nothing"
    )
    parser.add_argument("--analysis", help="Exactly one analysis name from --list")
    parser.add_argument(
        "--check", action="store_true", help="Check basic input availability without computing"
    )
    parser.add_argument(
        "--worker", type=int, help="Run only this worker (0-based); omit to launch all workers"
    )
    parser.add_argument("--workers", type=int, default=1, help="Total worker count (default: 1)")
    parser.add_argument("--mouse", type=int)
    parser.add_argument("--day", type=int)
    parser.add_argument("--cell-start", type=int)
    parser.add_argument("--cell-end", type=int)
    parser.add_argument("--session", "--session-type", dest="session")
    parser.add_argument("--history-length", type=int, default=100)
    parser.add_argument("--nfilters", type=int, default=5)
    parser.add_argument("--max-cells", type=int, default=10)
    parser.add_argument(
        "--output-dir", type=Path, help="Explicit batch destination; otherwise the configured analysis folder"
    )
    parser.add_argument("--resume", action="store_true", help="Continue an unchanged encoding/border batch")
    args = parser.parse_args(argv)
    configure(args)
    if args.list:
        print("Analyses (prerequisites are not run automatically):")
        for name, script, _ in STEPS:
            suffix = " [supports --worker / --workers]" if name in WORKER_STEPS else ""
            print(f"{name}: {script}{suffix}")
        print(
            "Encoding/border batches (require --mouse and --day): "
            + ", ".join(a for a in ANALYSES if a != "encoding_all_assays")
        )
        return
    if not args.analysis:
        parser.error("Select --analysis NAME or --list. There is no implicit full-dataset run.")
    if args.analysis in ANALYSES:
        if args.analysis == "encoding_all_assays":
            parser.error("Select an individual encoding assay, or submit the group with run_eddie.py.")
        if args.worker is not None or args.workers != 1:
            parser.error("Encoding/border batches use session and cell ranges, not --worker.")
        job = single_batch(
            args.analysis,
            args.mouse,
            args.day,
            args.cell_start,
            args.cell_end,
            args.session,
            args.history_length,
            args.nfilters,
            args.max_cells,
        )
        if args.check:
            from spatial_manifolds.common import paths

            for key in (
                ("nwb", "lfp", "cluster_anatomy")
                if args.analysis not in ("shifted_border_scores", "classify_encoding_cells")
                else ("nwb",)
            ):
                if not paths.configured(key).exists():
                    raise FileNotFoundError(paths.configured(key))
            print("Input roots available; no computation performed.")
            return
        run_batch(job, args.output_dir, args.resume)
        return
    if (
        any(
            v is not None
            for v in (args.mouse, args.day, args.cell_start, args.cell_end, args.session, args.output_dir)
        )
        or args.resume
    ):
        parser.error(
            "This program uses --worker/--workers where supported; session/cell/output/resume options do not apply."
        )
    step = select_steps([args.analysis])[0]
    worker = 0 if args.worker is None else args.worker
    arguments = step_arguments(args.analysis, worker, args.workers)
    if args.check:
        check_inputs([step])
        return
    prepare_analysis()
    if args.analysis in WORKER_STEPS and args.worker is None and args.workers > 1:
        run_workers(step, args.workers)
    else:
        log_name = step[0] + (f"_w{worker}" if args.analysis in WORKER_STEPS else "")
        run_steps([(log_name, step[1], arguments)])


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
