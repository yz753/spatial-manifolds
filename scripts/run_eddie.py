#!/usr/bin/env python3
"""Preview or submit scientific workloads to Eddie; preview is the default."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from _bootstrap import add_options, configure
from analysis_jobs import STEPS, ANALYSES, WORKER_STEPS, Job, make_jobs, step_arguments
from eddie.submit import compute_script, stage_script, qsub


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--analysis", required=True, choices=[name for name, _, _ in STEPS] + list(ANALYSES))
    parser.add_argument("--mouse", type=int)
    parser.add_argument("--day", type=int)
    parser.add_argument(
        "--workers", type=int, default=1, help="Number of disjoint jobs, for programs supporting workers"
    )
    parser.add_argument("--submit", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Retry unchanged encoding/border batches after checking qstat"
    )
    parser.add_argument("--cores", type=int)
    parser.add_argument("--memory-gb", type=int, help="Requested memory per slot")
    parser.add_argument("--wall-time", help="Grid Engine time limit, HH:MM:SS")
    args = parser.parse_args(argv)
    configure(args)
    from spatial_manifolds.common import paths
    from spatial_manifolds.common.config import file_path

    persistent, scratch = paths.DATA_ROOT, paths.configured("eddie_scratch")
    if scratch == persistent:
        parser.error("Scratch and persistent analysis destinations must differ.")
    if args.analysis in ANALYSES:
        if args.workers != 1:
            parser.error("These assays use their original session/cell batches; --workers does not apply.")
        jobs = make_jobs(args.analysis, persistent, scratch, args.mouse, args.day)
    else:
        if args.mouse is not None or args.day is not None or args.resume:
            parser.error(
                "This program uses --workers where supported; mouse/day/resume options do not apply."
            )
        step_arguments(args.analysis, 0, args.workers)  # Reject unsupported worker counts before submission.
        count = args.workers if args.analysis in WORKER_STEPS else 1
        jobs = [
            Job(
                args.analysis,
                args.analysis + (f"_w{w}" if count > 1 else ""),
                None,
                ("--worker", str(w), "--workers", str(args.workers)),
            )
            for w in range(count)
        ]
    if not jobs:
        parser.error("No jobs match the original cohort and this selection.")
    updates = {
        k: v
        for k, v in dict(cores=args.cores, memory_gb=args.memory_gb, wall_time=args.wall_time).items()
        if v is not None
    }
    if any(updates.get(key, 1) < 1 for key in ("cores", "memory_gb")):
        parser.error("Cores and memory must be positive.")
    if args.wall_time:
        import re

        if not re.fullmatch(r"\d+:\d{2}:\d{2}", args.wall_time):
            parser.error("wall-time must use HH:MM:SS.")
    jobs = [replace(job, **updates) for job in jobs]
    if args.submit:
        if not paths.CONFIG_PATH.is_file():
            parser.error("Create configs/paths.local.toml for the cluster first.")
        for job in jobs:
            if job.module is not None and not args.resume:
                for root in (scratch, persistent):
                    if (root / job.directory).exists():
                        parser.error(
                            f"Existing output: {root / job.directory}. Configure a fresh destination or resume the unchanged calculation."
                        )
    logdir = paths.LOG_ROOT / "eddie"
    nstage = 0
    for job in jobs:
        compute = compute_script(job, scratch, paths.CONFIG_PATH, Path(sys.executable), args.resume)
        stage = stage_script(job, scratch, persistent) if job.module is not None else None
        nstage += stage is not None
        if not args.submit:
            print(compute)
            if stage:
                print("# Stage-out: qsub -hold_jid <compute job ID>\n" + stage)
            continue
        logdir.mkdir(parents=True, exist_ok=True)
        script = logdir / file_path("job_script", job_name=job.name)
        script.write_text(compute)
        compute_id = qsub(script, logdir)
        print(f"{job.name}: compute {compute_id}", flush=True)
        if stage:
            stagefile = logdir / file_path("stage_script", job_name=job.name)
            stagefile.write_text(stage)
            try:
                stage_id = qsub(stagefile, logdir, hold=compute_id)
            except Exception:
                print(
                    f"Compute job {compute_id} is submitted; stage-out failed. Check qstat before retrying.",
                    file=sys.stderr,
                )
                raise
            print(f"{job.name}: stage {stage_id}", flush=True)
    print(
        f"{len(jobs)} compute jobs + {nstage} stage-out jobs "
        + ("submitted." if args.submit else "previewed; nothing submitted.")
    )


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
