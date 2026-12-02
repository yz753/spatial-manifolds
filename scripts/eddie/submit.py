"""Eddie-specific Grid Engine scripts; scientific workloads live in analysis_jobs.py."""

import shlex
import subprocess
from _bootstrap import ROOT
from analysis_jobs import command_arguments
from spatial_manifolds.common.config import file_path


def compute_script(job, scratch, config, python, resume=False):
    command = [
        str(python),
        str(ROOT / "scripts/run_analysis.py"),
        "--config",
        str(config),
        *command_arguments(job),
    ]
    if job.module is not None:
        command += ["--output-dir", str(scratch / job.directory)]
        if resume:
            command += ["--resume"]
    q = shlex.quote
    return "\n".join(
        [
            "#!/bin/bash",
            "#$ -cwd",
            f"#$ -N {job.name}",
            f"#$ -pe sharedmem {job.cores}",
            f"#$ -l rl9=true,h_vmem={job.memory_gb}G,h_rt={job.wall_time}",
            "set -euo pipefail",
            f"cd {q(str(ROOT))}",
            "export MPLBACKEND=Agg",
            f"export OMP_NUM_THREADS={job.cores}",
            "export OPENBLAS_NUM_THREADS=1",
            shlex.join(command),
            "",
        ]
    )


def stage_script(job, scratch, persistent):
    output, dest = scratch / job.directory, persistent / job.directory
    marker = file_path("batch_complete")
    q = shlex.quote
    return "\n".join(
        [
            "#!/bin/bash",
            "#$ -cwd",
            f"#$ -N stage_{job.name}",
            "#$ -q staging",
            "#$ -l h_rt=00:29:59",
            "set -euo pipefail",
            f"test -f {q(str(output / marker))}",
            f"mkdir -p {q(str(dest))}",
            f"if test -f {q(str(dest / marker))}; then exit 0; fi",
            # Transfer temporary files atomically; a failed compute never publishes a marker.
            f'rsync -a --ignore-existing --include="/*.csv" --include="/*.parquet" --exclude="*" '
            f"{q(str(output))}/ {q(str(dest))}/",
            f"touch {q(str(dest / marker))}",
            "",
        ]
    )


def qsub(script, logdir, hold=None):
    command = ["qsub", "-terse", "-o", str(logdir), "-e", str(logdir)]
    if hold is not None:
        command += ["-hold_jid", hold]
    result = subprocess.run([*command, str(script)], check=True, capture_output=True, text=True)
    job_id = result.stdout.strip().split(".")[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Could not read qsub job ID: {result.stdout!r}; check qstat before retrying.")
    return job_id
