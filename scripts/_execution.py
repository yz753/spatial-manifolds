"""Run a paper program, save its console output, and stop on errors."""

from pathlib import Path
import os
import subprocess
import sys


def execute_script(script, args=(), log_name=None):
    from spatial_manifolds.common import paths

    script = Path(script)
    log = paths.RUN_ROOT / "logs" / f"{log_name or script.stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    paths.WORK_ROOT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    source_dirs = [paths.REPO_ROOT / p for p in ("src", "scripts", "paper/figure_code", "paper/build")]
    env["PYTHONPATH"] = os.pathsep.join(map(str, source_dirs))
    env.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", SPATIAL_STRICT="1")
    env.setdefault("MPLCONFIGDIR", str(paths.RUN_ROOT / ".matplotlib"))
    env.setdefault("NUMBA_CACHE_DIR", str(paths.RUN_ROOT / ".numba"))
    env.setdefault("XDG_CACHE_HOME", str(paths.RUN_ROOT / ".cache"))
    env.setdefault("LOKY_MAX_CPU_COUNT", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    cmd = [sys.executable, str(script), *map(str, args)]
    print(f"Running {script.stem}; log: {log}", flush=True)
    with log.open("w") as f:
        result = subprocess.run(cmd, cwd=paths.WORK_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
        raise RuntimeError(f"{script.name} failed (exit {result.returncode}).\n{tail}\nLog: {log}")
    return log
