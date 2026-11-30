"""Configure paths before importing scientific modules."""

from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/.matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "results/.numba"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "results/.cache"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def configure(args):
    if getattr(args, "config", None):
        os.environ["SPATIAL_MANIFOLDS_CONFIG"] = str(Path(args.config).expanduser().resolve())
    if getattr(args, "run", None):
        os.environ["SPATIAL_RUN"] = args.run


def add_options(parser):
    parser.add_argument("--config", help="Local paths TOML file")
    parser.add_argument("--run", help="Output run name (default: development)")
