"""Read-only configuration of input roots and isolated generated outputs.

Set SPATIAL_MANIFOLDS_CONFIG or use the scripts' --config option. Scientific
parameters are read separately from configs/paper.toml.
"""

from pathlib import Path
import os
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = Path(
    os.environ.get("SPATIAL_MANIFOLDS_CONFIG", REPO_ROOT / "configs/paths.local.toml")
).expanduser()
CONFIG = tomllib.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
PATHS = CONFIG.get("paths", {})


def configured(key, default):
    value = Path(os.environ.get("SPATIAL_" + key.upper(), PATHS.get(key, str(default)))).expanduser()
    return value.resolve() if value.is_absolute() else (REPO_ROOT / value).resolve()


RESULTS_ROOT = configured("results", "results")
RUN_NAME = os.environ.get("SPATIAL_RUN", CONFIG.get("run", "development"))
if (
    not RUN_NAME
    or RUN_NAME in (".", "..", "reference")
    or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in RUN_NAME)
):
    raise ValueError("Run name must be a simple identifier; reference is reserved.")
RUN_ROOT = RESULTS_ROOT / RUN_NAME
DATA_ROOT = RUN_ROOT / "analysis"
WORK_ROOT = RUN_ROOT / ".work"
NWB_ROOT = configured("nwb", "/Volumes/INCR-NolanLab/ActiveProjects/Wolf/harry/data/clark2025")
LFP_ROOT = configured("lfp", "/Volumes/INCR-NolanLab/ActiveProjects/Wolf/harry/data/clark2025_lfp")
MCVR_ROOT = configured("mcvr", "external/mcvr")
EYE_ROOT = configured("eye", "/Volumes/INCR-NolanLab/ActiveProjects/Harry/EphysNeuropixelData/vr")
EYE_CROPS = configured(
    "eye_crops",
    "/Volumes/INCR-NolanLab/ActiveProjects/Chris/Cohort12/derivatives/labels/deeplabcut/all_eye_crops.csv",
)
ATLAS_ROOT = configured("atlas", Path.home() / ".brainglobe/allen_mouse_10um_v1.2")
REFERENCE_ROOT = configured("reference", "results/reference")
PAPER_CONFIG = Path(os.environ.get("SPATIAL_PAPER_CONFIG", REPO_ROOT / "configs/paper.toml"))
PARAMETERS = tomllib.loads(PAPER_CONFIG.read_text()) if PAPER_CONFIG.exists() else {}


def parameter(section, name, default):
    return PARAMETERS.get(section, {}).get(name, default)
