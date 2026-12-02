"""Configured inputs and outputs; importing this module creates no directories."""
from pathlib import Path
import os
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = REPO_ROOT / "configs"
CONFIG_PATH = Path(os.environ.get("SPATIAL_MANIFOLDS_CONFIG", CONFIG_ROOT / "paths.local.toml")).expanduser()
DEFAULTS = tomllib.loads((CONFIG_ROOT / "paths.example.toml").read_text())
CONFIG = tomllib.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
PATHS = DEFAULTS["paths"] | CONFIG.get("paths", {})
LAYOUT = DEFAULTS["layout"] | CONFIG.get("layout", {})


def configured(key):
    value = Path(os.environ.get("SPATIAL_" + key.upper(), PATHS[key])).expanduser()
    return value.resolve() if value.is_absolute() else (REPO_ROOT / value).resolve()



RESULTS_ROOT = configured("results")
DATA_ROOT = RESULTS_ROOT / LAYOUT["analysis"]
STATS_ROOT = RESULTS_ROOT / LAYOUT["stats"]
LOG_ROOT = RESULTS_ROOT / LAYOUT["logs"]
WORK_ROOT = RESULTS_ROOT / LAYOUT["work"]
FIGURES_ROOT = configured("figures")
MANUSCRIPT_ROOT = configured("manuscript_build")
NWB_ROOT = configured("nwb")
LFP_ROOT = configured("lfp")
MCVR_ROOT = configured("mcvr")
EYE_ROOT = configured("eye")
EYE_CROPS = configured("eye_crops")
ATLAS_ROOT = configured("atlas")
HISTOLOGY_ROOT = configured("histology")
PAPER_CONFIG = Path(os.environ.get("SPATIAL_PAPER_CONFIG", CONFIG_ROOT / "paper.toml"))
PARAMETERS = tomllib.loads(PAPER_CONFIG.read_text())


def parameter(section, name):
    """Read a shared scientific parameter; missing keys are configuration errors."""
    return PARAMETERS[section][name]
