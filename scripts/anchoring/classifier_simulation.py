"""Simulate grid-cell trial maps for validation of the anchoring classifier."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from spatial_manifolds.anchoring.classifier import ANCH_COLOR, NONANCH_COLOR
from spatial_manifolds.anchoring.simulation import N_UNITS, simulate

warnings.filterwarnings('ignore')

matplotlib.use('Agg')

plt.rcParams['font.family'] = 'Arial'

plt.rcParams['mathtext.fontset'] = 'custom'

plt.rcParams['mathtext.rm'] = 'Arial'

plt.rcParams['mathtext.it'] = 'Arial:italic'

plt.rcParams['mathtext.bf'] = 'Arial:bold'

plt.rcParams['pdf.fonttype'] = 42

SIMDIR = str(_paths.DATA_ROOT) + _configured_file('classifier_sim')

FIG = str(_paths.WORK_ROOT)

OUT = _configured_file("fig1_supp_classifier_pdf", root=FIG)

os.makedirs(SIMDIR, exist_ok=True)

CLF_CACHE = _configured_file('classifier_validation_cache_npz', root=SIMDIR)

GATE_CACHE = _configured_file('classifier_gate_sweep_cache_npz', root=SIMDIR)

MODULE_C = ['0.2', '#a6761d', '#e6ab02', '0.6']             # no red or blue: those are cell types

N_A1, N_C, N_A2 = 35, 30, 35

TRUTH = np.r_[np.ones(N_A1), np.zeros(N_C), np.ones(N_A2)].astype(int)

N_TRIALS = len(TRUTH)

T1, T2 = N_A1, N_A1 + N_C                       # anchoring lost, restored

TC, OFFSET = simulate(np.arange(N_UNITS), TRUTH, np.random.default_rng(11))

TA_CMAP = ListedColormap([NONANCH_COLOR, ANCH_COLOR])

TA_NORM = BoundaryNorm([-.5, .5, 1.5], TA_CMAP.N)

MEDFILT = 5                                     # the pipeline's value

GRID_C = '#d95f02'                              # the gate and the null
