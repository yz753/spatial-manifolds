"""Figure S1: the anchoring classifier, step by step, against simulated ground truth.

Every anchoring result in the paper rests on the trial-correlation classifier being
right, and on recorded data there is no ground truth: a cell's firing either does or
does not match its own template, and nothing independent says which answer is correct.
A simulation is the only place accuracy can be MEASURED rather than inferred, because
there the anchoring state is imposed rather than inferred.

The simulation is a population of grid cells on the 200 cm track, as the recorded
cells are seen: 2 cm bins, Poisson spikes at a running speed of about 30 cm/s. Each
cell belongs to one of four modules and fires in periodic fields along the track; a
1D slice through a 2D lattice stretches the period, so each cell's period is its
module's spacing times 1.0-1.4. On an ANCHORED trial every field is where it always is,
up to a few cm of jitter. On a NON-ANCHORED trial each module's phase is re-drawn,
the whole module shifting together by an offset drawn afresh on every traversal --
what the recorded non-anchored trials do (the phase is re-drawn each traversal, not
drifting). Trial-to-trial gain and running speed vary as well, so trials differ even
when anchored.

ROW 1 -- the simulation: one cell's fields on anchored and non-anchored trials, the
same session's rate maps for a cell from each of three modules, the true module
offsets, and a population decoder, which shows the ground truth is what it says
before any classifier is applied. One session runs anchored (35 trials), non-anchored
(30), anchored (35), so the true label of every trial is known and the classifier
never sees it.

ROW 2 -- the classifier, one step per panel, on a single cell: the trial x position rate
map it starts from, the trial x trial correlation matrix, each trial's mean correlation
against the 2-means split and the per-cell null threshold, and the label sequence before
and after the median filter.

ROW 3 -- what the two post-processing steps cost and buy. I and J ask whether the GATE
earns its place, which a 70/30 session cannot show: there are two groups of trials and
the split 2-means is forced to make is the right one. The gate exists for a cell locked
in ONE mode and for lopsided splits, so row 3 simulates sessions across the whole range
of true anchored fractions, 0 to 1, and scores the reported fraction against the true
one -- the quantity the paper reads, since the population state is a per-trial
fraction. K is the median filter's cost: the resolution floor it imposes.

A non-anchored trial whose re-drawn offset happens to land near a whole period looks
anchored to that cell, and no classifier of single-cell firing can tell; that sets the
specificity this classifier can reach on periodic cells, and the median filter is what
removes most of those isolated false positives.

The classifier is imported from spatial_manifolds.anchoring.classifier rather than reimplemented,
so the figure cannot drift from the pipeline. Cached to CLF_CACHE and GATE_CACHE;
delete those to force a re-run.
"""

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
