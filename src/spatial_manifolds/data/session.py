
from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import pynapple as nap
from matplotlib.patches import Rectangle
warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Arial'


SOURCE_PATH = str(_paths.NWB_ROOT) + '/'
FIGPATH = str(_paths.WORK_ROOT)
from functools import lru_cache
@lru_cache(maxsize=1)
def classification_table():
    return pd.read_csv(_paths.DATA_ROOT / _configured_file('cell_classifications_v2_csv_2'))

def __getattr__(name):
    if name == 'CLS':
        return classification_table()
    raise AttributeError(name)

TL, BS = _paths.parameter('behaviour', 'track_length_cm'), _paths.parameter('behaviour', 'position_bin_cm')                 # track length and position bin, cm
NBIN = int(TL / BS)
RZ = (90.0, 110.0)                  # reward zone: 30 cm black box + 60 cm track, 20 cm wide
BLACK_BOX = 30.0
CUED_C, UNCUED_C = '#c0398d', '#3f9b4f'     # matching the reference figure's two types
MIN_CELLS = 25

# Population anchoring is defined over MEC cells only. Without this filter it was
# computed over every spatial cell on the probe, which is 66% ENTm overall but
# ranges 0-100% per session -- 23 of 81 sessions were under half MEC, and 19 had
# no ENTm spatial cells at all. Those probes really did sit outside MEC (SUB,
# PRE, PAR, visual cortex, in a few cases cerebellum); anatomy is reconstructed
# for all of them, so this is genuine targeting, not a registration failure.
# Restricting costs 22 of 81 sessions, including all of M22, and leaves a median
# of 112 ENTm spatial cells per retained session.
REGION_PREFIX = _paths.parameter('population', 'region_prefix')          # set to None to use every recorded spatial cell


def spatial_cell_ids(mouse, day, clusters, region=REGION_PREFIX,
                     classes=('GC', 'NGS')):
    """Cluster ids of the spatial cells that define the population state."""
    CLS = classification_table()
    sel = CLS[(CLS.mouse == mouse) & (CLS.day == day) &
              (CLS.cell_class_of1.isin(classes))]
    if region is not None:
        sel = sel[sel.brain_region.astype(str).str.startswith(region)]
    return [int(c) for c in sel.cluster_id.astype(int) if int(c) in clusters.index]

def vr_paths(mouse, day):
    d = _configured_file('m_mouse_d_day_vr_2', root=SOURCE_PATH, mouse=mouse, day=day)
    stem = f'sub-M{mouse}_ses-D{day}_typ-VR'
    return d + stem + _configured_file('beh_nwb'), d + stem + _configured_file('srt_kilosort4_clusters_npz')

def ephys_window(clusters):
    """Time span actually covered by the ephys recording.

    The behaviour clock starts before the ephys clock (t=0 is recording onset), so a
    session's trials table can contain dozens of trials that finished before the probe
    was recording. Those trials contain no spikes, every cell reads as silent, and the
    silent-trial guard forces them to 'non-anchored' -- a solid block at the top of the
    raster that is an alignment artefact, not a brain state. M29 D23 has 71 such
    trials; M28 D18 has 13 at the start and 24 after the recording ends.
    """
    last = [float(clusters[c].index[-1]) for c in clusters.index if len(clusters[c].index)]
    return 0.0, float(np.max(last))


def clip_trials(trials, clusters):
    """Keep complete recorded trials and retain their original identifiers."""
    from spatial_manifolds.behaviour.trials import clip_trials_to_window
    return clip_trials_to_window(trials, *ephys_window(clusters))


STOP_SPEED = _paths.parameter('behaviour', 'stop_speed_cm_s')          # cm/s -- the reward criterion used in the task

def load_vr(mouse, day):
    """Discrete STOP events: contiguous runs below the stop threshold, one point each.

    Every below-threshold sample would draw a dense smear wherever the animal
    lingers, which mostly reports dwell time rather than where it chose to stop.
    Taking one position per contiguous run counts stopping *events*, which is what
    the task rewards."""
    bp, cp = vr_paths(mouse, day)
    beh = nap.load_file(bp)
    clusters = nap.load_file(cp)
    trials, orig = clip_trials(beh['trials'].as_dataframe(), clusters)
    remap = {int(o): int(n) for o, n in zip(orig, trials.number)}
    P, tn, S = beh['P'], beh['trial_number'], beh['S']
    t = np.asarray(S.index); sp = np.asarray(S.values, float)
    pos_i = np.searchsorted(np.asarray(P.index), t).clip(0, len(P)-1)
    tr_i  = np.searchsorted(np.asarray(tn.index), t).clip(0, len(tn)-1)
    pos = np.asarray(P.values)[pos_i]; tr = np.asarray(tn.values)[tr_i]
    below = sp < STOP_SPEED
    edges = np.diff(below.astype(int))
    starts = np.where(edges == 1)[0] + 1
    ends   = np.where(edges == -1)[0] + 1
    if below[0]:  starts = np.r_[0, starts]
    if below[-1]: ends   = np.r_[ends, len(below)]
    n = min(len(starts), len(ends))
    rows = []
    for a, b in zip(starts[:n], ends[:n]):
        if b - a < 2:                      # ignore single-sample dips
            continue
        tr_orig = int(np.median(tr[a:b]))
        if tr_orig not in remap:        # stop belongs to a trial outside the recording
            continue
        rows.append(dict(t=t[a], pos=float(np.median(pos[a:b])),
                         trial=remap[tr_orig]))
    return beh, trials, pd.DataFrame(rows)


def stop_raster(ax, stops, trials, ttype, color, title, t_first, t_last):
    """Stops for one trial type, plotted at their ACTUAL trial number so that both
    types share a single trial axis (indexing within type would give the two panels
    different, incomparable y ranges)."""
    keep = set(trials[trials.type == ttype].number.astype(int))
    L = stops[stops.trial.isin(keep)]
    ax.scatter(L.pos, L.trial, s=5, color=color, alpha=.8, linewidths=0)
    span = t_last - t_first
    ax.add_patch(Rectangle((RZ[0], t_first), RZ[1]-RZ[0], span,
                           color='#9ecae1', alpha=.45, zorder=0, lw=0))
    for x in (0, TL-BLACK_BOX):
        ax.add_patch(Rectangle((x, t_first), BLACK_BOX, span, color='0.9', zorder=0, lw=0))
    ax.set_xlim(0, TL); ax.set_ylim(t_last, t_first)
    ax.set_xlabel('Position (cm)'); ax.set_title(title, fontsize=10, color=color)
    ax.spines[['top','right']].set_visible(False)

def track_schematic(ax, cued):
    """Strip above each raster: black box, track, reward zone (cued = visibly marked)."""
    ax.add_patch(Rectangle((0,0), TL, 1, color='0.75', lw=0))
    for x in (0, TL-BLACK_BOX):
        ax.add_patch(Rectangle((x,0), BLACK_BOX, 1, color='0.35', lw=0))
    if cued:
        for x in np.arange(RZ[0], RZ[1], 2.6):
            ax.add_patch(Rectangle((x,0), 1.3, 1, color='k', lw=0))
    else:
        ax.add_patch(Rectangle((RZ[0],0), RZ[1]-RZ[0], 1, color='0.75', lw=0))
    ax.set_xlim(0, TL); ax.set_ylim(0,1); ax.axis('off')

def population_anchoring(mouse, day, use_cache=True):
    """Read the canonical population; never substitute another classifier/population.

    Historical labels lack original trial IDs and cannot be safely joined to the
    recording. Rebuild those labels before analyses requiring raw trial joins.
    """
    from spatial_manifolds.anchoring.classifier import load_session_labels
    from spatial_manifolds.behaviour.trials import align_original_trials
    z = load_session_labels(mouse, day)
    if z is None:
        raise FileNotFoundError(f'Missing canonical labels for M{mouse}D{day}; run the labels task.')
    if 'orig_trial' not in z:
        raise ValueError('Historical labels lack orig_trial; regenerate labels before joining recordings.')
    bp, _ = vr_paths(mouse, day)
    trials = align_original_trials(nap.load_file(bp)['trials'].as_dataframe(), z['orig_trial'])
    in_population = np.isfinite(z['pc1_load'])
    return trials, z['labels'][in_population], z['frac_anch']      # per-trial fraction anchored

def rolling(x, w=15):
    return pd.Series(x, dtype=float).rolling(w, center=True, min_periods=max(3, w//3)).mean().values

from spatial_manifolds.anchoring.classifier import trial_cluster_labels
