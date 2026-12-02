
from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import pynapple as nap
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Arial'

from spatial_manifolds.anchoring.classifier import trial_cluster_labels

# Shared definitions are normal Python imports. Classification is loaded only
# when a calculation needs it; importing numerical helpers needs no recordings.
from spatial_manifolds.data import session as _session
REQUIRED = ['SOURCE_PATH', 'TL', 'BS', 'NBIN', 'RZ', 'vr_paths', 'clip_trials']
def __getattr__(name):
    if name == 'CLS':
        return _session.classification_table()
    raise AttributeError(name)

from spatial_manifolds.data.session import MIN_CELLS, NBIN, RZ, SOURCE_PATH, TL, clip_trials, trial_cluster_labels, vr_paths
from spatial_manifolds.anchoring.classifier import ANCH_COLOR
from spatial_manifolds.anchoring.classifier import NONANCH_COLOR

ANCH, NONANCH = ANCH_COLOR, NONANCH_COLOR
FIG = str(_paths.WORK_ROOT)
DATA_DIR = str(_paths.DATA_ROOT) + _configured_file('eye_anchoring')
TRIALS_CSV = _configured_file('eye_anchoring_trials_csv', root=DATA_DIR)

LM = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']   # DLC pupil perimeter landmarks
LIK_MIN = 0.5        # mean landmark likelihood below this = blink / tracking loss


"""Detect head-movement artifacts in the pupil centroid trace.

Two artifacts, needing different treatment:

TRANSIENT SPIKES -- the centroid jumps and comes back within a few frames.
Tracking glitches, partial occlusion by a whisker or the lid. Dropped outright.

SUSTAINED STEPS -- the centroid jumps and STAYS at the new baseline: the head has
shifted in the headplate, so the whole eye translates in the camera frame. Two
signatures are required together, and both matter:

  1. the displacement happens in a single frame (a real head slip is fast), and
  2. the baseline 2 s after differs from the baseline 2 s before.

Requiring (1) is what makes this work. An earlier version tested only (2), which
also fires continuously during smooth gaze drift; accumulating a correction from
those false events inflated one session's gaze range from 8 px to 219 px.

The pupil RADIUS must also be unchanged across the step, which is what separates a
head slip (the eye translates) from a genuine gaze shift with dilation.

A step cannot just be dropped -- everything after it is referenced to a baseline
that no longer applies -- so the cumulative step offset is subtracted, removing
the staircase while leaving real drift intact.

Thresholds scale with each session's own median pupil radius, because camera
distance and zoom differ between sessions (median radius 7.8-12.7 px here), so a
fixed pixel threshold is a different physical displacement in each.

STEP_R was calibrated, not assumed. The whole gaze excursion of a session spans
only ~4-10 px (2.5-97.5 pct), i.e. about one pupil radius, so a threshold of half
a radius sits inside the range of ordinary eye movement: at STEP_R=0.5 the
detector fired 0-29 times per session and the accumulated correction INFLATED one
session's gaze range from 9.7 px to 72 px, which is proof the events were real
gaze rather than slips. At STEP_R=1.0 it fires 0-6 times, removes <0.8% of frames,
and the corrected range matches the raw range (61.4 -> 61.2 px summed over nine
sessions) -- the signature of removing a few genuine discontinuities and nothing
else. A displacement of a full pupil radius within one 33 ms frame is not an eye
movement.
"""

SPIKE_R  = 0.8      # transient jump, in units of median pupil radius
STEP_R   = 1.0      # single-frame jump that must also shift the baseline
STEP_WIN = 2.0      # seconds each side over which the new baseline must hold
PAD_S    = 0.5      # seconds blanked either side of a detected step


def head_movement(cx, cy, rad, fps=30.0):
    """Returns (bad, cx_corr, cy_corr, n_spike, n_step)."""
    cx = np.asarray(cx, float).copy(); cy = np.asarray(cy, float).copy()
    rad = np.asarray(rad, float)
    n = len(cx)
    r_med = np.nanmedian(rad)
    if not np.isfinite(r_med) or r_med <= 0:
        return np.ones(n, bool), cx, cy, 0, 0
    t_spike, t_step = SPIKE_R * r_med, STEP_R * r_med
    w = max(3, int(STEP_WIN * fps))
    pad = max(1, int(PAD_S * fps))

    d = np.r_[0.0, np.hypot(np.diff(cx), np.diff(cy))]
    jump = np.where(d > t_step)[0]          # candidate discontinuities

    def med(a, lo, hi):
        s = a[max(0, lo):min(n, hi)]
        return np.nanmedian(s) if np.isfinite(s).sum() >= 3 else np.nan

    bad = np.zeros(n, bool)
    ox = np.zeros(n); oy = np.zeros(n)
    n_step = 0
    last = -10 ** 9
    for i in jump:
        if i - last < w:                    # at most one event per window
            continue
        px, py = med(cx, i - w, i), med(cy, i - w, i)
        qx, qy = med(cx, i + 1, i + 1 + w), med(cy, i + 1, i + 1 + w)
        pr, qr = med(rad, i - w, i), med(rad, i + 1, i + 1 + w)
        if not all(np.isfinite(v) for v in (px, py, qx, qy, pr, qr)):
            continue
        if np.hypot(qx - px, qy - py) > t_step and abs(qr - pr) / r_med < 0.15:
            ox[i + 1:] += qx - px
            oy[i + 1:] += qy - py
            bad[max(0, i - pad):min(n, i + pad + 1)] = True
            n_step += 1
            last = i

    cxc, cyc = cx - ox, cy - oy

    # transient spikes, judged on the CORRECTED trace so a step is not re-counted
    base_x = pd.Series(cxc).rolling(w, center=True, min_periods=w // 3).median().values
    base_y = pd.Series(cyc).rolling(w, center=True, min_periods=w // 3).median().values
    spike = np.hypot(cxc - base_x, cyc - base_y) > t_spike
    bad |= spike
    return bad, cxc, cyc, int(spike.sum()), n_step

"""Per-trial pupil radius and gaze deviation against population anchoring state,
for every VR session with eye tracking.

Anchoring labels are RECOMPUTED here rather than read from
`all_sessions_rasters/*_cache.npz`: those caches were written on 2026-08-29,
before trials were clipped to the ephys window, so they carry the block of
forced non-anchored trials at the start of each session that clipping removed.

Pupil size is measured as the mean distance from the 8 DeepLabCut perimeter
landmarks to their centroid, computed here, NOT from the `eye_dilation` channel
in the NWB. eye_dilation correlates with the landmark-derived diameter at only
r = 0.56-0.86 across sessions and is ~2x its magnitude, so it is some other
derived quantity whose definition is not recoverable from the file. The
landmark radius is transparent and reproducible; eye_dilation is not.
"""

# The VR loaders and landmark definitions above are shared by analysis and figures.

def eye_channels(beh):
    return all(f'eye_{k}_{c}' in beh.keys() for k in LM for c in ('x', 'y', 'likelihood'))


def session_eye_trials(beh, n_tr):
    """Bin gaze centroid and pupil radius onto the trial x position-bin grid.

    Uses the SAME cumulative-travel feature, moving epoch, bin count and bounds as
    population_anchoring's tuning curves, so column b of these arrays is the same
    2 cm of track as column b of the neural rate maps.
    """
    tn, trav = beh['trial_number'], beh['travel']
    dt = trav - (float(np.asarray(tn.values)[0]) - 1) * TL
    moving = beh['S'].threshold(3.0, method='above').time_support

    lik = np.nanmean([np.asarray(beh[f'eye_{k}_likelihood'].values) for k in LM], axis=0)
    bad = lik < LIK_MIN
    X = np.array([np.asarray(beh[f'eye_{k}_x'].values, float) for k in LM])
    Y = np.array([np.asarray(beh[f'eye_{k}_y'].values, float) for k in LM])
    cx, cy = X.mean(axis=0), Y.mean(axis=0)           # == eye_x/eye_y exactly
    rad = np.hypot(X - cx, Y - cy).mean(axis=0)
    t = np.asarray(beh['eye_x'].index)

    # head-movement artifacts: drop transient spikes, and remove the staircase
    # left by sustained slips so post-slip trials are not all scored as deviant
    cxm, cym = cx.copy(), cy.copy(); cxm[bad] = np.nan; cym[bad] = np.nan
    radm = rad.copy(); radm[bad] = np.nan
    fps = 1.0 / np.median(np.diff(t))
    hm_bad, cx, cy, n_spike, n_step = head_movement(cxm, cym, radm, fps=fps)
    bad = bad | hm_bad

    def binned(v):
        v = v.copy(); v[bad] = np.nan
        tc = np.asarray(nap.compute_1d_tuning_curves_continuous(
            nap.Tsd(t=t, d=v), dt, nb_bins=n_tr * NBIN,
            minmax=[0, n_tr * TL], ep=moving)[0])
        # pynapple bug: occupancy comes from the dense ~60 Hz position trace but the
        # average from the sparse ~30 Hz eye camera, so a visited bin containing no
        # camera frame keeps the 0.0 placeholder instead of becoming NaN. A true
        # pixel coordinate of exactly 0 is impossible here (raw values never < ~90).
        tc[tc == 0.0] = np.nan
        return tc.reshape(n_tr, NBIN)

    return (binned(cx), binned(cy), binned(rad), float(np.mean(bad)),
            n_spike, n_step, float(np.mean(hm_bad)))


def anchoring_and_eye(mouse, day):
    bp, cp = vr_paths(mouse, day)
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    if not eye_channels(beh):
        return None
    trials_all = beh['trials'].as_dataframe()
    trials, orig = clip_trials(trials_all, clusters)
    keep = np.isin(trials_all.number.values.astype(int), orig)
    n_tr = len(trials_all)

    CLS = _session.classification_table()
    ids = CLS[(CLS.mouse == mouse) & (CLS.day == day) &
              (CLS.cell_class_of1.isin(['GC', 'NGS']))].cluster_id.astype(int)
    ids = [c for c in ids if c in clusters.index]
    if len(ids) < MIN_CELLS:
        return None
    tn, trav = beh['trial_number'], beh['travel']
    dt = trav - (float(np.asarray(tn.values)[0]) - 1) * TL
    moving = beh['S'].threshold(3.0, method='above').time_support
    tc = nap.compute_1d_tuning_curves(clusters[ids], dt, nb_bins=n_tr * NBIN,
                                      minmax=[0, n_tr * TL], ep=moving)
    labs = []
    for c in ids:
        M = np.asarray(tc[c]).reshape(n_tr, NBIN)[keep]
        lab, _, _, _ = trial_cluster_labels(M)
        if not np.isnan(lab).all():
            labs.append(lab)
    if not labs:
        return None
    L = np.array(labs)
    frac = np.nanmean(L, axis=0)

    ex, ey, er, blink, n_spike, n_step, hm_frac = session_eye_trials(beh, n_tr)
    ex, ey, er = ex[keep], ey[keep], er[keep]

    # gaze deviation: distance from the session's median gaze AT THE SAME position bin
    ref_x, ref_y = np.nanmedian(ex, axis=0), np.nanmedian(ey, axis=0)
    dev = np.nanmean(np.hypot(ex - ref_x, ey - ref_y), axis=1)
    rad_t = np.nanmean(er, axis=1)
    cover = 1.0 - np.isnan(ex).mean(axis=1)          # per-trial bin coverage

    def z(v):
        v = np.asarray(v, float); m, s = np.nanmean(v), np.nanstd(v)
        return (v - m) / s if s > 0 else np.full_like(v, np.nan)

    return pd.DataFrame(dict(
        mouse=mouse, day=day, trial=trials.number.values,
        ttype=trials.type.values, perf=trials.performance.values,
        n_cells=L.shape[0], frac_anch=frac,
        rad_raw=rad_t, dev_raw=dev, z_rad=z(rad_t), z_dev=z(dev),
        coverage=cover, blink_frac=blink,
        n_spike=n_spike, n_step=n_step, hm_frac=hm_frac))

"""Session inclusion, defined ONCE and used by every analysis below.

Deliberately permissive: only trials whose measure is undefined and sessions
where tracking plainly failed are dropped. Tighten here -- nothing downstream
hard-codes these numbers.
"""
MIN_COVERAGE   = 0.50    # per-trial fraction of position bins with a camera sample
MAX_BLINK      = 0.20    # per-session fraction of frames failing DLC likelihood
MIN_TRIALS     = 40      # per-session total, after the above
MIN_RAD_CV     = 0.015   # reject sessions where the pupil never moves: tracking stuck.
# Calibrated, not guessed: per-session CV of trial-mean radius is unimodal over
# [0.029, 0.070] with no low outliers, so nothing is actually stuck and this
# criterion currently excludes nothing. An absolute SD threshold does NOT work --
# SD of the trial MEAN is ~0.3-0.7 px, so a 0.5 px cut removes half the sessions
# by slicing a unimodal distribution down the middle.
MIN_PER_CLASS  = 30      # trials in EACH of the anchored / non-anchored classes.
# Calibrated by subsampling the 24 sessions with >=90 trials in both classes down
# to n per class and measuring the spread of the estimate around that session's
# own full-data value. The estimator is unbiased at every n (|bias| <= 0.01), so
# this is purely about precision:
#     n/class      5     10     15     20     25     30     40     50
#     SD        0.61   0.42   0.34   0.28   0.25   0.22   0.18   0.16
# The effect is ~0.55 z. At n=20 the 95% error band is +-0.55, as wide as the
# effect, so such a session cannot establish its own sign. At n=30 the SD is
# ~half the effect, where a per-session value becomes interpretable; n=40 buys
# little for 5 more sessions lost. The pooled result does not depend on this
# (median -0.561 at no threshold vs -0.549 at 30, p <= 3e-10 throughout).


def load_trials(verbose=True):
    """Per-trial table with inclusion applied. Returns (included, session_table)."""
    D = pd.read_csv(TRIALS_CSV)
    D['ok_trial'] = (D.coverage >= MIN_COVERAGE) & D.z_rad.notna() & D.z_dev.notna()
    D['anch'] = D.frac_anch > 0.5
    cls = (D[D.ok_trial].groupby(['mouse', 'day']).anch
             .agg(n_anch='sum', n_tot='size').reset_index())
    cls['minority'] = np.minimum(cls.n_anch, cls.n_tot - cls.n_anch)
    sess = D.groupby(['mouse', 'day']).agg(
        blink=('blink_frac', 'first'), rad_sd=('rad_raw', 'std'),
        rad_med=('rad_raw', 'median'), n_ok=('ok_trial', 'sum'),
        n=('trial', 'size')).reset_index().merge(
            cls[['mouse', 'day', 'minority']], on=['mouse', 'day'], how='left')
    sess['minority'] = sess.minority.fillna(0)
    sess['rad_cv'] = sess.rad_sd / sess.rad_med
    sess['include'] = ((sess.blink <= MAX_BLINK) & (sess.n_ok >= MIN_TRIALS) &
                       (sess.rad_cv >= MIN_RAD_CV) & (sess.minority >= MIN_PER_CLASS))
    if verbose:
        print(f'{len(sess)} sessions, {int(sess.include.sum())} pass inclusion')
        for _, r in sess[~sess.include].iterrows():
            why = [n for n, c in (('blink', r.blink > MAX_BLINK),
                                  ('n_trials', r.n_ok < MIN_TRIALS),
                                  ('rad_cv', r.rad_cv < MIN_RAD_CV),
                                  ('per_class', r.minority < MIN_PER_CLASS)) if c]
            print(f'   excluded M{int(r.mouse)}D{int(r.day)}: {",".join(why)} '
                  f'(blink {r.blink:.3f}, n_ok {int(r.n_ok)}, '
                  f'rad_cv {r.rad_cv:.3f}, minority {int(r.minority)})')
    E = D.merge(sess[['mouse', 'day', 'include']], on=['mouse', 'day'])
    E = E[E.include & E.ok_trial].copy()
    if verbose:
        print(f'\n{len(E)} trials, {E.groupby(["mouse","day"]).ngroups} sessions, '
              f'{100*E.anch.mean():.1f}% anchored')
    return E, sess
