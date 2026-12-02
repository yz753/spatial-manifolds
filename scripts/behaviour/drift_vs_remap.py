"""Compare grid-map drift and remapping on non-anchored trials using offsets and shuffled order."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
import pynapple as nap
from spatial_manifolds.anchoring.classifier import load_session_labels, smooth_nanaware

ROOT = str(_paths.REPO_ROOT)
FIG = f'{_paths.WORK_ROOT}'
PS = _configured_file('population_state', root=_paths.DATA_ROOT)
OUT = _configured_file('drift_vs_remap_trials_csv', root=PS)
SIGMA = 2.0
MIN_TEMPLATE = 8        # anchored trials before a template is trusted
MIN_NON = 10            # non-anchored trials before a cell is worth testing
MIN_RBEST = 0.30        # the field must still be coherent somewhere
MIN_PERIOD_CM = 25.0    # shortest field spacing taken seriously along the track
MIN_ACORR = 0.20        # template autocorrelation peak before a cell is periodic

from spatial_manifolds.data.session import CLS, NBIN, TL, clip_trials, vr_paths

CLS = pd.read_csv(_configured_file('cell_classifications_v2_csv_3', root=_paths.DATA_ROOT))
GRID = set(map(tuple, CLS.loc[CLS.cell_class_of1 == 'GC',
                              ['mouse', 'day', 'cluster_id']].values))


def signed_lag(a, b):
    """Best circular correlation of a against b, with the SIGNED offset."""
    a = a - np.nanmean(a); b = b - np.nanmean(b)
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan, np.nan
    denom = np.sqrt(np.nansum(a ** 2) * np.nansum(b ** 2))
    if denom == 0:
        return np.nan, np.nan
    n = len(a)
    cc = np.array([np.nansum(np.roll(a, k) * b) for k in range(n)]) / denom
    k = int(np.argmax(cc))
    return float(cc[k]), float(k if k <= n // 2 else k - n)


def circ_dist(d, n):
    """Signed bin difference wrapped onto [-n/2, n/2), as an absolute value."""
    return np.abs((d + n // 2) % n - n // 2)


def template_period(tmpl, bin_cm):
    """Field spacing along the track, from the template's own autocorrelation.

    Returns (period_in_bins, peak_height), or (nan, nan) if the template has no
    periodic structure worth calling a spacing.
    """
    a = tmpl - np.nanmean(tmpl)
    if not np.isfinite(a).any() or np.nanstd(a) == 0:
        return np.nan, np.nan
    a = np.nan_to_num(a)
    n = len(a)
    ac = np.array([np.sum(np.roll(a, k) * a) for k in range(n)]) / np.sum(a ** 2)
    lo = max(2, int(round(MIN_PERIOD_CM / bin_cm)))
    hi = n // 2
    if hi <= lo:
        return np.nan, np.nan
    k = lo + int(np.argmax(ac[lo:hi]))
    return (float(k), float(ac[k])) if ac[k] >= MIN_ACORR else (np.nan, float(ac[k]))


def session(mo, dy):
    z = load_session_labels(mo, dy)
    if z is None:
        return None
    bp, cp = vr_paths(mo, dy)
    if not (os.path.exists(bp) and os.path.exists(cp)):
        return None
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    trials_all = beh['trials'].as_dataframe()
    trials, orig = clip_trials(trials_all, clusters)
    keep = np.isin(trials_all.number.values.astype(int), orig)
    tn, trav = beh['trial_number'], beh['travel']
    dt = trav - (float(np.asarray(tn.values)[0]) - 1) * TL
    moving = beh['S'].threshold(3.0, method='above').time_support
    n_all = len(trials_all)
    ids = [int(c) for c in z['cluster_id']]
    have = [c for c in ids
            if c in set(int(x) for x in clusters.index) and (mo, dy, c) in GRID]
    if not have:
        return None
    tc = nap.compute_1d_tuning_curves(clusters[have], dt, nb_bins=n_all * NBIN,
                                      minmax=[0, n_all * TL], ep=moving)
    bin_cm = TL / NBIN
    rng = np.random.default_rng(0)
    rows = []
    for c in have:
        i = ids.index(c)
        lab = np.asarray(z['labels'][i])
        M = np.asarray(tc[c]).reshape(n_all, NBIN)[keep]
        S = np.array([smooth_nanaware(r, sigma=SIGMA) for r in M])
        anch, non = lab == 1, lab == 0
        if anch.sum() < MIN_TEMPLATE or non.sum() < MIN_NON:
            continue
        rows.append(dict(mouse=mo, day=dy, cluster_id=c,
                         maps=S.astype(np.float32), labels=lab.astype(np.int8),
                         nbin=NBIN, bin_cm=bin_cm))
    return rows


if __name__ == '__main__':
    sess = sorted({(int(f.split('M')[1].split('D')[0]),
                    int(f.split('D')[1].split('.')[0]))
                   for f in os.listdir(_configured_file('labels', root=PS)) if f.endswith('.npz')})
    out, t0 = [], time.time()
    print(f'{len(sess)} sessions', flush=True)
    for mo, dy in sess:
        try:
            t = session(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if not t:
            continue
        out += t
        print(f'  M{mo}D{dy}: {len(t)} grid cells, {time.time() - t0:.0f}s',
              flush=True)
    np.savez_compressed(_configured_file('drift_maps_npz', root=PS),
                        meta=np.array([(r['mouse'], r['day'], r['cluster_id'])
                                       for r in out]),
                        maps=np.array([r['maps'] for r in out], dtype=object),
                        labels=np.array([r['labels'] for r in out], dtype=object),
                        bin_cm=out[0]['bin_cm'], allow_pickle=True)
    print(f'cached {len(out)} grid cells in {time.time() - t0:.0f}s', flush=True)
