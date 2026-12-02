"""Build unfiltered whole-track and track-segment anchoring labels with trial behaviour.
Supports session workers and fills missing segments in existing session files.
"""

from spatial_manifolds.common.config import file_path as _configured_file


import os, sys, time, warnings
import numpy as np
import pynapple as nap
from spatial_manifolds.anchoring.classifier import load_session_labels
from spatial_manifolds.encoding.open_field import fam
from spatial_manifolds.data.session import CLS, NBIN, TL, clip_trials, spatial_cell_ids, vr_paths
from spatial_manifolds.anchoring.segments import OUT, PS, behaviour, labels, segment

warnings.filterwarnings('ignore')

os.makedirs(OUT, exist_ok=True)

SEGMENTS = {'pre': (0, 50), 'pre2': (-30, 50), 'bb': (-30, 30), 'bb0': (0, 30),
            'tz': (50, 110)}                                               # cm

def build(mouse, day):
    z = load_session_labels(mouse, day)
    bp, cp = vr_paths(mouse, day)
    if z is None or not (os.path.exists(bp) and os.path.exists(cp)):
        return None
    path = _configured_file('m_mouse_d_day_npz', root=OUT, mouse=mouse, day=day)
    old = dict(np.load(path, allow_pickle=True)) if os.path.exists(path) else None
    todo = [k for k in SEGMENTS if old is None or f'labels_{k}' not in old]
    if not todo:
        return 0
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    trials_all = beh['trials'].as_dataframe()
    trials, orig = clip_trials(trials_all, clusters)
    keep = np.isin(trials_all.number.values.astype(int), orig)
    assert np.array_equal(trials.number.values.astype(int), z['trial'].astype(int))
    tn, trav = beh['trial_number'], beh['travel']
    dt = trav - (float(np.asarray(tn.values)[0]) - 1) * TL
    moving = beh['S'].threshold(3.0, method='above').time_support
    n_tr = len(trials_all)
    ids = (list(old['cluster_id']) if old is not None else
           spatial_cell_ids(mouse, day, clusters, region=None, classes=('GC', 'NGS', 'NS')))
    if not ids:
        return None
    tc = nap.compute_1d_tuning_curves(clusters[ids], dt, nb_bins=n_tr * NBIN,
                                      minmax=[0, n_tr * TL], ep=moving)
    out = old if old is not None else {}
    if old is None:
        reg = CLS[(CLS.mouse == mouse) & (CLS.day == day)].set_index('cluster_id').brain_region
        thr0 = dict(zip(z['cluster_id'].astype(int), z['null_thr']))
        out['labels_full'] = np.array([
            labels(np.asarray(tc[c]).reshape(n_tr, NBIN)[keep], thr0.get(int(c))) for c in ids])
        out['region'] = np.array([fam(reg.get(int(c))) or '' for c in ids])
        out['cluster_id'] = np.array(ids, int)
        out['trial'] = trials.number.values.astype(int)
        out['ttype'] = trials.type.values.astype(str)
        out['hit'] = (trials.performance.values == 'hit').astype(int)
        out.update({k: v.values for k, v in behaviour(beh, trials).items()})
    for k in todo:
        lo, hi = SEGMENTS[k]
        out[f'labels_{k}'] = np.array([
            labels(segment(np.asarray(tc[c]), n_tr, lo, hi)[keep]) for c in ids])
    np.savez_compressed(path, **out)
    return len(ids)

if __name__ == '__main__':
    w, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    sess = sorted({(int(f[1:3]), int(f.split('D')[1].split('.')[0]))
                   for f in os.listdir(_configured_file('labels', root=PS)) if f.endswith('.npz')})
    mine = [s for i, s in enumerate(sess) if i % nw == w]
    t0 = time.time()
    for k, (mo, dy) in enumerate(mine, 1):
        try:
            n = build(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        print(f'[w{w} {k}/{len(mine)}] M{mo}D{dy}: {n} cells, {time.time()-t0:.0f}s', flush=True)
