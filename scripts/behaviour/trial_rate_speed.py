"""Compare cell firing rates across anchoring states using running epochs and speed matching."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
import pynapple as nap
from spatial_manifolds.anchoring.classifier import load_session_labels

ROOT = str(_paths.REPO_ROOT)
FIG = f'{_paths.WORK_ROOT}'
PS = _configured_file('population_state', root=_paths.DATA_ROOT)
OUT = _configured_file('trial_rate_speed_csv', root=PS)
RUN, NQ, MIN_STATE = 3.0, 10, 5

from spatial_manifolds.data.session import clip_trials, vr_paths


def matched(speed, anch, rng, nq=NQ):
    """Equal trial counts per state within deciles of running speed."""
    ok = np.isfinite(speed)
    q = np.quantile(speed[ok], np.linspace(0, 1, nq + 1))
    q[0] -= 1; q[-1] += 1
    ka, kn = [], []
    for i in range(nq):
        m = ok & (speed >= q[i]) & (speed < q[i + 1])
        a, n = np.where(m & anch)[0], np.where(m & ~anch)[0]
        k = min(len(a), len(n))
        if k:
            ka += list(rng.choice(a, k, replace=False))
            kn += list(rng.choice(n, k, replace=False))
    return np.array(ka, int), np.array(kn, int)


def session(mo, dy, rng):
    z = load_session_labels(mo, dy)
    if z is None:
        return None
    bp, cp = vr_paths(mo, dy)
    if not (os.path.exists(bp) and os.path.exists(cp)):
        return None
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    trials, _ = clip_trials(beh['trials'].as_dataframe(), clusters)
    trials['number'] = trials.number.astype(int)
    ids_lab = [int(c) for c in z['cluster_id']]
    T = trials.set_index('number').loc[[t for t in z['trial'].astype(int)]]
    S = beh['S']
    st, sv = np.asarray(S.index), np.asarray(S.values, float)
    dt_s = float(np.median(np.diff(st)))
    spd, dur, wins = [], [], []
    for s0, e0 in zip(T.start.values.astype(float), T.end.values.astype(float)):
        m = (st >= s0) & (st <= e0) & (sv >= RUN)
        spd.append(float(sv[m].mean()) if m.sum() > 5 else np.nan)
        dur.append(float(m.sum() * dt_s))
        wins.append(st[m])
    spd = np.array(spd); dur = np.array(dur)
    pop = np.asarray(z['frac_anch'], float) > .5
    ka, kn = matched(spd, pop, rng)
    have = [c for c in ids_lab if int(c) in set(int(x) for x in clusters.index)]
    rows = []
    for c in have:
        t = np.asarray(clusters[c].index, float)
        cnt = np.array([np.sum((t >= w[0]) & (t <= w[-1])) if len(w) else 0
                        for w in wins], float)
        with np.errstate(invalid='ignore', divide='ignore'):
            rate = np.where(dur > 0, cnt / np.maximum(dur, 1e-9), np.nan)

        def mean_of(idx):
            v = rate[idx]
            v = v[np.isfinite(v)]
            return float(v.mean()) if len(v) >= MIN_STATE else np.nan

        rows.append(dict(
            mouse=mo, day=dy, cluster_id=int(c),
            rate_a=mean_of(np.where(pop)[0]), rate_n=mean_of(np.where(~pop)[0]),
            rate_a_sm=mean_of(ka), rate_n_sm=mean_of(kn),
            spd_a=float(np.nanmean(spd[pop])), spd_n=float(np.nanmean(spd[~pop])),
            spd_a_sm=float(np.nanmean(spd[ka])) if len(ka) else np.nan,
            spd_n_sm=float(np.nanmean(spd[kn])) if len(kn) else np.nan,
            n_match=len(ka)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    w, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    sess = sorted({(int(f.split('M')[1].split('D')[0]),
                    int(f.split('D')[1].split('.')[0]))
                   for f in os.listdir(_configured_file('labels', root=PS)) if f.endswith('.npz')})
    mine = [s for i, s in enumerate(sess) if i % nw == w]
    path = OUT if nw == 1 else OUT.replace('.csv', _configured_file('w_w_csv', w=w))
    out, t0 = [], time.time()
    print(f'worker {w}/{nw}: {len(mine)} sessions', flush=True)
    for mo, dy in mine:
        try:
            t = session(mo, dy, np.random.default_rng(abs(hash((mo, dy))) % 2**32))
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if t is None or not len(t):
            continue
        out.append(t)
        pd.concat(out, ignore_index=True).to_csv(path, index=False)
        print(f'  M{mo}D{dy}: {len(t)} cells, {time.time()-t0:.0f}s', flush=True)
    print(f'worker {w} done in {time.time()-t0:.0f}s', flush=True)
