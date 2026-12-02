"""Measure cell speed tuning and predictive performance by anchoring state using Poisson GLMs."""

from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from spatial_manifolds.lfp.speed_tuning import BIN, MINBIN, binned, fits, matched_bins
from spatial_manifolds.anchoring.classifier import load_session_labels
from spatial_manifolds.lfp.speed_modulation import MIN_RATE, cv_pr2, speed_modulated

warnings.filterwarnings('ignore')

OUT2 = str(_paths.DATA_ROOT) + _configured_file('lfp')

def run_session(mo, dy, rng):
    z = load_session_labels(mo, dy)
    if z is None:
        return None
    state = {int(t): bool(f > .5) for t, f in zip(z['trial'], z['frac_anch'])}
    got = binned(mo, dy, state)
    if got is None:
        return None
    R, speed, anch, ids = got
    if anch.sum() < MINBIN or (~anch).sum() < MINBIN:
        return None
    ka, kn = matched_bins(speed, anch, rng)
    if len(ka) < MINBIN or len(kn) < MINBIN:
        return None
    ia, iN = np.where(anch)[0], np.where(~anch)[0]
    rows = []
    for i, c in enumerate(ids):
        cnt = R[:, i] * BIN                      # back to counts for Poisson
        if cnt.sum() / (len(cnt) * BIN) < MIN_RATE:
            continue
        r_obs, p_sp = speed_modulated(speed, cnt, rng)
        rec = dict(mouse=mo, day=dy, cluster_id=int(c), r_speed=r_obs,
                   p_speed=p_sp, n_match=len(ka),
                   rate=float(cnt.sum() / (len(cnt) * BIN)))
        for tag, idx_m, idx_u in (('a', ka, ia), ('n', kn, iN)):
            rec[f'pr2_{tag}'] = cv_pr2(speed[idx_m], cnt[idx_m])
            rec[f'pr2_{tag}_unmatched'] = cv_pr2(speed[idx_u], cnt[idx_u])
            b, g, rr = fits(cnt[idx_m] / BIN, speed[idx_m])
            rec[f'slope_{tag}'], rec[f'gain_{tag}'], rec[f'r_{tag}'] = b, g, rr
            rec[f'mean_rate_{tag}'] = float(cnt[idx_m].mean() / BIN)
            rec[f'mean_speed_{tag}'] = float(speed[idx_m].mean())
        rows.append(rec)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    w, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    d = str(_paths.DATA_ROOT) + _configured_file('population_state_labels_2')
    sess = sorted({(int(f.split('M')[1].split('D')[0]),
                    int(f.split('D')[1].split('.')[0]))
                   for f in os.listdir(d) if f.endswith('.npz')})
    mine = [s for i, s in enumerate(sess) if i % nw == w]
    path = _configured_file('out2_hinman_speed_w_w_csv', OUT2=OUT2, w=w)
    out, t0 = [], time.time()
    if os.path.exists(path):
        out.append(pd.read_csv(path))
    done = set(map(tuple, out[0][['mouse', 'day']].drop_duplicates().values)) \
        if out else set()
    print(f'worker {w}/{nw}: {len(mine)} sessions, {len(done)} done', flush=True)
    for mo, dy in mine:
        if (mo, dy) in done:
            continue
        try:
            t = run_session(mo, dy, np.random.default_rng(abs(hash((mo, dy))) % 2**32))
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if t is None or not len(t):
            continue
        out.append(t)
        pd.concat(out, ignore_index=True).to_csv(path, index=False)
        print(f'  M{mo}D{dy}: {len(t)} cells, {time.time()-t0:.0f}s', flush=True)
    print(f'worker {w} done in {time.time()-t0:.0f}s', flush=True)
