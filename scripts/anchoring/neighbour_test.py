"""Test how regional anchoring states predict trial outcomes and persist across trials.
Reads the unfiltered labels produced by build_neighbour_labels.py.
"""


from spatial_manifolds.common.config import file_path as _configured_file

import os, sys
import numpy as np, pandas as pd
from spatial_manifolds.anchoring.neighbours import LAGS, MIN_CELLS, NT, PS, REGIONS, STATE, VARIANTS, auc_null, load, neighbours, persistence, profile_pcs, residual, speed_profiles, state_of

COV = ['hit', 'speed', 'speed_pre', 'speed_rz']

from spatial_manifolds.anchoring import neighbours as _methods
_methods.STATE = sys.argv[1] if len(sys.argv) > 1 else 'pc1'
STATE = _methods.STATE

if __name__ == '__main__':
    files = sorted(f for f in os.listdir(NT) if f.startswith('M') and f.endswith('.npz'))
    SP = speed_profiles([(int(f[1:3]), int(f.split('D')[1].split('.')[0])) for f in files])
    rows, pers = [], []
    for f in files:
        mo, dy, beh, st = load(f)
        tt, hit = beh.ttype.values, beh.hit.values
        nb = neighbours(tt)
        unc = np.where(tt == 'nb')[0]
        use = np.array([i for i in unc if nb[i]])
        if len(use) < 20:
            continue
        y = hit[use]
        nmean = lambda X: np.array([np.nanmean(X[nb[i]], axis=0) for i in use])

        def nstate(r, v):
            """The state on the preceding cued neighbour."""
            return np.array([st[(r, v)][nb[i][0]] for i in use])
        Cn = nmean(beh[COV].values.astype(float))                 # summaries, for panel D
        Cb = np.c_[nmean(hit[:, None].astype(float)), nmean(profile_pcs(SP[f'M{mo}D{dy}']))]
        rng = np.random.default_rng(mo * 100 + dy)
        for r in REGIONS:
            if (r, 'full') not in st:
                continue
            rec = dict(mouse=mo, day=dy, region=r, n_cells=st[(r, 'n')], n_unc=len(use),
                       hit_unc=y.mean(), hit_cued=hit[tt == 'b'].mean())
            for v in [v for v in VARIANTS if (r, v) in st]:
                s = st[(r, v)]
                rec[f'same_{v}'], rec[f'same_{v}_null'] = auc_null(s[use], y, rng)
                xn = nstate(r, v)
                rec[f'nbr_{v}'], rec[f'nbr_{v}_null'] = auc_null(xn, y, rng)
                rec[f'res_{v}'], rec[f'res_{v}_null'] = auc_null(residual(xn, Cb), y, rng)
                if r != 'MEC' and ('MEC', v) in st:
                    rec[f'mec_{v}'], rec[f'mec_{v}_null'] = auc_null(
                        residual(xn, np.c_[Cb, nstate('MEC', v)]), y, rng)
                if v != 'full':
                    ok = np.isfinite(st[(r, 'full')]) & np.isfinite(s)
                    rec[f'r_full_{v}'] = np.corrcoef(st[(r, 'full')][ok], s[ok])[0, 1]
            for k, c in enumerate(COV):
                rec[f'beh_{c}'], rec[f'beh_{c}_null'] = auc_null(Cn[:, k], y, rng)
            rows.append(rec)
            for v in [v for v in VARIANTS if (r, v) in st]:
                ac, an = persistence(st[(r, v)], rng)
                for k, a, b in zip(LAGS, ac, an):
                    pers.append(dict(mouse=mo, day=dy, region=r, labels=v, lag=k, ac=a, ac_null=b))
    if STATE == 'frac':
        R = pd.DataFrame(rows)
        for c in [c for c in R if c.endswith('_null')]:
            R[c.replace('_null', '_x')] = R[c.replace('_null', '')] - R[c]
        R.to_csv(_configured_file('neighbour_test_frac_csv', root=PS), index=False)
        sys.exit(_configured_file('wrote_root_neighbour_test_frac_csv', root=PS))
    # per session and structure: how far the black-box (and task-region) state
    # follows the whole-track state, and the session properties that might
    # explain it
    C = pd.read_csv(_configured_file('cell_classifications_v2_csv_3', root=os.path.dirname(PS)))
    ses = []
    for f in files:
        z = np.load(f'{NT}/{f}', allow_pickle=True)
        mo, dy = int(f[1:3]), int(f.split('D')[1].split('.')[0])
        u = z['ttype'] == 'nb'
        c = C[(C.mouse == mo) & (C.day == dy) & C.brain_region.astype(str).str.startswith('ENTm')]
        for r in REGIONS:
            m = z['region'] == r
            if (~np.isnan(z['labels_full'][m]).all(axis=1)).sum() < MIN_CELLS[r]:
                continue
            ff, fb, ft = (state_of(L[~np.isnan(L).all(axis=1)])
                          for L in (z[f'labels_{k}'][m] for k in ('full', 'bb', 'tz')))
            ok = np.isfinite(ff) & np.isfinite(fb) & np.isfinite(ft)
            ses.append(dict(mouse=mo, day=dy, region=r, n_cells=int(m.sum()),
                            n_gc=int((c.cell_class_of1 == 'GC').sum()) if r == 'MEC' else np.nan,
                            r_bb=np.corrcoef(ff[ok], fb[ok])[0, 1], r_tz=np.corrcoef(ff[ok], ft[ok])[0, 1],
                            ac_full=np.corrcoef(ff[:-1], ff[1:])[0, 1], hit_unc=z['hit'][u].mean(),
                            speed_pre_sd=np.nanstd(z['speed_pre'])))
    pd.DataFrame(ses).to_csv(_configured_file('neighbour_sessions_csv', root=PS), index=False)

    R = pd.DataFrame(rows)
    for c in [c for c in R if c.endswith('_null')]:
        R[c.replace('_null', '_x')] = R[c.replace('_null', '')] - R[c]
    R.to_csv(_configured_file('neighbour_test_csv', root=PS), index=False)
    pd.DataFrame(pers).to_csv(_configured_file('neighbour_persistence_csv', root=PS), index=False)
    print(R.groupby('region').size().to_dict())
