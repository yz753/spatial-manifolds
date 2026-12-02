"""Calculate cell and regional agreement with the population anchoring axis.
Uses cached labels, leave-one-cell-out axes and circular-shift nulls.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from spatial_manifolds.anchoring.classifier import load_session_labels

PS = str(_paths.DATA_ROOT) + _configured_file('population_state_2')
CLS_CSV = str(_paths.DATA_ROOT) + _configured_file('cell_classifications_v2_csv')
N_SHIFT = 200


def axis_from(M, frac):
    Mc = np.nan_to_num(M - np.nanmean(M, axis=1, keepdims=True))
    U, sv, Vt = np.linalg.svd(Mc, full_matrices=False)
    pc = Vt[0]
    if np.corrcoef(pc, np.nan_to_num(frac))[0, 1] < 0:
        pc = -pc
    return pc, float(sv[0] ** 2 / np.sum(sv ** 2))


def session(mo, dy, rng):
    z = load_session_labels(mo, dy)
    if z is None:
        return None
    L, ids = z['labels'], z['cluster_id']
    in_pop = np.isfinite(z['pc1_load'])
    frac = z['frac_anch']
    P = L[in_pop]
    usable = ~np.isnan(P).all(axis=1)
    P = P[usable]
    if P.shape[0] < 5:
        return None
    pop_ids = list(ids[in_pop][usable])
    pc1_all, var = axis_from(P, frac)

    rows = []
    for k, c in enumerate(ids):
        v = np.nan_to_num(L[k])
        if np.std(v) == 0:
            # Keep zero-variance cells with undefined correlations (NaN), so they
            # remain in the denominator of cell-fraction summaries.
            rows.append(dict(mouse=mo, day=dy, cluster_id=int(c), r=np.nan,
                             r_null=np.nan, r_null_abs=np.nan,
                             r_null_signed=np.nan, r_null_sd=np.nan,
                             p=np.nan, pc1_var=var,
                             frac_anch=float(np.nanmean(v)),
                             is_mec=bool(in_pop[k])))
            continue
        if c in pop_ids and len(pop_ids) > 5:
            pc, _ = axis_from(np.delete(P, pop_ids.index(c), axis=0), frac)
        else:
            pc = pc1_all
        r = float(np.corrcoef(v, pc)[0, 1])
        null = np.array([np.corrcoef(np.roll(v, s), pc)[0, 1]
                         for s in rng.integers(5, len(v) - 5, N_SHIFT)])
        rows.append(dict(mouse=mo, day=dy, cluster_id=int(c), r=r,
                         r_null=float(np.nanmean(np.abs(null))),
                         r_null_abs=float(np.nanmean(np.abs(null))),
                         r_null_signed=float(np.nanmean(null)),
                         r_null_sd=float(np.nanstd(null)),
                         p=float((np.abs(null) >= abs(r)).mean()),
                         pc1_var=var, frac_anch=float(np.nanmean(v)),
                         is_mec=bool(in_pop[k])))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    sess = sorted({(int(f.split('M')[1].split('D')[0]), int(f.split('D')[1].split('.')[0]))
                   for f in os.listdir(_configured_file('labels', root=PS)) if f.endswith('.npz')})
    out, t0 = [], time.time()
    for k, (mo, dy) in enumerate(sess, 1):
        try:
            R = session(mo, dy, np.random.default_rng(abs(hash((mo, dy))) % 2**32))
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if R is None or not len(R):
            continue
        out.append(R)
        if k % 10 == 0:
            print(f'[{k}/{len(sess)}] {time.time()-t0:.0f}s', flush=True)
    A = pd.concat(out, ignore_index=True)

    # join region and class so pc1_by_region.csv keeps the columns its readers expect
    C = pd.read_csv(CLS_CSV)
    keep = [c for c in ('mouse', 'day', 'cluster_id', 'brain_region',
                        'cell_class_of1', 'coord_SCs_x') if c in C.columns]
    A = A.merge(C[keep].drop_duplicates(['mouse', 'day', 'cluster_id']),
                on=['mouse', 'day', 'cluster_id'], how='left')
    # kept for backwards compatibility, now comparing like with like; `r` is
    # the effect size to report and `p` the significance -- see the module
    # docstring for why the old signed-minus-absolute version was wrong
    A['excess'] = A.r.abs() - A.r_null_abs
    # the categories the figures expect: a cell can be significantly ANTI-
    # correlated with the axis, which is a different claim from being unrelated
    # to it, so 'opposes' is kept separate from 'independent'
    A['cls'] = np.where(~np.isfinite(A.r), 'unclassified',
                        np.where(A.p >= .05, 'independent',
                                 np.where(A.r > 0, 'follows', 'opposes')))
    A['cell'] = A.groupby(['mouse', 'day']).cumcount()
    A.to_csv(_configured_file('pc1_by_region_csv', root=PS), index=False)
    A[['mouse', 'day', 'cell', 'cluster_id', 'r', 'p', 'cls', 'frac_anch']].to_csv(
        _configured_file('per_cell_pc1_csv', root=PS), index=False)
    print(f'\n{len(A)} cells from {A.groupby(["mouse","day"]).ngroups} sessions')
    f = A[A.is_mec].groupby(['mouse', 'day']).apply(lambda d: (d.p < .05).mean())
    print(f'  MEC cells following the axis: median {f.median():.3f} per session '
          f'(range {f.min():.3f}-{f.max():.3f})')
