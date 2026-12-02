"""Open-field decomposition of cells into position (P), head direction (H) and
speed (S) coding, or combinations of them: the Hardcastle et al. (2017)
procedure with XGBoost in place of the LN model.

Usage:  python3 open_field_tuning.py worker n_workers
        python3 open_field_tuning.py                      (collect, after the workers)
        run_of_xgb.sh does both.

Kept from Hardcastle, Maheswaranathan, Ganguli & Giocomo (2017, Neuron 94,
375-387; code at GiocomoLab/ln-model-of-mec-neurons):
  - spike counts in 20 ms bins, Poisson likelihood
  - 10-fold cross-validation, each fold 5 chunks spread through the session
    (their 50-section scheme), so every fold samples the whole session
  - performance: test log-likelihood increase over a constant-rate model fit
    on the training folds, in bits per spike
  - forward selection: the best single-variable model, then the best model
    adding one variable, kept only if better over the 10 folds (one-sided
    Wilcoxon signed-rank, p < 0.05), and so on; the selected model must beat
    the constant-rate model (signed-rank, p < 0.05) or the cell is unclassified

Replaced: the LN model (one-hot tuning curves under a roughness penalty) by a
Poisson gradient-boosted tree model (xgboost, count:poisson) on the raw
variables. Tree depth is each model's number of input columns (P 2, H 2, S 1,
PH 4, PHS 5). That is the deepest that adds anything: a path of
depth d tests at most min(d, p) of p columns, so a deeper tree only re-splits
columns already used, and a sum of depth-p trees already spans every
piecewise-constant function on a grid of thresholds (a box indicator is a
product of p interval indicators, which expands into 2^p products of one-sided
steps, each a depth-p tree). Depth beyond p therefore changes only how many
trees a fit needs, not what it can fit. The number of trees is set inside each
fold, without the test fold, by early stopping on one held-out training fold
(the work the LN model's roughness penalty does): up to 1,000 trees, stopping
after 30 that fail to improve the validation likelihood, so that shallow
models, which need many trees, are not stopped before they converge.

Variables per 20 ms bin, from OF1 (the session the cell classes come from;
tracking at ~16 Hz, linearly interpolated): P = (x, y); H = (sin, cos) of head
direction, since a tree cannot split across the wrap at +-pi; S = speed.
Hardcastle's fourth variable, theta phase, is not used: the open-field theta
series is not part of the local dataset.

Only the models forward selection visits are fit (at most 6 of the 7).
Cells: curated GC/NGS/NS cells of every labelled session, grouped by the region
families of Figure S3. Writes data/of_xgb/M{m}D{d}.csv and, when run without
arguments, data/of_xgb/of_xgb_cells.csv.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import sys
import warnings
import numpy as np
import pandas as pd
pass                                                   # noqa: E402
from spatial_manifolds.encoding.open_field import DT, OUT, fam, select, session_bins

warnings.filterwarnings('ignore')

ROOT = str(_paths.REPO_ROOT)

os.makedirs(OUT, exist_ok=True)

MIN_SPIKES = 100

def run_session(mo, dy, cells):
    path = _configured_file('m_mouse_d_day_csv', root=OUT, mouse=mo, day=dy)
    if os.path.exists(path):
        return
    B = session_bins(mo, dy)
    if B is None:
        print(f'M{mo}D{dy}: skipped (no OF1)', flush=True)
        return
    rows = []
    for c, region in cells:
        if c not in B['cl'].index:
            continue
        y = np.histogram(np.asarray(B['cl'][c].index, float), B['edges'])[0].astype(float)
        if y.sum() < MIN_SPIKES:
            continue
        model, LL = select(y, B['F'], B['vars'], B['fold'])
        rec = dict(mouse=mo, day=dy, cluster_id=c, region=region, n_spikes=int(y.sum()),
                   rate=y.sum() / (len(y) * DT), model=model, vars=''.join(B['vars']))
        rec.update({f'llh_{"".join(m)}': np.nanmean(v) for m, v in LL.items()})
        rows.append(rec)
    pd.DataFrame(rows).to_csv(path + '.part', index=False)
    os.replace(path + '.part', path)
    print(f'M{mo}D{dy}: {len(rows)} cells', flush=True)

def sessions():
    C = pd.read_csv(_configured_file('cell_classifications_v2_csv_3', root=_paths.DATA_ROOT))
    C = C[C.cell_class_of1.isin(['GC', 'NGS', 'NS'])]
    C['fam'] = [fam(x) for x in C.brain_region]
    C = C[C.fam.notna()]
    lab = sorted({(int(f.split('M')[1].split('D')[0]), int(f.split('D')[1].split('.')[0]))
                  for f in os.listdir(_configured_file('population_state_labels', root=_paths.DATA_ROOT)) if f.endswith('.npz')})
    return [(mo, dy, list(zip(c.cluster_id.astype(int), c.fam)))
            for mo, dy in lab for c in [C[(C.mouse == mo) & (C.day == dy)]] if len(c)]

if __name__ == '__main__':
    S = sessions()
    if len(sys.argv) == 3:
        w, nw = int(sys.argv[1]), int(sys.argv[2])
        # largest sessions first across workers, so they finish together
        S = sorted(S, key=lambda s: -len(s[2]))
        for i, (mo, dy, cells) in enumerate(S):
            if i % nw == w:
                try:
                    run_session(mo, dy, cells)
                except Exception as e:
                    if os.environ.get("SPATIAL_STRICT") == "1":
                        raise
                    print(f'M{mo}D{dy} failed: {e!r}', flush=True)
    else:
        files = [_configured_file('m_mouse_d_day_csv', root=OUT, mouse=mo, day=dy) for mo, dy, _ in S]
        missing = [p for p in files if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError('Unfinished open-field workers: ' + ', '.join(missing))
        if not files:
            raise ValueError('No open-field sessions to collect.')
        A = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        A['model'] = A.model.fillna('')
        keep = pd.DataFrame([(mo, dy, c) for mo, dy, cells in S for c, _ in cells],
                            columns=['mouse', 'day', 'cluster_id'])
        A = A.merge(keep, on=['mouse', 'day', 'cluster_id'])  # cells excluded since the fit drop out
        A.to_csv(_configured_file('of_xgb_cells_csv', root=OUT), index=False)
        print(f'{len(A)} cells, {A.groupby(["mouse", "day"]).ngroups} sessions, '
              f'variables {sorted(A["vars"].unique())}')
        print(pd.crosstab(A.region, A.model, normalize='index').round(3))
