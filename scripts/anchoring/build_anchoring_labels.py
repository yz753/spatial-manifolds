"""Build the canonical anchoring labels once, so every figure reads the same file.

Usage:  python3 build_anchoring_labels.py [worker n_workers]

Labels are computed with the shared spatial_manifolds.anchoring.classifier classifier
and saved for downstream analyses and figures. Reusing them avoids repeating
the per-cell null shuffles. If the classifier changes, rerun this step and
the downstream analyses to keep their outputs consistent.

WHAT IT WRITES, all under data/population_state/

  labels/M{mouse}D{day}.npz     per session:
        labels      (n_cells, n_trials) 1 anchored / 0 non / NaN unclassified
        cluster_id  (n_cells,)
        trial       (n_trials,) trial numbers, already clipped to the ephys window
        frac_anch   (n_trials,) population state: fraction of cells anchored
        pc1         (n_trials,) PC1 of the cell x trial matrix, oriented to
                    correlate positively with frac_anch
        pc1_load    (n_cells,)  each cell's loading on that axis
        pc1_var     share of label variance carried by PC1
        null_thr    (n_cells,)  the cell's own chance threshold
        gate        (n_cells,)  'split kept' / 'all anchored' / 'all non-anchored'

  anchoring_cells.csv           one row per cell, with region, gate action,
                                null threshold and anchored fraction
  anchoring_trials.csv          one row per trial: frac_anch, pc1, n_cells
  null_thresholds.npz           the shuffle cache, so nothing reshuffles again

The per-cell labels use ALL curated cells (GC/NGS/NS, any region). The
population state and PC1 are computed over ALL curated ENTm cells -- grid,
non-grid spatial AND narrow-spiking. Restricting the population to spatial cells
only changes the state (r = 0.63 between the two definitions) and, because
fewer cells means fewer sessions carrying both states, changes which sessions
survive the four-cell inclusion rule.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import pynapple as nap
from spatial_manifolds.anchoring.classifier import trial_cluster_labels, null_mean_corr, save_null_cache

from spatial_manifolds.data.session import CLS, NBIN, TL, clip_trials, spatial_cell_ids, trial_cluster_labels, vr_paths

OUT = str(_paths.DATA_ROOT) + _configured_file('population_state_2')
os.makedirs(_configured_file('labels', root=OUT), exist_ok=True)


def gate_action(mc, thr):
    """Which branch the absolute gate took, for the record."""
    from sklearn.cluster import KMeans
    v = np.isfinite(mc)
    if v.sum() < 6:
        return 'unclassified'
    km = KMeans(2, n_init=10, random_state=0).fit(mc[v].reshape(-1, 1))
    lo, hi = np.sort(km.cluster_centers_.ravel())
    return ('all non-anchored' if hi < thr else
            'all anchored' if lo >= thr else 'split kept')


def build(mouse, day):
    bp, cp = vr_paths(mouse, day)
    if not (os.path.exists(bp) and os.path.exists(cp)):
        return None
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    trials_all = beh['trials'].as_dataframe()
    trials, orig = clip_trials(trials_all, clusters)
    keep = np.isin(trials_all.number.values.astype(int), orig)
    tn, trav = beh['trial_number'], beh['travel']
    dt = trav - (float(np.asarray(tn.values)[0]) - 1) * TL
    moving = beh['S'].threshold(3.0, method='above').time_support
    n_tr = len(trials_all)

    pop_ids = set(spatial_cell_ids(mouse, day, clusters,
                                   classes=tuple(_paths.parameter('population', 'classes'))))   # all ENTm
    all_ids = spatial_cell_ids(mouse, day, clusters, region=None,
                               classes=tuple(_paths.parameter('population', 'classes')))
    if len(pop_ids) < 5 or not all_ids:
        return None
    tc = nap.compute_1d_tuning_curves(clusters[all_ids], dt, nb_bins=n_tr * NBIN,
                                      minmax=[0, n_tr * TL], ep=moving)
    L, ids, thrs, acts = [], [], [], []
    for c in all_ids:
        M = np.asarray(tc[c]).reshape(n_tr, NBIN)[keep]
        lab, mc, sm, _ = trial_cluster_labels(M)
        v = np.isfinite(mc)
        thr = null_mean_corr(sm[v]) if v.sum() >= 6 else np.nan
        L.append(lab); ids.append(int(c)); thrs.append(thr)
        acts.append(gate_action(mc, thr) if np.isfinite(thr) else 'unclassified')
    L = np.array(L); ids = np.array(ids)

    in_pop = np.array([i in pop_ids for i in ids])
    P = L[in_pop]
    usable = ~np.isnan(P).all(axis=1)
    P = P[usable]
    if P.shape[0] < 5:
        return None
    frac = np.nanmean(P, axis=0)
    Pc = np.nan_to_num(P - np.nanmean(P, axis=1, keepdims=True))
    U, sv, Vt = np.linalg.svd(Pc, full_matrices=False)
    pc1, load = Vt[0], U[:, 0]
    if np.corrcoef(pc1, np.nan_to_num(frac))[0, 1] < 0:      # sign is arbitrary
        pc1, load = -pc1, -load
    var = float(sv[0] ** 2 / np.sum(sv ** 2))

    full_load = np.full(len(ids), np.nan)
    full_load[np.where(in_pop)[0][usable]] = load
    np.savez_compressed(_configured_file('labels_m_mouse_d_day_npz_2', root=OUT, mouse=mouse, day=day),
                        labels=L, cluster_id=ids,
                        trial=trials.number.values.astype(int), orig_trial=orig,
                        frac_anch=frac, pc1=pc1, pc1_load=full_load,
                        pc1_var=var, null_thr=np.array(thrs),
                        gate=np.array(acts))
    cells = pd.DataFrame(dict(mouse=mouse, day=day, cluster_id=ids,
                              in_population=in_pop, null_thr=thrs, gate=acts,
                              pc1_load=full_load,
                              frac_anch=np.nanmean(L, axis=1)))
    tr = pd.DataFrame(dict(mouse=mouse, day=day,
                           trial=trials.number.values.astype(int), orig_trial=orig,
                           frac_anch=frac, pc1=pc1, n_cells=P.shape[0],
                           pc1_var=var))
    return cells, tr


if __name__ == '__main__':
    w, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    marker = _configured_file('anchoring_worker_complete', root=OUT, worker=w)
    if os.path.exists(marker):
        os.unlink(marker)
    sess = sorted({(int(m), int(d)) for m, d in
                   CLS[['mouse', 'day']].drop_duplicates().values})
    mine = [s for i, s in enumerate(sess) if i % nw == w]
    print(f'worker {w}/{nw}: {len(mine)} of {len(sess)} sessions', flush=True)
    C, T, t0 = [], [], time.time()
    for k, (mo, dy) in enumerate(mine, 1):
        try:
            got = build(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if got is None:
            continue
        C.append(got[0]); T.append(got[1])
        save_null_cache()
        print(f'[w{w} {k}/{len(mine)}] M{mo}D{dy}: {len(got[0])} cells, '
              f'{time.time()-t0:.0f}s', flush=True)
    if not C:
        raise RuntimeError(f'Worker {w}/{nw} produced no valid session tables.')
    for frames, key in ((C, 'anchoring_cells_w_w_csv'), (T, 'anchoring_trials_w_w_csv')):
        destination = _configured_file(key, root=OUT, w=w)
        pd.concat(frames, ignore_index=True).to_csv(destination + '.tmp', index=False)
        os.replace(destination + '.tmp', destination)
    with open(marker, 'w') as stream:
        stream.write(str(nw))
    print(f'worker {w} done in {time.time()-t0:.0f}s', flush=True)
