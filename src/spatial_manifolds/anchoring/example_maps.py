"""Reusable anchoring example_maps methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


import numpy as np
import pynapple as nap
from spatial_manifolds.anchoring import segments as B

EXAMPLES = {"MEC": (25, 23), "SUB": (26, 19), "VIS": (28, 20)}  # chosen from pick_fig2_examples.pdf
N_CELLS, N_CAND = 3, 12
MIN_RATE, MIN_ANCH = 1.0, 10  # Hz on the track; anchored trials per half-split


def pc1_loading(X):
    """First-component loadings of a cells x trials label matrix, signed so that
    the component's score rises with the fraction of cells anchored."""
    Xc = np.nan_to_num(X - np.nanmean(X, 1, keepdims=True))
    U, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    sign = np.sign(np.corrcoef(Vt[0], np.nanmean(X, 0))[0, 1])
    return U[:, 0] * sign


def reliability(M, lab):
    """Split-half correlation of the mean map over the cell's anchored trials."""
    tr = np.where(lab == 1)[0]
    if len(tr) < 2 * MIN_ANCH:
        return np.nan
    on = M[:, 15:]  # 0-200 cm (2 cm bins from -30)
    a, b = np.nanmean(on[tr[::2]], 0), np.nanmean(on[tr[1::2]], 0)
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 10 else np.nan


def session_maps(region, mouse, day, n_cand=N_CAND):
    """Maps of the n_cand cells loading most on the whole-track state, with their
    ids, loadings, mean rates and anchored-trial reliability."""
    z = np.load(_configured_file('b_out_m_mouse_d_day_npz', B_OUT=B.OUT, mouse=mouse, day=day), allow_pickle=True)
    m = z["region"] == region
    L = z["labels_full"][m]
    ids = z["cluster_id"][m].astype(int)
    load = pc1_loading(L)
    top = np.argsort(load)[::-1][:n_cand]
    bp, cp = B.vr_paths(mouse, day)
    beh, clusters = nap.load_file(bp), nap.load_file(cp)
    trials_all = beh["trials"].as_dataframe()
    trials, orig = B.clip_trials(trials_all, clusters)
    keep = np.isin(trials_all.number.values.astype(int), orig)
    assert np.array_equal(trials.number.values.astype(int), z["trial"].astype(int))
    tn, trav = beh["trial_number"], beh["travel"]
    dt = trav - (float(np.asarray(tn.values)[0]) - 1) * B.TL
    moving = beh["S"].threshold(3.0, method="above").time_support
    n_tr = len(trials_all)
    tc = nap.compute_1d_tuning_curves(
        clusters[list(ids[top])], dt, nb_bins=n_tr * B.NBIN, minmax=[0, n_tr * B.TL], ep=moving
    )
    maps = np.array([B.segment(np.asarray(tc[c]), n_tr, -30, 200)[keep] for c in ids[top]])
    rate = np.nanmean(maps[:, :, 15:], axis=(1, 2))
    rel = np.array([reliability(M_, L[i]) for M_, i in zip(maps, top)])
    return dict(maps=maps, ids=ids[top], load=load[top], rate=rate, rel=rel)


def choose_cells(s, n=N_CELLS):
    """The n most reliable maps among cells above the rate floor, in loading order."""
    ok = np.where((s["rate"] >= MIN_RATE) & np.isfinite(s["rel"]))[0]
    best = ok[np.argsort(s["rel"][ok])[::-1][:n]]
    if len(best) < n:  # too few: fill by loading
        best = np.r_[best, [i for i in range(len(s["ids"])) if i not in best][: n - len(best)]]
    return np.sort(best)
