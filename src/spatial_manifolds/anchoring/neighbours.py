"""Reusable anchoring neighbours methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

PS = str(_paths.DATA_ROOT) + _configured_file('population_state_2')
NT = _configured_file('neighbour_test', root=PS)
REGIONS = ["MEC", "VIS", "SUB", "CB"]
MIN_CELLS = {"MEC": 15, "VIS": 15, "SUB": 15, "CB": 10}  # as fig1_supp_nonmec.py
NEAR = 3  # the cued neighbour must lie within this many trials before
MIN_OUT = 5  # hits and misses each, among usable uncued trials
N_SHIFT, SHIFT_MIN = 200, 5
N_PC = 5
SPEED_PROF = _configured_file('nt_speed_profiles_npz', NT=NT)
LAGS = range(1, 9)
VARIANTS = ("full", "pre", "pre2", "bb", "bb0", "tz")
STATE = "pc1"


def pc1_state(L):
    """z-scored PC1 score per trial of a cells x trials label matrix; trials with
    no labelled cell are NaN. Missing labels take the cell's mean."""
    ok = ~np.isnan(L).all(axis=0)
    X = np.where(np.isnan(L), np.nanmean(L, axis=1, keepdims=True), L)[:, ok]
    X = X - X.mean(axis=1, keepdims=True)
    _, sv, Vt = np.linalg.svd(X, full_matrices=False)
    sc = Vt[0] * sv[0]
    if np.corrcoef(sc, np.nanmean(L[:, ok], axis=0))[0, 1] < 0:
        sc = -sc
    out = np.full(L.shape[1], np.nan)
    out[ok] = (sc - sc.mean()) / sc.std()
    return out


def state_of(L):
    """The per-trial state of a cells x trials label matrix (cells with no label
    already dropped), by STATE."""
    if not len(L):
        return np.full(L.shape[1], np.nan)
    return pc1_state(L) if STATE == "pc1" else np.nanmean(L, axis=0)


def load(f):
    z = np.load(f"{NT}/{f}", allow_pickle=True)
    mo, dy = int(f[1:3]), int(f.split("D")[1].split(".")[0])
    beh = pd.DataFrame(
        {k: z[k] for k in ["trial", "ttype", "hit", "speed", "speed_pre", "speed_rz", "first_stop"]}
    )
    st = {}
    for r in REGIONS:
        m = z["region"] == r
        n = int((~np.isnan(z["labels_full"][m]).all(axis=1)).sum())
        if n < MIN_CELLS[r]:  # inclusion on whole-track labels, for every variant
            continue
        st[(r, "n")] = n
        for v in VARIANTS:
            if f"labels_{v}" in z.files:
                L = z[f"labels_{v}"][m]
                L = L[~np.isnan(L).all(axis=1)]
                st[(r, v)] = state_of(L)
    return mo, dy, beh, st


def speed_profiles(sessions):
    """Per-trial speed in 10 cm position bins, from the VR behaviour files; cached."""
    if os.path.exists(SPEED_PROF):
        z = np.load(SPEED_PROF)
        if all(f"M{m}D{d}" in z.files for m, d in sessions):
            return {k: z[k] for k in z.files}
    import json, warnings

    warnings.filterwarnings("ignore")
    g = {}
    from spatial_manifolds.data import session as g

    edges = np.arange(0, 201, 10)
    out = {}
    for m, d in sessions:
        bp, cp = g.vr_paths(m, d)
        beh, cl = g.nap.load_file(bp), g.nap.load_file(cp)
        tr, _ = g.clip_trials(beh["trials"].as_dataframe(), cl)
        S, P = beh["S"], beh["P"]
        ts, sv = np.asarray(S.index), np.asarray(S.values, float)
        pv = np.asarray(P.values, float)[np.searchsorted(np.asarray(P.index), ts).clip(0, len(P) - 1)]
        prof = np.full((len(tr), len(edges) - 1), np.nan)
        for j, (_, t) in enumerate(tr.iterrows()):
            m_ = (ts >= t.start) & (ts < t.end)
            i = np.digitize(pv[m_], edges) - 1
            for k in range(len(edges) - 1):
                if (i == k).any():
                    prof[j, k] = sv[m_][i == k].mean()
        out[f"M{m}D{d}"] = prof
    np.savez_compressed(SPEED_PROF, **out)
    return out


def profile_pcs(prof):
    """First N_PC principal-component scores of a session's speed profiles."""
    X = np.where(np.isfinite(prof), prof, np.nanmean(prof, axis=0))
    X = X - X.mean(0)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :N_PC] * s[:N_PC]


def neighbours(tt):
    """For each trial, the index of the nearest preceding cued trial within NEAR
    (a list, empty if there is none)."""
    cued = np.where(tt == "b")[0]
    out = []
    for i in range(len(tt)):
        b = cued[(cued < i) & (cued >= i - NEAR)]
        out.append([b[-1]] if len(b) else [])
    return out


def auc_null(x, y, rng):
    """AUC of x for y, and the mean AUC under circular shifts of x against y."""
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if y.sum() < MIN_OUT or (1 - y).sum() < MIN_OUT or np.std(x) == 0:
        return np.nan, np.nan
    obs = roc_auc_score(y, x)
    n = len(x)
    sh = rng.integers(SHIFT_MIN, n - SHIFT_MIN, N_SHIFT)
    null = np.mean([roc_auc_score(y, np.roll(x, s)) for s in sh])
    return obs, null


def residual(x, C):
    """x with the columns of C regressed out (least squares, with intercept)."""
    ok = np.isfinite(x) & np.isfinite(C).all(axis=1)
    r = np.full(len(x), np.nan)
    if ok.sum() < 10:
        return r
    A = np.c_[np.ones(ok.sum()), (C[ok] - C[ok].mean(0)) / (C[ok].std(0) + 1e-9)]
    beta = np.linalg.lstsq(A, x[ok], rcond=None)[0]
    r[ok] = x[ok] - A @ beta + x[ok].mean()
    return r


def persistence(s, rng):
    """Autocorrelation of a state series by lag, and its mean with trial order permuted."""
    s = np.nan_to_num(s - np.nanmean(s))
    ac = lambda x, k: np.corrcoef(x[:-k], x[k:])[0, 1]
    perm = [rng.permutation(s) for _ in range(100)]
    return ([ac(s, k) for k in LAGS], [np.mean([ac(p, k) for p in perm]) for k in LAGS])
