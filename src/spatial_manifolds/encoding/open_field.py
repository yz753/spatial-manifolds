"""Open-field neural encoding and covariate selection; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import numpy as np
import xgboost as xgb
from scipy.stats import wilcoxon
import pynapple as nap  # noqa: E402

SRC = str(_paths.NWB_ROOT)
OUT = _configured_file('of_xgb', root=_paths.DATA_ROOT)
DT = 0.02
N_FOLD, N_CHUNK = 10, 5
ALPHA = 0.05
XGB = dict(
    objective="count:poisson",
    n_estimators=1000,
    learning_rate=0.1,
    min_child_weight=10,
    subsample=0.8,
    tree_method="hist",
    n_jobs=1,
    max_delta_step=0.7,
    early_stopping_rounds=30,
    eval_metric="poisson-nloglik",
)
CEREB = ("SIM", "CUL", "CENT", "AN", "PRM", "COPY", "PFL", "FL", "DEC", "FOTU", "PYR", "UVU", "NOD", "CB")


def fam(r):
    """Region family, as Figure S3 (fig1_supp_nonmec.fam)."""
    r = str(r)
    if r.startswith("ENTm"):
        return "MEC"
    if r.startswith("VIS"):
        return "VIS"
    if r.startswith(("PRE", "POST", "PAR", "SUB")):
        return "SUB"
    if r.startswith(CEREB):
        return "CB"
    return None


def session_bins(mo, dy):
    stem = _configured_file('m_mouse_d_day_of1_sub_m_mouse_ses_d_day_typ_of1', root=SRC, mouse=mo, day=dy)
    if not os.path.exists(_configured_file('stem_beh_nwb', stem=stem)):
        return None
    beh = nap.load_file(_configured_file('stem_beh_nwb', stem=stem))
    cl = nap.load_file(_configured_file('stem_srt_kilosort4_clusters_npz', stem=stem))
    t = np.asarray(beh["S"].index, float)
    edges = np.arange(max(0.0, t[0]), t[-1], DT)
    tc = edges[:-1] + DT / 2
    it = lambda k: np.interp(tc, np.asarray(beh[k].index, float), np.asarray(beh[k].values, float))
    h = np.asarray(beh["H"].values, float)
    th = np.asarray(beh["H"].index, float)
    F = {
        "P": np.c_[it("P_x"), it("P_y")],
        "H": np.c_[np.interp(tc, th, np.sin(h)), np.interp(tc, th, np.cos(h))],
        "S": it("S")[:, None],
    }
    sec = np.minimum((np.arange(len(tc)) * N_FOLD * N_CHUNK) // len(tc), N_FOLD * N_CHUNK - 1)
    return dict(edges=edges, F=F, vars=["P", "H", "S"], fold=sec % N_FOLD, cl=cl)


def fold_llh(y, X, fold):
    """Test log-likelihood gain over the constant rate, bits/spike, per fold;
    depth = number of input columns, trees by early stopping on a training fold."""
    out = np.full(N_FOLD, np.nan)
    for k in range(N_FOLD):
        tr, te = fold != k, fold == k
        n = y[te].sum()
        if n == 0 or y[tr].sum() == 0:
            continue
        va = fold == (k + 1) % N_FOLD
        fi = tr & ~va
        best = xgb.XGBRegressor(max_depth=X.shape[1], **XGB).fit(
            X[fi], y[fi], eval_set=[(X[va], y[va])], verbose=False
        )
        r0 = y[tr].mean()
        mu = np.clip(best.predict(X[te]), 1e-9, None)
        ll = (y[te] * np.log(mu) - mu).sum()
        ll0 = (y[te] * np.log(r0) - r0).sum()
        out[k] = (ll - ll0) / n / np.log(2)
    return out


def select(y, F, vars_, fold):
    """Hardcastle forward selection, fitting only the models it visits."""
    LL = {}
    get = lambda m: LL.setdefault(m, fold_llh(y, np.hstack([F[v] for v in m]), fold))
    better = lambda a, b: (
        np.isfinite(a - b).sum() >= 5
        and wilcoxon(a, b, alternative="greater", nan_policy="omit").pvalue < ALPHA
    )
    cur = max([(v,) for v in vars_], key=lambda m: np.nanmean(get(m)))
    while len(cur) < len(vars_):
        cand = [tuple(v for v in vars_ if v in cur or v == w) for w in vars_ if w not in cur]
        nxt = max(cand, key=lambda m: np.nanmean(get(m)))
        if better(LL[nxt], LL[cur]):
            cur = nxt
        else:
            break
    a = LL[cur]
    a = a[np.isfinite(a)]
    ok = len(a) >= 5 and wilcoxon(a, alternative="greater").pvalue < ALPHA
    return ("".join(cur) if ok else ""), LL
