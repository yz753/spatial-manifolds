"""Reusable anchoring segments methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import numpy as np, pandas as pd
from spatial_manifolds.anchoring.classifier import trial_cluster_labels, null_mean_corr, smooth_nanaware
from spatial_manifolds.data.session import (
    BLACK_BOX,
    BS,
    NBIN,
    RZ,
    STOP_SPEED,
    TL,
    clip_trials,
    trial_cluster_labels,
    vr_paths,
)

PS = str(_paths.DATA_ROOT) + _configured_file('population_state_2')
OUT = _configured_file('neighbour_test', root=PS)
PRE_CM = 50.0  # pre-zone segment 0-50 cm: before hits and misses diverge


def segment(flat, n_tr, lo, hi):
    """(n_tr, bins) maps of lo-hi cm relative to each trial's start, from the
    session's continuous position map; bins before the first trial are NaN."""
    a, b = int(round(lo / BS)), int(round(hi / BS))
    pad = np.full(max(0, -a), np.nan)
    f = np.r_[pad, flat]
    return np.array([f[i * NBIN + a + len(pad) : i * NBIN + b + len(pad)] for i in range(n_tr)])


def labels(M, thr=None):
    """Unfiltered labels for one cell's trial x bin map; thr = gate threshold."""
    if thr is None or not np.isfinite(thr):
        sm = np.array([smooth_nanaware(r) for r in np.asarray(M, float)])
        v = sm.sum(axis=1) > 1e-6
        if v.sum() < 6:
            return np.full(len(M), np.nan)
        thr = null_mean_corr(sm[v], use_cache=False)
    return trial_cluster_labels(M, medfilt_size=0, null_thr=thr)[0]


def behaviour(beh, trials):
    """Per-trial speed summaries and first stop, from the speed and position series."""
    S, P = beh["S"], beh["P"]
    ts, sv = np.asarray(S.index), np.asarray(S.values, float)
    pv = np.asarray(P.values, float)[np.searchsorted(np.asarray(P.index), ts).clip(0, len(P) - 1)]
    out = []
    for _, t in trials.iterrows():
        m = (ts >= t.start) & (ts < t.end)
        s, p = sv[m], pv[m]
        run = s >= 3.0
        pre = p < PRE_CM
        rz = (p >= RZ[0]) & (p < RZ[1])
        st = np.where((s < STOP_SPEED) & (p >= BLACK_BOX) & (p < TL - BLACK_BOX))[0]
        out.append(
            dict(
                speed=s[run].mean() if run.sum() > 10 else np.nan,
                speed_pre=s[pre].mean() if pre.sum() > 3 else np.nan,
                speed_rz=s[rz].mean() if rz.sum() > 3 else np.nan,
                first_stop=p[st[0]] if len(st) else np.nan,
            )
        )
    return pd.DataFrame(out)
