"""Reusable lfp gamma_decoding methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.data.session import classification_table
from spatial_manifolds.common import paths as _paths
import os
import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import spearmanr
from spatial_manifolds.lfp.session import FS, LFP_ROOT, clip_trials, mec_groups, vr_paths
import pynapple as nap  # noqa
from spatial_manifolds.decoding.decoder import (
    DT,
    EPS,
    MIN_CELL,
    MIN_SPD,
    MIN_TR,
    NP,
    PBIN,
    circ_err_cm,
    clip_trials,
    tuning,
    vr_paths,
)

GAMMA = [("fast", 60, 100), ("slow", 30, 48)]
MIN_BINS = 150


def _bp(lo, hi):
    return butter(3, [lo / (FS / 2), hi / (FS / 2)], btype="band")


def session(mouse, day):
    """Per 200 ms bin: time, true and decoded position, speed, state."""
    CLS = classification_table()
    bp, cp = vr_paths(mouse, day)
    beh = nap.load_file(bp)
    clusters = nap.load_file(cp)
    trials_all = beh["trials"].as_dataframe()
    trials, orig = clip_trials(trials_all, clusters)
    if len(trials) < 2 * MIN_TR:
        return None
    cls = CLS[(CLS.mouse == mouse) & (CLS.day == day)]
    ids = [int(c) for c in cls[cls.cell_class_of1.isin(["GC", "NGS"])].cluster_id if int(c) in clusters.index]
    if len(ids) < MIN_CELL:
        return None
    T = pd.read_csv(_configured_file('population_state_anchoring_trials_csv', root=_paths.DATA_ROOT))
    stx = T[(T.mouse == mouse) & (T.day == day)]
    if not len(stx):
        return None
    anch = dict(zip(stx.trial.astype(int), stx.pc1 > 0))

    t0, t1 = float(trials.start.min()), float(trials.end.max())
    edges = np.arange(t0, t1, DT)
    ctr = edges[:-1] + DT / 2
    P, S, TNs = beh["P"], beh["S"], beh["trial_number"]

    def at(tsd):
        i = np.searchsorted(np.asarray(tsd.index), ctr).clip(0, len(tsd) - 1)
        return np.asarray(tsd.values)[i]

    pos, spd, trn = at(P), at(S), at(TNs).astype(int)
    remap = {int(o): int(n) for o, n in zip(orig, trials.number)}
    tr_new = np.array([remap.get(t, -1) for t in trn])
    ok = (spd >= MIN_SPD) & (tr_new > 0) & np.isfinite(pos)
    pbin = np.floor(pos / PBIN).astype(int) % NP
    counts = np.zeros((len(ctr), len(ids)))
    for j, c in enumerate(ids):
        counts[:, j] = np.histogram(np.asarray(clusters[c].index), bins=edges)[0]
    st = np.array([anch.get(int(t), np.nan) for t in tr_new], dtype=float)
    keep = ok & np.isfinite(st)
    return dict(
        t=ctr[keep],
        pbin=pbin[keep],
        spd=spd[keep],
        counts=counts[keep],
        state=st[keep].astype(bool),
        trial=tr_new[keep],
    )


def gamma_env(mouse, day, t):
    """Band envelopes on the MEC channels, averaged into the decoder's bins."""
    lf = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=LFP_ROOT, mouse=mouse, day=day)
    if not os.path.exists(lf):
        return None
    with h5py.File(lf, "r") as f_:
        nm = [n.decode() for n in f_["general/extracellular_ephys/electrodes/channel_name"][:]]
        Mg = mec_groups(mouse, day, nm)
        if Mg is None or not len(Mg):
            return None
        rc = np.sort(Mg.g.values)
        D = f_["processing/ecephys/LFP/lfp/data"][:, rc].astype(np.float32)
    tt = np.arange(D.shape[0]) / FS
    out = {}
    for nmb, lo, hi in GAMMA:
        b, a = _bp(lo, hi)
        e = np.abs(hilbert(filtfilt(b, a, D, axis=0), axis=0)).mean(1)
        idx = np.searchsorted(tt, t - DT / 2)
        w = int(DT * FS)
        out[nmb] = np.array([e[i : i + w].mean() if i + w <= len(e) else np.nan for i in idx])
    return out


def partial_r(y, x, spd, pbin):
    """Spearman of y against x once speed and position are removed from both."""
    ph = 2 * np.pi * pbin / NP
    Z = np.c_[
        spd,
        np.sin(ph),
        np.cos(ph),
        np.sin(2 * ph),
        np.cos(2 * ph),
        np.eye(10)[(pbin / NP * 10).astype(int).clip(0, 9)],
    ]
    Z = np.c_[np.ones(len(Z)), Z]
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    m = np.isfinite(y) & np.isfinite(x)
    if m.sum() < MIN_BINS:
        return np.nan, np.nan
    return spearmanr(res(y[m]), res(x[m]))
