"""Measure gamma coherence and spectra across anatomical groups on the same probe.
Shared reference and volume conduction prevent interpreting coherence as inter-region
communication; the previous regional conclusions were withdrawn.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import time
import warnings

import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
from scipy.signal import coherence, welch

from spatial_manifolds.lfp.session import FS, LFP_ROOT, clip_trials, speed_matched, vr_paths
import pynapple as nap

ROOT = str(_paths.REPO_ROOT)
OUT_C = _configured_file('lfp_cross_region_gamma_csv', root=_paths.DATA_ROOT)
OUT_S = _configured_file('lfp_region_spectra_csv', root=_paths.DATA_ROOT)
SLOW = (30., 48.); FAST = (60., 100.)
MIN_RUN_S = 1.0
MIN_SAMP = int(20 * FS)
NPERSEG = 512


def family(b):
    b = str(b)
    if b.startswith('ENTm'):
        return 'MEC'
    if b.startswith('VIS'):
        return 'VIS'
    if b == 'PAR':
        return 'PAR'
    if b in ('SIM', 'FL', 'PFL', 'AN', 'PRM', 'COPY'):
        return 'CERE'
    if b.startswith('HPF') or b in ('dhc', 'or'):
        return 'HPF'
    return None


def band(f, C, lo, hi):
    m = (f >= lo) & (f <= hi)
    return float(np.nanmean(C[m]))


def run_session(mo, dy, rng):
    lf = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=LFP_ROOT, mouse=mo, day=dy)
    ana = _configured_file('m_mouse_d_day_anatomy_m_mouse_d_day_csv', root=LFP_ROOT, mouse=mo, day=dy)
    if not (os.path.exists(lf) and os.path.exists(ana)):
        return None, None
    A = pd.read_csv(ana)
    A['fam'] = A.brain_region.map(family)
    A = A.dropna(subset=['fam'])
    if 'MEC' not in set(A.fam) or len(set(A.fam)) < 2:
        return None, None
    fh = h5py.File(lf, 'r')
    if 'processing/ecephys/LFP/lfp/data' not in fh:
        fh.close(); return None, None
    names = [n.decode() for n in
             fh['general/extracellular_ephys/electrodes/channel_name'][:]]
    # a channel_name is an underscore-joined group; assign it the family its
    # constituent channels mostly belong to
    reg = dict(zip(A.channel_id.astype(str), A.fam))
    fam_of = {}
    for i, n in enumerate(names):
        fs_ = [reg.get(c) for c in n.split('_') if reg.get(c)]
        if fs_:
            s = pd.Series(fs_)
            if s.value_counts().iloc[0] > len(n.split('_')) / 2:
                fam_of[i] = s.mode().iloc[0]
    fams = sorted(set(fam_of.values()))
    if 'MEC' not in fams or len(fams) < 2:
        fh.close(); return None, None

    T = pd.read_csv(_configured_file('population_state_anchoring_trials_csv', root=_paths.DATA_ROOT))
    st = T[(T.mouse == mo) & (T.day == dy)]
    if not len(st):
        fh.close(); return None, None
    state = dict(zip(st.trial.astype(int), st.frac_anch > 0.5))

    bp, cp = vr_paths(mo, dy)
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    trials, orig = clip_trials(beh['trials'].as_dataframe(), clusters)

    d = fh['processing/ecephys/LFP/lfp/data']
    lfp_t = np.arange(d.shape[0]) / FS
    S = beh['S']
    spd = np.asarray(S.values)[np.searchsorted(np.asarray(S.index), lfp_t)
                               .clip(0, len(S) - 1)]
    run = spd >= 3.0
    cols = sorted(fam_of)
    # Read full-width HDF5 chunks, then select channels in memory to avoid
    # repeated decompression for each column.
    nT = d.shape[0]
    blk = (d.chunks[0] if d.chunks else 26041) * 8
    D = np.empty((nT, len(cols)), np.float32)
    ca = np.array(cols)
    for i in range(0, nT, blk):
        D[i:i + blk] = d[i:i + blk, :][:, ca]
    fh.close()
    col_fam = np.array([fam_of[c] for c in cols])
    # one representative trace per family: the mean across its groups
    X = {f_: D[:, col_fam == f_].mean(1) for f_ in fams}

    # speed-matched trials
    tinfo = []
    for _, tr in trials.iterrows():
        u = int(tr.number)
        if u not in state:
            continue
        m = (lfp_t >= tr.start) & (lfp_t <= tr.end) & run
        if m.sum() < MIN_RUN_S * FS:
            continue
        tinfo.append((u, bool(state[u]), float(spd[m].mean()), m))
    if len(tinfo) < 10:
        return None, None
    km = speed_matched(np.array([t[2] for t in tinfo]),
                       np.array([t[1] for t in tinfo]), rng)
    sel = [tinfo[i] for i in km]
    masks = {True: np.zeros(len(lfp_t), bool), False: np.zeros(len(lfp_t), bool)}
    for u, s_, sp_, m in sel:
        masks[s_] |= m
    if min(masks[True].sum(), masks[False].sum()) < MIN_SAMP:
        return None, None
    n = min(masks[True].sum(), masks[False].sum())

    crow, srow = [], []
    for s_, tag in ((True, 'anch'), (False, 'non')):
        idx = np.where(masks[s_])[0][:n]
        for f_ in fams:
            fr, P = welch(X[f_][idx], FS, nperseg=NPERSEG)
            w = np.log10(P * fr + 1e-20)
            keep = (fr >= 2) & (fr <= 140)
            z = (w[keep] - w[keep].mean()) / w[keep].std()
            for ff, zz in zip(fr[keep], z):
                srow.append(dict(mouse=mo, day=dy, state=tag, region=f_,
                                 freq=float(ff), z=float(zz)))
        for i, a in enumerate(fams):
            for b in fams[i + 1:]:
                fr, C = coherence(X[a][idx], X[b][idx], FS, nperseg=NPERSEG)
                # Shared reference and volume conduction can inflate ordinary coherence.
                # Imaginary coherence drops zero lag but does not establish communication.
                from scipy.signal import csd
                _, Pxy = csd(X[a][idx], X[b][idx], FS, nperseg=NPERSEG)
                _, Pxx = welch(X[a][idx], FS, nperseg=NPERSEG)
                _, Pyy = welch(X[b][idx], FS, nperseg=NPERSEG)
                icoh = np.abs(np.imag(Pxy / np.sqrt(Pxx * Pyy)))
                crow.append(dict(mouse=mo, day=dy, state=tag, pair=f'{a}-{b}',
                                 slow=band(fr, C, *SLOW),
                                 fast=band(fr, C, *FAST),
                                 islow=band(fr, icoh, *SLOW),
                                 ifast=band(fr, icoh, *FAST),
                                 n_samp=int(n)))
    return pd.DataFrame(crow), pd.DataFrame(srow)


if __name__ == '__main__':
    T = pd.read_csv(_configured_file('population_state_anchoring_trials_csv', root=_paths.DATA_ROOT))
    sess = sorted(set(zip(T.mouse.astype(int), T.day.astype(int))))
    C, S, t0 = [], [], time.time()
    for mo, dy in sess:
        rng = np.random.default_rng(abs(hash((mo, dy))) % 2 ** 32)
        try:
            c, s = run_session(mo, dy, rng)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if c is None:
            continue
        C.append(c); S.append(s)
        print(f'  M{mo}D{dy}: {sorted(set(c.pair))} ({time.time()-t0:.0f}s)',
              flush=True)
    if C:
        pd.concat(C, ignore_index=True).to_csv(OUT_C, index=False)
        pd.concat(S, ignore_index=True).to_csv(OUT_S, index=False)
        print(f'\nwrote {OUT_C} and {OUT_S}')
