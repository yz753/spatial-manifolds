"""Measure amplitude across frequency and theta phase, separately by anchoring state."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import time
import warnings

import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import butter, filtfilt, hilbert

from spatial_manifolds.lfp.session import FS, LFP_ROOT, clip_trials, mec_groups, speed_matched, vr_paths
import pynapple as nap

ROOT = str(_paths.REPO_ROOT)
OUT = _configured_file('lfp_theta_phase_comodulogram_npz', root=_paths.DATA_ROOT)

THETA = (6., 10.)
FREQS = np.arange(20., 121., 2.5)      # band centres
BW = 6.0                               # half-bandwidth, Hz
N_PHASE = 24
MAX_GROUPS = 3                         # spread over depth; see module docstring
MIN_SAMP = int(30 * FS)


def analytic_bands(x, centres, bw):
    """Analytic signal for every band, from ONE forward transform."""
    n = len(x)
    nf = next_fast_len(n)
    X = fft(x, nf)
    freqs = np.fft.fftfreq(nf, 1 / FS)
    out = np.empty((len(centres), n))
    for i, f0 in enumerate(centres):
        Y = np.zeros(nf, complex)
        m = (freqs >= f0 - bw) & (freqs <= f0 + bw)
        Y[m] = 2.0 * X[m]              # keep positive frequencies only, doubled
        out[i] = np.abs(ifft(Y)[:n])
    return out


def run_session(mo, dy, rng):
    lf = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=LFP_ROOT, mouse=mo, day=dy)
    ana = _configured_file('m_mouse_d_day_anatomy_m_mouse_d_day_csv', root=LFP_ROOT, mouse=mo, day=dy)
    if not (os.path.exists(lf) and os.path.exists(ana)):
        return None
    fh = h5py.File(lf, 'r')
    if 'processing/ecephys/LFP/lfp/data' not in fh:
        fh.close(); return None
    names = [n.decode() for n in
             fh['general/extracellular_ephys/electrodes/channel_name'][:]]
    M = mec_groups(mo, dy, names)
    if len(M) < 2:
        fh.close(); return None
    take = M.iloc[np.linspace(0, len(M) - 1, min(MAX_GROUPS, len(M))).astype(int)]
    cols = np.sort(take.g.values)

    bpth, cp = vr_paths(mo, dy)
    beh = nap.load_file(bpth); clusters = nap.load_file(cp)
    trials, _ = clip_trials(beh['trials'].as_dataframe(), clusters)
    T = pd.read_csv(_configured_file('population_state_anchoring_trials_csv', root=_paths.DATA_ROOT))
    st = T[(T.mouse == mo) & (T.day == dy)]
    if not len(st):
        fh.close(); return None
    state = dict(zip(st.trial.astype(int), st.frac_anch > 0.5))

    d = fh['processing/ecephys/LFP/lfp/data']
    nT = d.shape[0]
    blk = (d.chunks[0] if d.chunks else 26041) * 8
    X = np.empty((nT, len(cols)), np.float32)
    for i in range(0, nT, blk):
        X[i:i + blk] = d[i:i + blk, :][:, cols]
    fh.close()

    t = np.arange(nT) / FS
    S = beh['S']
    spd = np.asarray(S.values)[np.searchsorted(np.asarray(S.index), t)
                               .clip(0, len(S) - 1)]
    run = spd >= 3.0

    info = []
    for _, tr in trials.iterrows():
        u = int(tr.number)
        if u not in state:
            continue
        m = (t >= tr.start) & (t <= tr.end) & run
        if m.sum() < FS:
            continue
        info.append((bool(state[u]), float(spd[m].mean()), m))
    if len(info) < 10:
        return None
    km = speed_matched(np.array([i[1] for i in info]),
                       np.array([i[0] for i in info]), rng)
    masks = {True: np.zeros(nT, bool), False: np.zeros(nT, bool)}
    for i in km:
        masks[info[i][0]] |= info[i][2]
    if min(masks[True].sum(), masks[False].sum()) < MIN_SAMP:
        return None

    edges = np.linspace(-np.pi, np.pi, N_PHASE + 1)
    acc = {True: np.zeros((len(FREQS), N_PHASE)),
           False: np.zeros((len(FREQS), N_PHASE))}
    for j in range(X.shape[1]):
        x = X[:, j].astype(float)
        b, a = butter(3, [THETA[0] / (FS / 2), THETA[1] / (FS / 2)], btype='band')
        n = len(x)
        ph = np.angle(hilbert(filtfilt(b, a, x), N=next_fast_len(n))[:n])
        env = analytic_bands(x, FREQS, BW)
        for s_ in (True, False):
            mm = masks[s_]
            idx = np.digitize(ph[mm], edges) - 1
            idx = np.clip(idx, 0, N_PHASE - 1)
            for k in range(N_PHASE):
                sel = idx == k
                if sel.any():
                    acc[s_][:, k] += env[:, mm][:, sel].mean(1)
    # normalise each frequency row so the map shows WHERE, not how much
    out = {}
    for s_, tag in ((True, 'anch'), (False, 'non')):
        A = acc[s_] / X.shape[1]
        out[tag] = A / A.sum(1, keepdims=True)
    return out


if __name__ == '__main__':
    T = pd.read_csv(_configured_file('population_state_anchoring_trials_csv', root=_paths.DATA_ROOT))
    sess = sorted(set(zip(T.mouse.astype(int), T.day.astype(int))))
    A, N, keys, t0 = [], [], [], time.time()
    for mo, dy in sess:
        rng = np.random.default_rng(abs(hash((mo, dy))) % 2 ** 32)
        try:
            r = run_session(mo, dy, rng)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if r is None:
            continue
        A.append(r['anch']); N.append(r['non']); keys.append((mo, dy))
        print(f'  M{mo}D{dy}  ({time.time()-t0:.0f}s)', flush=True)
    if A:
        np.savez_compressed(OUT, anch=np.array(A), non=np.array(N),
                            freqs=FREQS, n_phase=N_PHASE,
                            sessions=np.array(keys))
        print(f'\nwrote {OUT}: {len(A)} sessions')
