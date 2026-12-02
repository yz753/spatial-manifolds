"""Measure spike-gamma phase locking by cell identity and anchoring state.
Use spatially separated LFP channels to limit spike-waveform contamination.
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
from scipy.fft import fft, ifft, next_fast_len

from spatial_manifolds.lfp.session import FS, LFP_ROOT, clip_trials, speed_matched, vr_paths
import pynapple as nap

ROOT = str(_paths.REPO_ROOT)
OUT = _configured_file('lfp_gamma_locking_csv', root=_paths.DATA_ROOT)

BANDS = {'slow': (30., 48.), 'fast': (60., 100.)}
RUN_SPEED = 3.0
MIN_SPIKES = 50            # per cell per state; PPC is unbiased but still noisy
MIN_SEP = 2                # channel groups between a cell and its LFP, ~120 um


def ppc(ph):
    """Pairwise phase consistency: unbiased by the number of spikes."""
    n = len(ph)
    if n < 2:
        return np.nan
    r = np.abs(np.sum(np.exp(1j * ph)))
    return float((r * r - n) / (n * (n - 1)))


def band_phase(x, lo, hi):
    """Analytic phase in one band, from a single transform."""
    n = len(x)
    nf = next_fast_len(n)
    X = fft(x, nf)
    freqs = np.fft.fftfreq(nf, 1 / FS)
    Y = np.zeros(nf, complex)
    m = (freqs >= lo) & (freqs <= hi)
    Y[m] = 2.0 * X[m]
    return np.angle(ifft(Y)[:n])


def run_session(mo, dy, state, ident, rng):
    lf = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=LFP_ROOT, mouse=mo, day=dy)
    if not os.path.exists(lf):
        return []
    fh = h5py.File(lf, 'r')
    if 'processing/ecephys/LFP/lfp/data' not in fh:
        fh.close(); return []
    names = [n.decode() for n in
             fh['general/extracellular_ephys/electrodes/channel_name'][:]]
    ch2g = {c: i for i, n in enumerate(names) for c in n.split('_')}
    ana = pd.read_csv(_configured_file('m_mouse_d_day_anatomy_m_mouse_d_day_csv', root=LFP_ROOT, mouse=mo, day=dy))
    ent = {c for c, r in zip(ana.channel_id, ana.brain_region.astype(str))
           if r.startswith('ENTm')}
    ent_groups = sorted({ch2g[c] for c in ent if c in ch2g})
    if len(ent_groups) < 2 * MIN_SEP + 1:
        fh.close(); return []

    bp, cp = vr_paths(mo, dy)
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    trials, _ = clip_trials(beh['trials'].as_dataframe(), clusters)
    ec = clusters.metadata['extremum_channel']
    cells = []
    for c in [int(x) for x in clusters.index]:
        k = (mo, dy, c)
        if k not in ident:
            continue
        g = ch2g.get(str(ec[c]), -1)
        if g in ent_groups:
            cells.append((c, g))
    if not cells:
        fh.close(); return []

    # Compare the cell's own, nearest (>= MIN_SEP) and furthest groups to assess
    # distance dependence. Own-group locking can reflect spike leakage;
    # distant groups may miss local gamma.
    def near(g):
        cand = [h for h in ent_groups if abs(h - g) >= MIN_SEP]
        return min(cand, key=lambda h: abs(h - g)) if cand else -1

    def far(g):
        cand = [h for h in ent_groups if abs(h - g) >= MIN_SEP]
        return max(cand, key=lambda h: abs(h - g)) if cand else -1
    want = sorted(({g for _, g in cells} | {near(g) for _, g in cells}
                   | {far(g) for _, g in cells}) - {-1})
    d = fh['processing/ecephys/LFP/lfp/data']
    nT = d.shape[0]
    blk = (d.chunks[0] if d.chunks else 26041) * 8
    X = np.empty((nT, len(want)), np.float32)
    for i in range(0, nT, blk):
        X[i:i + blk] = d[i:i + blk, :][:, want]
    fh.close()
    col = {g: i for i, g in enumerate(want)}

    t = np.arange(nT) / FS
    S = beh['S']
    spd = np.asarray(S.values)[np.searchsorted(np.asarray(S.index), t)
                               .clip(0, len(S) - 1)]
    run = spd >= RUN_SPEED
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
        return []
    km = speed_matched(np.array([i[1] for i in info]),
                       np.array([i[0] for i in info]), rng)
    masks = {True: np.zeros(nT, bool), False: np.zeros(nT, bool)}
    for i in km:
        masks[info[i][0]] |= info[i][2]

    PH = {}
    for bn, (lo, hi) in BANDS.items():
        for g in want:
            PH[(bn, g)] = band_phase(X[:, col[g]].astype(float), lo, hi)

    rows = []
    for c, g in cells:
        gn, gf = near(g), far(g)
        if gn < 0:
            continue
        sp = np.asarray(clusters[c].index, dtype=float)
        idx = np.round(sp * FS).astype(int)
        idx = idx[(idx >= 0) & (idx < nT)]
        r = dict(mouse=mo, day=dy, cluster_id=c, identity=ident[(mo, dy, c)],
                 group=g, near_group=gn, far_group=gf, n_spikes=len(idx),
                 sep_near=abs(gn - g), sep_far=abs(gf - g))
        ok = True
        for st, tag in ((True, 'a'), (False, 'n')):
            ii = idx[masks[st][idx]]
            r[f'n_{tag}'] = len(ii)
            if len(ii) < MIN_SPIKES:
                ok = False
            for bn in BANDS:
                r[f'ppc_{bn}_{tag}'] = ppc(PH[(bn, gn)][ii])     # the result
                r[f'own_{bn}_{tag}'] = ppc(PH[(bn, g)][ii])      # leak, for scale
                r[f'far_{bn}_{tag}'] = ppc(PH[(bn, gf)][ii])     # decay check
                r[f'phi_{bn}_{tag}'] = float(np.angle(
                    np.mean(np.exp(1j * PH[(bn, gn)][ii])))) if len(ii) else np.nan
        if ok:
            rows.append(r)
    return rows


if __name__ == '__main__':
    T = pd.read_csv(_configured_file('population_state_anchoring_trials_csv', root=_paths.DATA_ROOT))
    U = pd.read_csv(_configured_file('population_state_unit_table_csv', root=_paths.DATA_ROOT))
    ident = {(int(a), int(b), int(c)): d for a, b, c, d in
             U[['mouse', 'day', 'cluster_id', 'identity']].itertuples(index=False)
             if isinstance(d, str)}
    sess = sorted(set(zip(T.mouse.astype(int), T.day.astype(int))))
    out, t0 = [], time.time()
    for mo, dy in sess:
        st = T[(T.mouse == mo) & (T.day == dy)]
        if not len(st):
            continue
        state = dict(zip(st.trial.astype(int), st.frac_anch > 0.5))
        rng = np.random.default_rng(abs(hash((mo, dy))) % 2 ** 32)
        try:
            r = run_session(mo, dy, state, ident, rng)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        out += r
        if r:
            print(f'  M{mo}D{dy}: {len(r)} cells  ({time.time() - t0:.0f}s)',
                  flush=True)
    D = pd.DataFrame(out)
    D.to_csv(OUT, index=False)
    print(f'\nwrote {OUT}: {len(D)} cells, '
          f'{D.groupby(["mouse", "day"]).ngroups if len(D) else 0} sessions')
