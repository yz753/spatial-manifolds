"""Fit per-cell Poisson models of speed, position and anchoring state, including speed-state
interactions, and compare population speed decoding across states.
"""

from spatial_manifolds.common.config import file_path as _configured_file


import os, time, warnings
import numpy as np, pandas as pd
from spatial_manifolds.lfp.speed_deltapr2 import BIN, MINBIN, OUT, binned_full, common_support, matched_bins
from spatial_manifolds.lfp.speed_glm import N_HARM, decode_resid, design, fit_cell

warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))

MIN_SPK = 100          # spikes per state before a cell is fitted

def run_session(mo, dy, state, rng):
    got = binned_full(mo, dy, state)
    if got is None:
        return None, None
    Y, spd, pos, anch, ids = got
    if anch.sum() < MINBIN or (~anch).sum() < MINBIN:
        return None, None
    cs = common_support(spd, anch)
    if cs.sum() < 2 * MINBIN:
        return None, None
    Yc, sc, pc, ac = Y[cs], spd[cs], pos[cs], anch[cs]
    s10 = (sc - sc.mean()) / 10.
    Xp, X0 = design(pc, s10, ac), design(pc, s10, ac, with_pos=False)
    rows = []
    for i, c in enumerate(ids):
        y = Yc[:, i]
        if y[ac].sum() < MIN_SPK or y[~ac].sum() < MIN_SPK:
            continue
        fp, f0 = fit_cell(y, Xp), fit_cell(y, X0)
        if fp is None or f0 is None:
            continue
        rows.append(dict(mouse=mo, day=dy, cluster=int(c),
                         b_n=fp[0], b_int=fp[1], se_n=fp[2], se_int=fp[3],
                         b_n_nopos=f0[0], b_int_nopos=f0[1], se_int_nopos=f0[3],
                         rate_a=float(y[ac].mean() / BIN), rate_n=float(y[~ac].mean() / BIN),
                         n_a=int(ac.sum()), n_n=int((~ac).sum())))
    ia, iN = matched_bins(spd, anch, rng)
    k = min(len(ia), len(iN))
    ra, sda = decode_resid(Y, spd, pos, ia)
    rn, sdn = decode_resid(Y, spd, pos, iN)
    sess = dict(mouse=mo, day=dy, n_cells=len(ids), n_matched=int(k),
                dec_r_a=ra, dec_r_n=rn, sres_sd_a=sda, sres_sd_n=sdn,
                speed_sd_a=float(spd[anch].std()), speed_sd_n=float(spd[~anch].std()),
                lo=float(spd[cs].min()), hi=float(spd[cs].max()))
    return pd.DataFrame(rows), pd.DataFrame([sess])

if __name__ == '__main__':
    T = pd.read_csv(_configured_file('theta_frequency_csv', root=OUT))
    sess = sorted(set(zip(T.mouse, T.day)))
    cells, sessions, t0 = [], [], time.time()
    for k, (mo, dy) in enumerate(sess, 1):
        st = T[(T.mouse == mo) & (T.day == dy)]
        state = dict(zip(st.trial.astype(int), st.anch.astype(bool)))
        rng = np.random.default_rng(abs(hash((int(mo), int(dy)))) % 2 ** 32)
        try:
            C, S = run_session(int(mo), int(dy), state, rng)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True)
            raise  # Unexpected failures must not silently change the cohort.
        if C is None:
            print(f'  - M{mo}D{dy}: skipped', flush=True)
            continue
        cells.append(C); sessions.append(S)
        print(f'[{k}/{len(sess)}] M{mo}D{dy}: {len(C)} cells, {time.time() - t0:.0f}s', flush=True)
    sfx = '' if N_HARM == 4 else f'_h{N_HARM}'
    pd.concat(cells, ignore_index=True).to_csv(_configured_file('speed_state_glm_cells_sfx_csv', root=OUT, sfx=sfx), index=False)
    pd.concat(sessions, ignore_index=True).to_csv(_configured_file('speed_state_glm_sessions_sfx_csv', root=OUT, sfx=sfx), index=False)
    print('wrote speed_state_glm_cells.csv and speed_state_glm_sessions.csv')
