"""Diagnose pupil-centroid artifacts: remove transient spikes and correct sustained steps
when the pupil radius remains stable.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import numpy as np, pandas as pd

SPIKE_R  = 0.8      # transient jump, in units of median pupil radius
STEP_R   = 1.0      # single-frame jump that must also shift the baseline
STEP_WIN = 2.0      # seconds each side over which the new baseline must hold
PAD_S    = 0.5      # seconds blanked either side of a detected step


def head_movement(cx, cy, rad, fps=30.0):
    """Returns (bad, cx_corr, cy_corr, n_spike, n_step)."""
    cx = np.asarray(cx, float).copy(); cy = np.asarray(cy, float).copy()
    rad = np.asarray(rad, float)
    n = len(cx)
    r_med = np.nanmedian(rad)
    if not np.isfinite(r_med) or r_med <= 0:
        return np.ones(n, bool), cx, cy, 0, 0
    t_spike, t_step = SPIKE_R * r_med, STEP_R * r_med
    w = max(3, int(STEP_WIN * fps))
    pad = max(1, int(PAD_S * fps))

    d = np.r_[0.0, np.hypot(np.diff(cx), np.diff(cy))]
    jump = np.where(d > t_step)[0]          # candidate discontinuities

    def med(a, lo, hi):
        s = a[max(0, lo):min(n, hi)]
        return np.nanmedian(s) if np.isfinite(s).sum() >= 3 else np.nan

    bad = np.zeros(n, bool)
    ox = np.zeros(n); oy = np.zeros(n)
    n_step = 0
    last = -10 ** 9
    for i in jump:
        if i - last < w:                    # at most one event per window
            continue
        px, py = med(cx, i - w, i), med(cy, i - w, i)
        qx, qy = med(cx, i + 1, i + 1 + w), med(cy, i + 1, i + 1 + w)
        pr, qr = med(rad, i - w, i), med(rad, i + 1, i + 1 + w)
        if not all(np.isfinite(v) for v in (px, py, qx, qy, pr, qr)):
            continue
        if np.hypot(qx - px, qy - py) > t_step and abs(qr - pr) / r_med < 0.15:
            ox[i + 1:] += qx - px
            oy[i + 1:] += qy - py
            bad[max(0, i - pad):min(n, i + pad + 1)] = True
            n_step += 1
            last = i

    cxc, cyc = cx - ox, cy - oy

    # transient spikes, judged on the CORRECTED trace so a step is not re-counted
    base_x = pd.Series(cxc).rolling(w, center=True, min_periods=w // 3).median().values
    base_y = pd.Series(cyc).rolling(w, center=True, min_periods=w // 3).median().values
    spike = np.hypot(cxc - base_x, cyc - base_y) > t_spike
    bad |= spike
    return bad, cxc, cyc, int(spike.sum()), n_step


if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    import pynapple as nap
    LM = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']
    hdr = ('session', 'r_med', 'spike%', 'steps', 'bad%', 'x rng', 'corrected')
    print(f'{hdr[0]:9s} {hdr[1]:>6s} {hdr[2]:>7s} {hdr[3]:>6s} {hdr[4]:>6s}'
          f' {hdr[5]:>7s} {hdr[6]:>10s}')
    for mo, dy in ((20,14),(21,20),(22,35),(25,16),(26,18),(27,17),(28,16),(29,23),(20,23)):
        beh = nap.load_file(_configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=_paths.NWB_ROOT, mouse=mo, day=dy))
        X = np.array([np.asarray(beh[f'eye_{k}_x'].values, float) for k in LM])
        Y = np.array([np.asarray(beh[f'eye_{k}_y'].values, float) for k in LM])
        lik = np.nanmean([np.asarray(beh[f'eye_{k}_likelihood'].values) for k in LM], axis=0)
        cx, cy = X.mean(0), Y.mean(0)
        rad = np.hypot(X - cx, Y - cy).mean(0)
        cx[lik <= .5] = np.nan; cy[lik <= .5] = np.nan; rad[lik <= .5] = np.nan
        bad, ccx, ccy, nsp, nst = head_movement(cx, cy, rad)
        f = lambda a: np.nanpercentile(a, 97.5) - np.nanpercentile(a, 2.5)
        print(f'M{mo}D{dy:<5d} {np.nanmedian(rad):6.2f} {100*nsp/len(cx):7.2f} {nst:6d} '
              f'{100*bad.mean():6.2f} {f(cx):7.2f} {f(ccx):10.2f}')
