"""Calculate open-field theta indices from firing-rate power spectra.
Contrasts 6-10 Hz power with adjacent bands, separately for OF1 and OF2.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch

warnings.filterwarnings('ignore')
import pynapple as nap
from spatial_manifolds.curation.paper_units import curate

ROOT = str(_paths.REPO_ROOT)
SRC = str(_paths.NWB_ROOT)
OUT = _configured_file('population_state_of_theta_index_csv', root=_paths.DATA_ROOT)
RATE_BIN = 0.002        # s, 500 Hz
SMOOTH_SD = 0.005       # s, Gaussian on the rate
NPERSEG = 2048          # Welch segment, ~4.1 s, resolves 0.24 Hz
THETA = (6.0, 10.0)
FLANKS = ((3.0, 5.0), (11.0, 13.0))
MIN_SPIKES = 200
MIN_DUR = 120.0         # s of recording, or Welch has too few segments


def theta_index(t):
    """T = (theta - flanks) / (theta + flanks) on the rate's Welch spectrum."""
    t = np.asarray(t, float)
    t0, t1 = t.min(), t.max()
    if t1 - t0 < MIN_DUR:
        return np.nan, np.nan
    edges = np.arange(t0, t1 + RATE_BIN, RATE_BIN)
    r = np.histogram(t, bins=edges)[0] / RATE_BIN
    r = gaussian_filter1d(r.astype(float), SMOOTH_SD / RATE_BIN)
    f, P = welch(r, fs=1.0 / RATE_BIN, nperseg=min(NPERSEG, len(r)),
                 noverlap=min(NPERSEG, len(r)) // 2)
    th = (f >= THETA[0]) & (f <= THETA[1])
    fl = np.zeros_like(th)
    for lo, hi in FLANKS:
        fl |= (f >= lo) & (f <= hi)
    if not th.any() or not fl.any():
        return np.nan, np.nan
    q, b = float(P[th].mean()), float(P[fl].mean())
    if q + b <= 0:
        return np.nan, np.nan
    return (q - b) / (q + b), float(f[th][np.argmax(P[th])])


def session(mo, dy, of):
    cp = (_configured_file('_d_day_session_sub_m_mouse_ses_d_day_typ_session_srt_kilosort4_clusters_npz', root=SRC, mouse=mo, day=dy, session=of))
    if not os.path.exists(cp):
        return []
    cur = curate(nap.load_file(cp), mo, dy)
    rows = []
    for c in [int(x) for x in cur.index]:
        t = np.asarray(cur[c].index, dtype=float)
        if len(t) < MIN_SPIKES:
            continue
        ti, fpk = theta_index(t)
        rows.append(dict(mouse=mo, day=dy, cluster_id=c, of=of,
                         n_spikes=len(t), theta_index=ti, theta_peak_hz=fpk))
    return rows


if __name__ == '__main__':
    import glob
    # parse from the path components, not by splitting on '/D' -- the source
    # root is .../Downloads/..., which contains one
    sess = sorted({(int(_p.split(os.sep)[-3][1:]),
                    int(_p.split(os.sep)[-2][1:]))
                   for _p in glob.glob(_configured_file("m_d_of", root=SRC))})
    out, t0 = [], time.time()
    for k, (mo, dy) in enumerate(sess, 1):
        for of in ('OF1', 'OF2'):
            r = session(mo, dy, of)
            out += r
            if r:
                print(f'[{k}/{len(sess)}] M{mo}D{dy} {of}: {len(r)} cells '
                      f'({time.time() - t0:.0f}s)', flush=True)
    D = pd.DataFrame(out)
    D.to_csv(OUT, index=False)
    print(f'\nwrote {OUT}: {len(D)} rows')
    if len(D):
        print(D.groupby('of').theta_index.describe()[['count', '50%', 'max']])
