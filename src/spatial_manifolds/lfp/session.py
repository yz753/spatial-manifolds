"""Reusable lfp session methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import numpy as np, pandas as pd
from spatial_manifolds.data.session import clip_trials, vr_paths
import os as _os

_SD = str(_paths.LFP_ROOT)
LFP_ROOT = str(_paths.LFP_ROOT)

if _os.path.isdir(_SD):
    LFP_ROOT = _SD
OUT = str(_paths.DATA_ROOT) + _configured_file('lfp')
FS = 1000.0
ML_BOUND = 3400.0  # um; matches the cell-level medial/lateral split


def mec_groups(mo, dy, names):
    A = pd.read_csv(_configured_file('m_mouse_d_day_anatomy_m_mouse_d_day_csv', root=LFP_ROOT, mouse=mo, day=dy))
    reg = dict(zip(A.channel_id, A.brain_region.astype(str)))
    dep = dict(zip(A.channel_id, A.coord_SCs_y))
    mlx = dict(zip(A.channel_id, A.coord_SCs_x.abs()))  # stored negative
    rows = []
    for i, n in enumerate(names):
        chs = n.split("_")
        rs = [reg.get(c, "?") for c in chs]
        ent = sum(r.startswith("ENTm") for r in rs)
        if ent <= len(chs) / 2:
            continue
        lay = pd.Series([r for r in rs if r.startswith("ENTm")]).mode().iloc[0]
        ml = float(np.nanmean([mlx.get(c, np.nan) for c in chs]))
        rows.append(
            dict(
                g=i,
                layer=lay,
                dv=float(np.nanmean([dep.get(c, np.nan) for c in chs])),
                ml=ml,
                ml_side="medial" if ml < ML_BOUND else "lateral",
            )
        )
    return pd.DataFrame(rows).sort_values("dv")


def speed_matched(tr_speed, tr_state, rng, n_q=10):
    """Trial indices whose speed distribution is equal between the two states."""
    keep = []
    qs = np.quantile(tr_speed, np.linspace(0, 1, n_q + 1))
    qs[0] -= 1
    qs[-1] += 1
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (tr_speed > lo) & (tr_speed <= hi)
        a = np.where(m & tr_state)[0]
        b = np.where(m & ~tr_state)[0]
        n = min(len(a), len(b))
        if n:
            keep += list(rng.choice(a, n, replace=False))
            keep += list(rng.choice(b, n, replace=False))
    # dtype matters: an empty list gives a float64 array, and using it to index
    # raises "arrays used as indices must be of integer type". Single-state
    # sessions hit this constantly under the gated classifier -- 20 of 62
    # sessions are entirely one state -- where before the gate every session
    # looked mixed because 2-means always split.
    return np.array(sorted(keep), dtype=int)
