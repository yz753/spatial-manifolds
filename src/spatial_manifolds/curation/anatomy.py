"""Reusable curation anatomy methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os, numpy as np, pandas as pd
from spatial_manifolds.curation import boundaries as BU
from scipy.ndimage import uniform_filter1d

PS = _configured_file('population_state', root=_paths.DATA_ROOT)
GAP_UM = 300.0
BAND = (6.0, 60.0)
EDGE_BAND = (10.0, 44.0)
BB_SUBBANDS = ((40.0, 80.0), (80.0, 150.0), (150.0, 300.0))
ONSET_FRAC = 0.3
MIN_MEC_UM = 500.0
EDGE_PROM = 0.4
ARTEFACT_Z = 1.5
_EDGE_NORM = None
from functools import lru_cache


@lru_cache(maxsize=1)
def _tables():
    """Load anatomy inputs only when an anatomy calculation needs them."""
    CX = pd.read_csv(_configured_file('cell_classifications_v2_csv_3', root=_paths.DATA_ROOT))
    if "brain_region_atlas" in CX:
        CX["brain_region"] = CX.brain_region_atlas
    CUR = CX[CX.cell_class_of1.isin(["GC", "NGS", "NS"])].dropna(subset=["coord_SCs_y", "coord_SCs_x"])
    DC = pd.read_csv(_configured_file('device_contact_id_annotations_csv_2', root=_paths.DATA_ROOT))
    SH = DC.groupby(["mouse", "shank_id"]).coord_SCs_x.mean().abs()
    return dict(CX=CX, CUR=CUR, DC=DC, SH=SH)


def __getattr__(name):
    if name in {"CX", "CUR", "DC", "SH"}:
        return _tables()[name]
    raise AttributeError(name)


def shank_of(mo, ml):
    SH = _tables()["SH"]
    return int(np.argmin([abs(SH[(mo, k)] - abs(ml)) for k in range(4)]))


def cell_column(cc):
    """Column for each curated cell: 0 grid, 1 non-grid spatial, 2 non-spatial, 3 putative interneuron."""
    _U = pd.read_csv(_configured_file('unit_table_csv', root=PS))
    INT = set(
        zip(
            _U[_U.identity == "putative interneuron"].mouse,
            _U[_U.identity == "putative interneuron"].day,
            _U[_U.identity == "putative interneuron"].cluster_id,
        )
    )
    base = cc.cell_class_of1.map({"GC": 0, "NGS": 1, "NS": 2}).values
    isint = np.array([(int(a), int(b), int(c)) in INT for a, b, c in zip(cc.mouse, cc.day, cc.cluster_id)])
    return np.where(isint, 3, base)


_RATE = {}


def vr_rates(mo, dy):
    """VR firing rate (Hz) of every cluster, from the cluster file's metadata."""
    if (mo, dy) not in _RATE:
        import pynapple as nap

        p = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_srt_kilosort4_clusters_npz', root=_paths.NWB_ROOT, mouse=mo, day=dy)
        m = nap.load_file(p).metadata
        _RATE[(mo, dy)] = dict(zip(m.index.astype(int), m.firing_rate.astype(float)))
    return _RATE[(mo, dy)]


def rate_size(rates, s_min=1.5, s_max=34.0, r_max=100.0):
    """Marker area linear in firing rate up to r_max Hz: cortical cells (mostly
    < 20 Hz) stay small, and the fast cells below cortex -- cerebellar, with
    a tail to 60-80 Hz -- stand out."""
    r = np.clip(np.asarray(rates, float), 0, r_max)
    return s_min + r / r_max * (s_max - s_min)


def load_spectra(mo, dy):
    cf = _configured_file('bu_outd_spectra_m_mouse_d_day_npz', BU_OUTD=BU.OUTD, mouse=mo, day=dy)
    if os.path.exists(cf):
        z = np.load(cf, allow_pickle=True)
        return pd.DataFrame(z["C"]), z["f"], z["LP"]
    if not os.path.exists(_configured_file('bu_lfp_m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', BU_LFP=BU.LFP, mouse=mo, day=dy)):
        return None
    C, f, LP = BU.spectra(mo, dy)
    np.savez_compressed(cf, C=C.to_records(index=False), f=f, LP=LP)
    return C, f, LP


def clean_channels(Z):
    """Replace channels whose spectrum departs from their neighbours' median."""
    Z = Z.copy()
    n = len(Z)
    for i in range(n):
        nb = [j for j in range(max(0, i - 2), min(n, i + 3)) if j != i]
        if len(nb) >= 2 and np.abs(Z[i] - np.median(Z[nb], 0)).mean() > ARTEFACT_Z:
            Z[i] = np.mean(Z[[j for j in (i - 1, i + 1) if 0 <= j < n]], 0)
    return Z


def edge_profile(C, f, LP):
    Z = (LP - LP.mean(0)) / LP.std(0)
    o = np.argsort(C.dv.values)
    Z = clean_channels(Z[o])
    return C.dv.values[o], np.clip(Z[:, (f >= EDGE_BAND[0]) & (f <= EDGE_BAND[1])], 0, None).mean(1)


def edge_norm():
    global _EDGE_NORM
    if _EDGE_NORM is None:
        v = []
        for mo, dy in single_shank_sessions():
            got = load_spectra(mo, dy)
            if got:
                v.append(edge_profile(*got)[1])
        _EDGE_NORM = float(np.percentile(np.concatenate(v), 99))
    return _EDGE_NORM


def session_rule(mo, dy):
    CUR = _tables()["CUR"]
    got = load_spectra(mo, dy)
    if got is None:
        return None
    C, f, LP = got
    Z = (LP - LP.mean(0)) / LP.std(0)
    o = np.argsort(C.dv.values)
    dv = C.dv.values[o]
    Z = Z[o]
    prof = uniform_filter1d(Z[:, (f >= BAND[0]) & (f <= BAND[1])].mean(1), 3)
    d = np.sort(CUR[(CUR.mouse == mo) & (CUR.day == dy)].coord_SCs_y.values)
    top = d.min()
    b = np.nan
    for i in range(len(prof) - 2):
        if dv[i] > top and (prof[i : i + 3] > 0).all():
            b = (dv[i - 1] + dv[i]) / 2 if i > 0 else dv[i]
            break
    b660 = b

    def exits(b):
        gap_exit = d.max()
        for i in range(1, len(d)):
            if d[i] - d[i - 1] >= GAP_UM and d[i - 1] > b + 150:
                gap_exit = d[i - 1]
                break
        ev, ep = edge_profile(C, f, LP)
        es = uniform_filter1d(ep / edge_norm(), 3)
        below = ev > b + 100
        prom, edge = np.nan, np.nan
        if below.any():
            i = np.flatnonzero(below)[np.argmax(es[below])]
            above = es[(ev > ev[i] - 500) & (ev < ev[i] - 250)]
            prom = es[i] - (above.min() if len(above) else 0.0)
            edge = ev[i]
        return (edge if prom >= EDGE_PROM else d.max()), gap_exit, edge, prom

    exit_, gap_exit, edge, prom = exits(b660)
    # the MEC block: channels where any part of 40-300 Hz is above the shank
    # average, so the ~60 Hz component that tops the broadband block is part of it
    Zc = clean_channels(Z)
    P = np.array([uniform_filter1d(Zc[:, (f >= lo) & (f <= hi)].mean(1), 3) for lo, hi in BB_SUBBANDS])
    act, pw = P.max(0), P.mean(0)
    runs, cur = [], []
    for i in np.flatnonzero((dv > top) & (dv <= exit_ + 60)):
        if act[i] > 0:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    # MEC/PARA below the boundary is at least MIN_MEC_UM thick, so a run that
    # starts closer than that to the exit cannot mark a VIS crossing
    runs = [r_ for r_ in runs if exit_ - dv[r_[0]] >= MIN_MEC_UM]
    if runs:
        best = max(runs, key=lambda r_: np.clip(pw[r_], 0, None).sum())
        j = best[0]
        # up to the component's onset: ONSET_FRAC of the way from the visual
        # cortex level above to the block's peak
        vis = np.flatnonzero((dv >= top) & (dv < dv[best[0]]))
        if len(vis):
            thr = np.median(act[vis]) + ONSET_FRAC * (act[best].max() - np.median(act[vis]))
            while j > 0 and dv[j - 1] >= top and act[j - 1] > thr:
                j -= 1
        b = (dv[j - 1] + dv[j]) / 2 if j > 0 else dv[j]
    else:
        b = top  # no VIS crossing: the whole shank in cortex is MEC/PARA
    exit_, gap_exit, edge, prom = exits(b)
    cb = int((d > exit_ + 30).sum())
    return dict(
        mouse=mo,
        day=dy,
        shank=shank_of(mo, np.median(CUR[(CUR.mouse == mo) & (CUR.day == dy)].coord_SCs_x)),
        top=top,
        boundary=b,
        exit=exit_,
        n_cerebellum=cb,
        deepest=d.max(),
        gap_exit=gap_exit,
        edge_peak=edge,
        edge_prominence=prom,
        boundary_6_60=b660,
    )


def atlas_region(a):
    a = str(a)
    if a.startswith("VIS"):
        return "VIS"
    if a.startswith(("ENTm", "PAR", "PRE", "POST")):
        return "MEC/PARA"
    return "other"


def single_shank_sessions():
    CUR = _tables()["CUR"]
    c = CUR.assign(ml=CUR.coord_SCs_x.abs())
    span = c.groupby(["mouse", "day"]).ml.agg(lambda v: v.max() - v.min())
    return sorted(span[span < 100].index)
