"""Reusable lfp phase_locking methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import h5py, numpy as np
import pynapple as nap
from scipy.stats import wilcoxon
from spatial_manifolds.lfp.session import LFP_ROOT, FS, vr_paths, clip_trials
from spatial_manifolds.data.session import clip_trials, vr_paths

OUT = str(_paths.DATA_ROOT) + _configured_file('lfp')
RUN_SPEED = 3.0
MINSPK = 300  # per state, after matching
NDRAW = 20


def mrl(ph):
    return float(np.abs(np.mean(np.exp(1j * ph))))


def matched_mrl(pa, pn, rng, ndraw=NDRAW):
    """MRL for each state at equal spike count, averaged over draws."""
    n = min(len(pa), len(pn))
    if n < MINSPK:
        return np.nan, np.nan, 0
    va = np.mean([mrl(rng.choice(pa, n, replace=False)) for _ in range(ndraw)])
    vn = np.mean([mrl(rng.choice(pn, n, replace=False)) for _ in range(ndraw)])
    return va, vn, n


def speed_match(sa, sn, rng, nq=10):
    """Indices into each state's spikes with matched speed distributions."""
    q = np.quantile(np.r_[sa, sn], np.linspace(0, 1, nq + 1))
    q[0] -= 1
    q[-1] += 1
    ka, kn = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        ia = np.where((sa >= lo) & (sa < hi))[0]
        iN = np.where((sn >= lo) & (sn < hi))[0]
        k = min(len(ia), len(iN))
        if k:
            ka.append(rng.choice(ia, k, replace=False))
            kn.append(rng.choice(iN, k, replace=False))
    if not ka:
        return np.array([], int), np.array([], int)
    return np.concatenate(ka), np.concatenate(kn)


def one_cell(mo, dy, state, cl, rng):
    """The matched spike phases of a single cluster, for plotting."""
    lf = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=LFP_ROOT, mouse=mo, day=dy)
    f = h5py.File(lf, "r")
    names = [n.decode() for n in f["general/extracellular_ephys/electrodes/channel_name"][:]]
    ch2g = {c: i for i, n in enumerate(names) for c in n.split("_")}
    bp, cp = vr_paths(mo, dy)
    beh = nap.load_file(bp)
    clusters = nap.load_file(cp)
    trials, orig = clip_trials(beh["trials"].as_dataframe(), clusters)
    g = ch2g[str(clusters.metadata["extremum_channel"][cl])]
    PH = f["processing/ecephys/Processed/theta/data"][:, g].astype(np.float32)
    f.close()
    n = len(PH)
    t = np.arange(n) / FS
    S = beh["S"]
    spd = np.asarray(S.values)[np.searchsorted(np.asarray(S.index), t).clip(0, len(S) - 1)]
    starts, ends = trials.start.values.astype(float), trials.end.values.astype(float)
    nums = trials.number.values.astype(int)
    k = np.searchsorted(starts, t) - 1
    inside = (k >= 0) & (k < len(starts))
    k = k.clip(0, len(starts) - 1)
    inside &= t <= ends[k]
    lab = np.where(inside, [state.get(int(u), np.nan) for u in nums[k]], np.nan)
    ok = (spd >= RUN_SPEED) & np.isfinite(lab)
    i = np.round(np.asarray(clusters[cl].index, dtype=float) * FS).astype(int)
    i = i[(i >= 0) & (i < n)]
    i = i[ok[i]]
    ph, sv, stt = PH[i].astype(float), spd[i], lab[i] > 0.5
    ia, iN = speed_match(sv[stt], sv[~stt], rng)
    pa, pn = ph[stt][ia], ph[~stt][iN]
    m = min(len(pa), len(pn))  # equal counts, as in the batch
    return rng.choice(pa, m, replace=False), rng.choice(pn, m, replace=False)
