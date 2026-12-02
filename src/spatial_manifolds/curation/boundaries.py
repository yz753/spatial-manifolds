"""Reusable curation boundaries methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import h5py, numpy as np, pandas as pd
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import pynapple as nap

LFP = str(_paths.LFP_ROOT)
SRC = str(_paths.NWB_ROOT)
OUTD = str(_paths.DATA_ROOT) + _configured_file('lfp_boundary')
FS = 1000.0
WFEAT = [
    ("amplitude", lambda m: np.log10(m.amplitude_median.abs())),
    ("peak-to-trough (ms)", lambda m: m.peak_to_trough_duration * 1e3),
    ("trough half-width (ms)", lambda m: m.trough_half_width * 1e3),
    ("repolarisation slope", lambda m: np.log10(m.repolarization_slope.abs())),
    ("recovery slope", lambda m: np.log10(m.recovery_slope.abs())),
    ("SNR", lambda m: np.log10(m.snr)),
    ("firing rate", lambda m: np.log10(m.firing_rate.clip(lower=0.01))),
]


def region(a):
    a = str(a)
    return "MEC" if a.startswith("ENTm") else "VIS" if a.startswith("VIS") else "other"


def split2(d, F, min_n=3):
    """Best contiguous two-segment split of rows of F ordered by depth d."""
    o = np.argsort(d)
    d, F = d[o], F[o]
    best = (np.inf, None)
    for i in range(min_n, len(d) - min_n + 1):
        if d[i] == d[i - 1]:
            continue
        sse = ((F[:i] - F[:i].mean(0)) ** 2).sum() + ((F[i:] - F[i:].mean(0)) ** 2).sum()
        if sse < best[0]:
            best = (sse, (d[i - 1] + d[i]) / 2)
    return best[1]


def spectra(mo, dy):
    f = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=LFP, mouse=mo, day=dy)
    A = pd.read_csv(_configured_file('m_mouse_d_day_anatomy_m_mouse_d_day_csv', root=LFP, mouse=mo, day=dy)).set_index("channel_id")
    beh = nap.load_file(_configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=SRC, mouse=mo, day=dy))
    with h5py.File(f, "r") as h:
        names = [n.decode() for n in h["general/extracellular_ephys/electrodes/channel_name"][:]]
        dset = h["processing/ecephys/LFP/lfp/data"]
        n_t = dset.shape[0]
        t = np.arange(n_t) / FS
        spd = np.interp(t, np.asarray(beh["S"].index), np.asarray(beh["S"].values))
        L = 2000
        st = [i for i in range(0, n_t - L, L) if (spd[i : i + L] >= 3).mean() > 0.9]
        st = list(np.array(st)[np.linspace(0, len(st) - 1, min(len(st), 300)).astype(int)])
        X = np.concatenate([dset[s : s + L, :] for s in st]).astype(np.float32)
    rows = []
    for j, nm in enumerate(names):
        chs = [c for c in nm.split("_") if c in A.index]
        if chs:
            a = A.loc[chs]
            rows.append(
                dict(
                    j=j,
                    dv=a.coord_SCs_y.mean(),
                    shank=a.device_contact_id.str.extract(r"s(\d+)e")[0].astype(int).mode()[0],
                    region=a.brain_region.map(region).mode()[0],
                )
            )
    C = pd.DataFrame(rows)
    sh = C[C.region != "other"].groupby("shank").size().idxmax()
    C = C[C.shank == sh].sort_values("dv").reset_index(drop=True)
    f_, P = welch(X[:, C.j.values], fs=FS, nperseg=2000, axis=0)
    keep = (f_ >= 1) & (f_ <= 300) & ~((f_ > 47) & (f_ < 53)) & ~((f_ > 97) & (f_ < 103))
    return C, f_[keep], np.log10(P[keep].T)


def session(mo, dy):
    C, f, LP = spectra(mo, dy)
    Z = (LP - LP.mean(0)) / LP.std(0)
    pcs = PCA(3, random_state=0).fit_transform(Z)
    C["k2"] = KMeans(2, n_init=20, random_state=0).fit_predict(pcs)
    C["k3"] = KMeans(3, n_init=20, random_state=0).fit_predict(pcs)
    C[["pc1", "pc2", "pc3"]] = pcs
    lfp_split = split2(C.dv.values, pcs)
    vis, mec = C.dv[C.region == "VIS"], C.dv[C.region == "MEC"]
    border_lfp = (vis.max() + mec.min()) / 2
    # waveforms
    m = nap.load_file(_configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_srt_kilosort4_clusters_npz', root=SRC, mouse=mo, day=dy)).metadata
    m = m[m.bombcell_label.astype(str) != "noise"].copy()
    m["region"] = m.brain_region.map(region)
    m["dv"] = m.coord_SCs_y
    W = pd.DataFrame({k: fn(m) for k, fn in WFEAT}, index=m.index)
    ok = W.notna().all(1) & np.isfinite(W).all(1) & m.dv.notna()
    W, m = W[ok], m[ok]
    Wz = ((W - W.mean()) / W.std()).values
    wf_split = split2(m.dv.values, Wz, min_n=15)
    vv, mm = m.dv[m.region == "VIS"], m.dv[m.region == "MEC"]
    border_wf = (vv.max() + mm.min()) / 2
    os.makedirs(OUTD, exist_ok=True)
    np.savez_compressed(
        _configured_file('outd_unsup_m_mouse_d_day_npz', OUTD=OUTD, mouse=mo, day=dy),
        f=f,
        LP=LP,
        chan=C.to_records(index=False),
        wf=W.values,
        wf_names=np.array([k for k, _ in WFEAT]),
        wf_dv=m.dv.values,
        wf_region=m.region.values.astype(str),
        wf_label=m.bombcell_label.values.astype(str),
        lfp_split=lfp_split,
        wf_split=wf_split,
        border_lfp=border_lfp,
        border_wf=border_wf,
    )
    return C, lfp_split, border_lfp, m, W, wf_split, border_wf
