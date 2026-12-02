"""Original v2 cell metrics, seeded shuffle nulls and classification criteria."""

from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths

import os, glob, re, json

import numpy as np

import pandas as pd

import pynapple as nap


from scipy.signal import fftconvolve

from scipy import ndimage

from spatial_manifolds.grid.scores import GridScorer

SOURCE_PATH = str(_paths.NWB_ROOT) + "/"

OUT_CSV = str(_paths.DATA_ROOT) + _configured_file("cell_classifications_v2_csv")

CACHE_DIR = str(_paths.DATA_ROOT) + _configured_file("classification_v2_cache")

NB = 40  # bins per side

BOUNDS = (0.0, 100.0, 0.0, 100.0)  # cm

SMOOTH_SIGMA = 1.5  # bins

BOX_WIDTH_M = 1.0  # arena side in metres, for the border score

TRAVEL_LAG = 0.0  # <<< v2: no spatial shift

N_SHUFFLES = 100  # per cell

MIN_SHIFT = 20.0  # s, minimum circular shift for shuffles

PERCENTILE = 95  # null percentile a real score must beat

MIN_SPIKES = 10  # below this a cell gets no null (can't shift an empty train)

MIN_SPIKES_CLASSIFY = 500  # below this a cell is not classified at all (-> 'LOW')

CURATION_LABELS = {"good", "mua"}  # bombcell labels carried forward; 'noise'/'non_soma' dropped

REQUIRED_SUMMARY_COLS = ["bombcell_label", "n_spikes", "grid_sig", "si_sig", "n_shuffles"] + [
    "coord_SCs_x",
    "coord_SCs_y",
    "coord_SCs_z",
    "coord_CCFs_x",
    "coord_CCFs_y",
    "coord_CCFs_z",
    "coord_probe_x",
    "coord_probe_y",
    "brain_region",
]

SESSIONS = ["OF1", "OF2"]

COL = {"GC": "#c04744", "NGS": "#3171ae", "NS": "#999999"}


def session_dir(mouse, day, session):
    return _configured_file(
        "m_int_mouse_d_int_day_session",
        root=SOURCE_PATH,
        int_mouse=int(mouse),
        int_day=int(day),
        session=session,
    )


def session_files(mouse, day, session):
    d = session_dir(mouse, day, session)
    stem = f"sub-M{int(mouse)}_ses-D{int(day)}_typ-{session}"
    return d + stem + _configured_file("beh_nwb"), d + stem + _configured_file("srt_kilosort4_clusters_npz")


def available_sessions():
    out = []
    for d in sorted(glob.glob(SOURCE_PATH + "M*/D*")):
        m = re.search(_configured_file("m_d_d_d"), d)
        if m:
            out.append((int(m.group(1)), int(m.group(2))))
    return sorted(set(out))


_starts = [0.2] * 10

_ends = np.linspace(0.4, 1.0, num=10)

GRID_SCORER = GridScorer(
    NB,
    ((BOUNDS[0], BOUNDS[1]), (BOUNDS[2], BOUNDS[3])),
    list(zip(_starts, _ends.tolist())),
)


def gaussian_filter_nan(arr, sigma):
    """Gaussian smoothing that ignores NaNs (unvisited bins) rather than
    spreading them. Smooths values and a validity mask, then divides."""
    v = np.nan_to_num(arr, nan=0.0)
    w = np.isfinite(arr).astype(float)
    vs = ndimage.gaussian_filter(v, sigma=sigma, mode="nearest")
    ws = ndimage.gaussian_filter(w, sigma=sigma, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = vs / ws
    out[ws < 1e-8] = np.nan
    return out


def compute_rate_maps(tsgroup, beh):
    """-> (cluster_ids, maps[n_cells, NB, NB]) smoothed, moving periods only."""
    pos = np.stack([beh["P_x"], beh["P_y"]], axis=1)
    tc, _ = nap.compute_2d_tuning_curves(tsgroup, pos, nb_bins=NB, minmax=BOUNDS, ep=beh["moving"])
    ids = list(tc.keys())
    maps = np.stack([np.asarray(tc[i], float) for i in ids], axis=0)
    maps = np.stack([gaussian_filter_nan(m, SMOOTH_SIGMA) for m in maps], axis=0)
    return ids, maps


def occupancy_prob(beh):
    """Occupancy probability per bin, moving periods only."""
    ep = beh["moving"]
    px = beh["P_x"].restrict(ep).values
    py = beh["P_y"].restrict(ep).values
    H, _, _ = np.histogram2d(px, py, bins=NB, range=[[BOUNDS[0], BOUNDS[1]], [BOUNDS[2], BOUNDS[3]]])
    return H / H.sum() if H.sum() > 0 else H


def skaggs_spatial_information(rmap, occ):
    """Skaggs SI in bits/spike. Non-negative by construction (see markdown)."""
    m = np.isfinite(rmap) & (occ > 0)
    if not m.any():
        return np.nan
    p = occ[m]
    p = p / p.sum()
    lam = np.clip(rmap[m], 0, None)
    lbar = float(np.sum(p * lam))
    if lbar <= 0:
        return 0.0
    r = lam / lbar
    nz = r > 0
    return float(np.sum(p[nz] * r[nz] * np.log2(r[nz])))


def sac_fft(rmap, min_overlap=3):
    """2-D spatial autocorrelogram via FFT. Numerically equivalent to
    GridScorer.calculate_sac (verified to 1.8e-13 on grid scores) but ~150x
    faster, and guards low-overlap / zero-variance bins instead of emitting inf."""
    a = np.nan_to_num(np.asarray(rmap, float))
    ones = np.ones_like(a)
    f = lambda b, x: fftconvolve(x, np.rot90(b, 2), mode="full")
    s1s2 = f(a, a)
    s1 = f(a, ones)
    s2 = f(ones, a)
    s1sq = f(a**2, ones)
    s2sq = f(ones, a**2)
    n = np.maximum(f(ones, ones), 1e-12)
    nsq = n**2
    v1 = np.maximum(s1sq / n - (s1**2) / nsq, 0.0)
    v2 = np.maximum(s2sq / n - (s2**2) / nsq, 0.0)
    denom = np.sqrt(v1 * v2)
    cov = s1s2 / n - (s1 * s2) / nsq
    out = np.zeros_like(cov)
    ok = (denom > 1e-12) & (np.round(f(ones, ones)) >= min_overlap)
    out[ok] = cov[ok] / denom[ok]
    return np.clip(out, -1.0, 1.0)


def grid_score_from_map(rmap, return_sac=False):
    """Max gridness over the annulus sweep (RNN GridScorer definition)."""
    sac = sac_fft(rmap)
    rot = GRID_SCORER.rotated_sacs(sac, GRID_SCORER._corr_angles)
    s60 = [GRID_SCORER.get_grid_scores_for_mask(sac, rot, m)[0] for m, _ in GRID_SCORER._masks]
    g = float(np.max(s60))
    return (g, sac) if return_sac else g


def border_score(rmap, res=NB, box_width=BOX_WIDTH_M):
    """(cM - dm)/(cM + dm). Reimplementation of grid.scores.border_score with its
    `mask = masks[0]` loop bug removed, so every field is considered."""
    rm = np.nan_to_num(np.asarray(rmap, float))
    if not np.isfinite(rm).any() or rm.max() <= 0:
        return np.nan
    pix_area = 100**2 * box_width**2 / res**2
    comps, ncomps = ndimage.label(rm > rm.max() * 0.3)
    masks = [(comps == i) for i in range(1, ncomps + 1) if (comps == i).sum() * pix_area > 200]
    if not masks:
        return np.nan
    cm_max = max(
        max(m[0].mean(), m[-1].mean(), m[:, 0].mean(), m[:, -1].mean()) for m in masks
    )  # <- every field, not masks[0]
    x, y = np.mgrid[:res, :res] + 1
    dweight = np.minimum(np.minimum(x, res + 1 - x), np.minimum(y, res + 1 - y)) * (box_width / res)
    dms = []
    for m in masks:
        field = rm[m]
        if field.sum() <= 0:
            continue
        dms.append(float((field / field.sum() * dweight[m]).sum()))
    if not dms:
        return np.nan
    dm = np.nanmean(dms) / (box_width / 2)
    return float((cm_max - dm) / (cm_max + dm)) if (cm_max + dm) > 0 else np.nan


def hd_mean_vector_length(tsgroup, beh, nbins=20):
    """Circular mean resultant length of the HD tuning curve, per cell."""
    tcs = nap.compute_1d_tuning_curves(
        tsgroup, beh["H"], nb_bins=nbins, minmax=(-np.pi, np.pi), ep=beh["moving"]
    )
    th = tcs.index.values
    out = {}
    for cid in tcs.columns:
        r = np.nan_to_num(tcs[cid].values, nan=0.0)
        s = r.sum()
        out[cid] = float(np.abs(np.sum(r * np.exp(1j * th))) / s) if s > 0 else np.nan
    return out


ANATOMY_COLS = [
    "coord_SCs_x",
    "coord_SCs_y",
    "coord_SCs_z",
    "coord_CCFs_x",
    "coord_CCFs_y",
    "coord_CCFs_z",
    "coord_probe_x",
    "coord_probe_y",
    "brain_region",
]


def load_cluster_metadata(clusters):
    """Per-cluster anatomy and curation, straight from the clusters .npz metadata.

    clark2025 ships anatomy with every session -- CCF coordinates, the reconstructed
    probe/slice coordinates used for the mediolateral split, the probe-plane position,
    and the registered brain region -- so the datasheet does not need to join against
    an external brain-locations table. `bombcell_label` is carried here too, and agrees
    exactly with the per-session curation JSON (666/666, 429/429, 308/308 clusters in
    the sessions checked), so this is the single source for both. It is also the more
    robust source: some sessions were summarised before the JSON loader existed."""
    md = clusters.metadata
    out = {}
    for col in ANATOMY_COLS + ["bombcell_label"]:
        out[col] = md[col] if col in md.columns else pd.Series(index=md.index, dtype=object)
    return pd.DataFrame(out)


def load_bombcell_labels(mouse, day, session):
    """cluster_id -> bombcell label ('good'/'mua'/'noise'/'non_soma') for a session."""
    d = session_dir(mouse, day, session)
    stem = f"sub-M{int(mouse)}_ses-D{int(day)}_typ-{session}"
    f = d + stem + _configured_file("srt_kilosort4_bombcell_curation_json")
    if not os.path.exists(f):
        return {}
    j = json.load(open(f))
    out = {}
    for e in j.get("manual_labels", []):
        lab = e.get("labels", {}).get("bombcell_label", [None])
        out[int(e["unit_id"])] = lab[0] if lab else None
    return out


def _seed_for(mouse, day, session, cluster_id, j):
    """Stable per-(cell, shuffle-index) seed — Python's hash() is salted per
    process, so it is deliberately not used here."""
    s_idx = SESSIONS.index(session) if session in SESSIONS else 0
    return (int(mouse) * 7_000_003 + int(day) * 90_001 + s_idx * 1_009 + int(cluster_id) * 31 + int(j)) % (
        2**31 - 1
    )


def _null_paths(mouse, day, session):
    stem = _configured_file("m_mouse_d_day_session", root=CACHE_DIR, mouse=mouse, day=day, session=session)
    return stem + _configured_file("nulls_npz"), stem + ".parquet"


def _make_shuffles(spikes, mouse, day, session, cluster_id, j_from, j_to):
    """Shuffles j_from..j_to-1 for one cell, each from its own fixed seed."""
    out = []
    for j in range(j_from, j_to):
        np.random.seed(_seed_for(mouse, day, session, cluster_id, j))
        out.append(nap.shift_timestamps(spikes, min_shift=MIN_SHIFT))
    return out


def compute_session(mouse, day, session, n_shuffles=N_SHUFFLES, force=False):
    """Scores + nulls for one (mouse, day, session).

    Extends the cached null pool up to `n_shuffles` rather than recomputing it;
    already-computed shuffles are reused exactly.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    null_p, summ_p = _null_paths(mouse, day, session)

    beh_p, clu_p = session_files(mouse, day, session)
    if not (os.path.exists(beh_p) and os.path.exists(clu_p)):
        return pd.DataFrame()

    cached_ids, grid_null, si_null = None, None, None
    if os.path.exists(null_p) and not force:
        z = np.load(null_p, allow_pickle=True)
        cached_ids = list(z["cluster_ids"])
        grid_null, si_null = z["grid_null"], z["si_null"]
        have = grid_null.shape[1] if grid_null.ndim == 2 else 0
        if have >= n_shuffles and os.path.exists(summ_p):
            _cached = pd.read_parquet(summ_p)
            # Only trust the cached summary if it carries every column the current
            # schema defines. A session can be at the full shuffle count yet be missing
            # `bombcell_label` or the anatomy columns, and a missing label reads
            # downstream as "not in CURATION_LABELS" -- silently dropping the session.
            # If the schema is stale, fall through and rebuild: the cached nulls are
            # reused, so this costs a rate-map pass, not a reshuffle.
            if set(REQUIRED_SUMMARY_COLS).issubset(_cached.columns):
                return _cached  # nothing to add
    have = 0 if grid_null is None else grid_null.shape[1]

    beh = nap.load_file(beh_p)
    clusters = nap.load_file(clu_p)
    ids, maps = compute_rate_maps(clusters, beh)
    occ = occupancy_prob(beh)
    hd = hd_mean_vector_length(clusters, beh)
    cmeta = load_cluster_metadata(clusters)
    labels = cmeta["bombcell_label"].to_dict()

    # Only cells that survive curation AND the spike floor can ever be classified,
    # so only those get a null -- shuffling the rest is wasted work (~half the cells).
    needs_null = [
        (labels.get(cid) in CURATION_LABELS) and (len(clusters[cid]) >= MIN_SPIKES_CLASSIFY) for cid in ids
    ]

    if cached_ids is not None and list(cached_ids) != list(ids):
        have, grid_null, si_null = 0, None, None  # cluster set changed -> restart

    n_new = max(0, n_shuffles - have)
    g_new = np.full((len(ids), n_new), np.nan)
    s_new = np.full((len(ids), n_new), np.nan)

    rows = []
    for i, cid in enumerate(ids):
        rm = maps[i]
        n_spk = len(clusters[cid])
        # A cluster with (almost) no spikes has no time support to shift, and no
        # meaningful rate map either -- leave its null as NaN so it can never be
        # called significant, rather than crashing an unattended sweep.
        if n_new and needs_null[i] and n_spk >= MIN_SPIKES:
            try:
                shuf = nap.TsGroup(
                    _make_shuffles(clusters[cid], mouse, day, session, cid, have, have + n_new)
                )
                _, smaps = compute_rate_maps(shuf, beh)
                g_new[i] = [grid_score_from_map(m) for m in smaps]
                s_new[i] = [skaggs_spatial_information(m, occ) for m in smaps]
            except Exception as exc:
                if os.environ.get("SPATIAL_STRICT") == "1":
                    raise
                print(
                    f"    ! shuffles failed for M{mouse} D{day} {session} "
                    f"cluster {cid} ({type(exc).__name__}) -- null left NaN",
                    flush=True,
                )
        _anat = (
            {c: cmeta.at[cid, c] for c in ANATOMY_COLS}
            if cid in cmeta.index
            else {c: np.nan for c in ANATOMY_COLS}
        )
        rows.append(
            dict(
                mouse=mouse,
                day=day,
                session=session,
                cluster_id=cid,
                n_spikes=n_spk,
                bombcell_label=labels.get(cid),
                **_anat,
                grid_score=grid_score_from_map(rm),
                spatial_information=skaggs_spatial_information(rm, occ),
                border_score=border_score(rm),
                hd_mean_vector_length=hd.get(cid, np.nan),
                peak_rate=float(np.nanmax(rm)),
                mean_rate=float(np.nanmean(rm)),
            )
        )

    grid_null = g_new if grid_null is None else np.hstack([grid_null, g_new])
    si_null = s_new if si_null is None else np.hstack([si_null, s_new])
    np.savez_compressed(
        null_p + ".tmp.npz", cluster_ids=np.asarray(ids), grid_null=grid_null, si_null=si_null
    )

    os.replace(null_p + ".tmp.npz", null_p)
    out = pd.DataFrame(rows)
    out["n_shuffles"] = grid_null.shape[1]
    out["n_shuffles_effective"] = np.sum(~np.isnan(grid_null), axis=1)
    out["grid_score_null_pct"] = np.nanpercentile(grid_null, PERCENTILE, axis=1)
    out["si_null_pct"] = np.nanpercentile(si_null, PERCENTILE, axis=1)
    out["grid_sig"] = out["grid_score"] > out["grid_score_null_pct"]
    out["si_sig"] = out["spatial_information"] > out["si_null_pct"]
    out.to_parquet(summ_p + ".tmp")
    os.replace(summ_p + ".tmp", summ_p)
    return out


def classify(df):
    """GC / NGS / NS, with cells below the spike floor held out as 'LOW'."""
    n_spk = df["n_spikes"] if "n_spikes" in df.columns else pd.Series(np.inf, index=df.index)
    bc = df["bombcell_label"] if "bombcell_label" in df.columns else pd.Series("good", index=df.index)
    lab = np.where(
        ~bc.isin(CURATION_LABELS),
        "EXCL",
        np.where(
            n_spk < MIN_SPIKES_CLASSIFY,
            "LOW",
            np.where(df["grid_sig"] & df["si_sig"], "GC", np.where(df["si_sig"], "NGS", "NS")),
        ),
    )
    return pd.Series(lab, index=df.index)
