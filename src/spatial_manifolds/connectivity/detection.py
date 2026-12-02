"""Reusable connectivity detection methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import numpy as np
import pandas as pd
import pynapple as nap
from scipy.stats import norm as sp_norm, poisson as sp_poisson
from spatial_manifolds.connectivity.cross_correlograms import _CCH_inner
from spatial_manifolds.curation.paper_units import curate

SRC = str(_paths.NWB_ROOT) + "/"
BIN_S, MAX_LAG_S = 0.001, 0.050
SIGMA_MS, HOLLOW_FRAC = 5.0, 0.60
CAUSAL = (0.0007, 0.0047)  # English et al. monosynaptic window
MIN_SPIKES = 2000  # per cell
MIN_CCG = 1000  # summed counts in the pair's CCG
ALPHA_PEAK = 3e-4  # before correction across causal bins
ALPHA_REJECT = 0.01  # before correction across the bins examined
MAX_WIDTH_S = 0.003
JITTER_MS = 10  # null: destroys timing finer than this


def hollow_gaussian(lags_s):
    """Stark & Abeles predictor: a Gaussian with its centre zeroed out."""
    lags_ms = lags_s * 1000.0
    centre = len(lags_ms) // 2
    half = int(round(sp_norm.ppf((1 + HOLLOW_FRAC) / 2) * SIGMA_MS))
    g = np.exp(-0.5 * (lags_ms / SIGMA_MS) ** 2)
    g[centre - half : centre + half + 1] = 0.0
    return g / g.sum()


def poisson_p(obs, exp):
    """Upper-tail Poisson with the continuity correction used throughout."""
    return 1 - sp_poisson.cdf(obs - 1, exp) - 0.5 * sp_poisson.pmf(obs, exp)


def poisson_p_low(obs, exp):
    """Lower tail, for inhibitory connections.

    An inhibitory cell suppresses its target, so its signature in the CCG is a
    short-latency TROUGH, not a peak. Testing only the upper tail -- which every
    published implementation of this method does, because it was written for
    excitatory connections -- makes inhibitory connections undetectable in
    principle. Since putative interneurons are 9% of the recorded population
    here and the question is whether they participate in a local network, that
    is not a limitation the analysis can carry.
    """
    return sp_poisson.cdf(obs - 1, exp) + 0.5 * sp_poisson.pmf(obs, exp)


def session_ccgs(mouse, day, jitter=False, rng=None):
    """All-to-all CCGs in spike counts, plus the hollow-Gaussian predictor."""
    stem = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr', root=SRC, mouse=mouse, day=day)
    cp = _configured_file('stem_srt_kilosort4_clusters_npz', stem=stem)
    if not os.path.exists(cp):
        return None
    clusters = curate(nap.load_file(cp), mouse, day)
    ids = [int(c) for c in clusters.index]
    if len(ids) < 5:
        return None
    spikes, keep = [], []
    for c in ids:
        t = np.asarray(clusters[c].t, dtype=np.float64)
        if len(t) < MIN_SPIKES:
            continue
        if jitter:
            t = np.sort(t + rng.uniform(-JITTER_MS / 1000, JITTER_MS / 1000, len(t)))
        spikes.append(np.ascontiguousarray(t))
        keep.append(c)
    n = len(keep)
    if n < 5:
        return None
    half = int(np.floor(MAX_LAG_S / BIN_S))
    edges = np.linspace(-half * BIN_S, half * BIN_S, 2 * half + 2)
    lags = 0.5 * (edges[:-1] + edges[1:])
    g = hollow_gaussian(lags)
    raw = np.zeros((n, n, len(lags)), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i != j:
                raw[i, j] = _CCH_inner(spikes[i], spikes[j], edges, MAX_LAG_S)
    base = np.stack([[np.convolve(raw[i, j], g, mode="same") for j in range(n)] for i in range(n)]).astype(
        np.float32
    )
    # this convolution does not take account when reaching to the left/right end of CCG,
    # the code treats the ouside non-existant vals as 0, which decreases calculated baseline/background val
    # this will affect downstream classification: Reject the pair if any negative-lag bin has a sufficiently significant excess.
    # an alternative approach:
    # padding = len(g) // 2
    # base = np.stack([
    #     [
    #         np.convolve(
    #             np.pad(raw[i, j], padding, mode="reflect"),
    #             g,
    #             mode="valid",
    #         )
    #         for j in range(n)
    #     ]
    #     for i in range(n)
    # ]).astype(np.float32)

    meta = clusters.metadata.loc[keep] if hasattr(clusters, "metadata") else None
    return dict(
        raw=raw,
        base=base,
        lags=lags,
        ids=np.array(keep),
        n_spikes=np.array([len(s) for s in spikes]),
        meta=meta,
    )


def detect(S, corrected=True, kind="exc"):
    """Ordered pairs passing the criteria. Returns a DataFrame, one row per hit.

    `kind='exc'` looks for a short-latency peak (excitatory), `kind='inh'` for a
    trough (inhibitory). The two are mirror images: the same causal window, the
    same width and zero-lag rules, the same Sidak-corrected rejection of
    anticausal structure, with the Poisson test taken on the opposite tail and
    the extremum taken as a minimum rather than a maximum.

    `corrected=False` reproduces the original uncorrected rejection rules, so
    the two can be compared on identical CCGs.
    """
    inh = kind == "inh"
    ptail = poisson_p_low if inh else poisson_p
    raw, base, lags = S["raw"], S["base"], S["lags"]
    n, L = raw.shape[0], len(lags)
    causal = np.where((lags >= CAUSAL[0]) & (lags <= CAUSAL[1]))[0]
    antic = np.where(lags < 0)[0]
    zero_i = int(np.argmin(np.abs(lags)))
    # Sidak, over the bins each rule actually examines
    a_peak = 1 - (1 - ALPHA_PEAK) ** (1 / len(causal)) if corrected else ALPHA_PEAK
    a_rej = 1 - (1 - ALPHA_REJECT) ** (1 / len(antic)) if corrected else ALPHA_REJECT
    sd_k = sp_norm.ppf(1 - (1 - (1 - ALPHA_REJECT) ** (1 / L)) if corrected else 1 - 0.006)
    rows = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r, b = raw[i, j].astype(float), base[i, j].astype(float)
            if r.sum() < MIN_CCG:
                continue
            corr = r - b
            sgn = -1.0 if inh else 1.0
            k = causal[np.argmax(sgn * corr[causal])]
            p_peak = ptail(r[k], b[k])
            if p_peak >= a_peak:
                continue
            sd = np.std(corr)
            # width: contiguous bins beyond half the extremum or 2 SD, p < 0.01
            wide = [k]
            for step in (-1, 1):
                m = k + step
                while (
                    0 <= m < L
                    and (sgn * corr[m] > sgn * corr[k] / 2 or sgn * corr[m] > 2 * sd)
                    and ptail(r[m], b[m]) < ALPHA_REJECT
                ):
                    wide.append(m)
                    m += step
            if len(wide) * BIN_S > MAX_WIDTH_S or zero_i in wide:
                continue
            nonpeak = np.setdiff1d(np.arange(L), wide)
            if np.any(sgn * corr[nonpeak] > sd_k * sd):
                continue
            if np.any(ptail(r[antic], b[antic]) < a_rej):
                continue
            rows.append(
                dict(
                    pre=int(S["ids"][i]),
                    post=int(S["ids"][j]),
                    i=i,
                    j=j,
                    lag_ms=lags[k] * 1000,
                    z=(r[k] - b[k]) / max(sd, 1e-9),
                    p=p_peak,
                    width_ms=len(wide),
                    n_pre=int(S["n_spikes"][i]),
                    n_post=int(S["n_spikes"][j]),
                    kind=kind,
                    ccg_sum=float(r.sum()),
                )
            )
    return pd.DataFrame(rows)


def n_tested(S):
    r = S["raw"].sum(axis=2)
    np.fill_diagonal(r, 0)
    return int((r >= MIN_CCG).sum())
