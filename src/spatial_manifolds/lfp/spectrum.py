"""Reusable lfp spectrum methods; study execution lives in scripts/."""


import numpy as np
from scipy.signal import butter
from spatial_manifolds.lfp.session import FS

N_PHASE_BINS = 18
GAMMA = [("slow_gamma", 30.0, 48.0), ("fast_gamma", 60.0, 100.0)]


def _bp(lo, hi):
    return butter(3, [lo / (FS / 2), hi / (FS / 2)], btype="band")


def tort_mi(phase, amp, n_bins=N_PHASE_BINS):
    """Tort modulation index: KL divergence of the amplitude-by-phase
    distribution from uniform, normalised to [0, 1].

    The stored theta phase runs 0..2*pi, not -pi..pi, so it is wrapped here
    rather than assumed: binning 0..2*pi data against -pi..pi edges leaves half
    the bins empty, the bin-coverage guard below fires, and every MI comes back
    NaN -- which is exactly what happened first time round.
    """
    phase = (np.asarray(phase) + np.pi) % (2 * np.pi) - np.pi
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    m = np.bincount(idx, weights=amp, minlength=n_bins)
    c = np.bincount(idx, minlength=n_bins)
    ok = c > 0
    if ok.sum() < n_bins:
        return np.nan
    m = m[ok] / c[ok]
    if m.sum() <= 0:
        return np.nan
    P = m / m.sum()
    H = -np.sum(P * np.log(P + 1e-12))
    return float((np.log(len(P)) - H) / np.log(len(P)))
