"""Reusable anchoring simulation methods; study execution lives in scripts/."""


import numpy as np

TRACK_CM, BS_CM = 200.0, 2.0
X = np.arange(BS_CM / 2, TRACK_CM, BS_CM)  # bin centres, 100 bins
N_BINS = len(X)
SPACING = np.array([42.0, 59.0, 83.0, 116.0])  # module spacings (cm), ratio ~1.4
N_UNITS = 500
DWELL = BS_CM / 30.0  # s per bin at 30 cm/s
JITTER_CM = 2.5  # anchored trials: field jitter

_r = np.random.default_rng(7)
MODULE = _r.integers(0, len(SPACING), N_UNITS)
PERIOD = SPACING[MODULE] * _r.uniform(1.0, 1.4, N_UNITS)
PHASE0 = _r.uniform(0, 1, N_UNITS) * PERIOD
PEAK = np.exp(_r.normal(np.log(10.0), 0.5, N_UNITS))  # Hz
FIELD_AMP = np.exp(_r.normal(0, 0.35, (N_UNITS, 12)))  # per-field amplitude


def rate(u, shift):
    """Cell u's expected rate (Hz) along the track with its fields moved by shift cm."""
    sig = 0.11 * PERIOD[u]
    k = np.arange(-2, 10)
    c = PHASE0[u] + shift + k * PERIOD[u]
    f = (FIELD_AMP[u][:, None] * np.exp(-((X[None, :] - c[:, None]) ** 2) / (2 * sig**2))).sum(0)
    return 0.3 + 0.03 * PEAK[u] + PEAK[u] * f


def simulate(units, states, rng):
    """Trial x position rate maps for the given cells over one session.

    states: per trial, 1 anchored, 0 non-anchored. Non-anchored trials re-draw each
    module's offset; every cell of a module moves with it. Returns the maps
    (units, trials, bins) and the module offsets (trials, modules)."""
    states = np.asarray(states)
    nt = len(states)
    off = np.where(
        states[:, None] == 1,
        rng.normal(0, JITTER_CM, (nt, len(SPACING))),
        rng.uniform(0, 1, (nt, len(SPACING))) * SPACING[None, :],
    )
    dwell = DWELL * rng.uniform(0.8, 1.25, nt)  # running speed per trial
    gain = np.exp(rng.normal(0, 0.25, (len(units), nt)))  # trial-to-trial rate
    tc = np.empty((len(units), nt, N_BINS))
    for i, u in enumerate(units):
        for t in range(nt):
            lam = rate(u, off[t, MODULE[u]]) * gain[i, t] * dwell[t]
            tc[i, t] = rng.poisson(lam) / dwell[t]
    return tc, off
