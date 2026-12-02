"""Reusable lfp speed_modulation methods; study execution lives in scripts/."""


import numpy as np
from spatial_manifolds.lfp.speed_tuning import (
    BIN,
    MINBIN,
    RUN,
    binned,
    clip_trials,
    matched_bins,
    spatial_cell_ids,
    vr_paths,
)
from sklearn.linear_model import PoissonRegressor
from spatial_manifolds.glms.metrics import poisson_pseudoR2

MIN_RATE = 0.5  # Hz, pooled; below this a Poisson fit is noise
NFOLD = 5
NSHIFT_SP = 200


def cv_pr2(speed, counts, folds=NFOLD):
    """Cross-validated Poisson pseudo-R2 of counts on speed.

    Held out rather than in-sample: an in-sample pR2 carries an optimism bias
    that grows as n falls, and although the matched design equalises n between
    states, the held-out version removes the question entirely. ynull is the
    TEST fold's own mean, so a difference in mean rate between folds is not
    scored as a failure to predict.
    """
    n = len(counts)
    if n < 4 * MINBIN or np.std(speed) == 0 or counts.sum() < 20:
        return np.nan
    idx = np.arange(n)
    out = []
    for f in range(folds):
        te = idx[f::folds]  # interleaved: the matched bins are
        tr = np.setdiff1d(idx, te)  # already a scattered subset
        if len(te) < 20 or counts[tr].sum() < 10:
            continue
        try:
            m = PoissonRegressor(alpha=1e-6, max_iter=300)
            m.fit(speed[tr].reshape(-1, 1), counts[tr])
            pred = m.predict(speed[te].reshape(-1, 1))
        except Exception:
            raise  # Unexpected failures must not silently change the cohort.
        out.append(float(poisson_pseudoR2(counts[te], pred, np.mean(counts[te]))))
    return float(np.nanmean(out)) if out else np.nan


def speed_modulated(speed, counts, rng):
    """Pooled circular-shift test: is this cell speed-modulated at all?"""
    if np.std(speed) == 0 or counts.sum() < 20:
        return np.nan, np.nan
    obs = abs(np.corrcoef(speed, counts)[0, 1])
    null = np.array(
        [
            abs(np.corrcoef(speed, np.roll(counts, int(s)))[0, 1])
            for s in rng.integers(MINBIN, len(counts) - MINBIN, NSHIFT_SP)
        ]
    )
    return obs, float((null >= obs).mean())
