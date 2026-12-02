"""Reusable behaviour trial_table methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import numpy as np, pandas as pd
import pynapple as nap
from spatial_manifolds.anchoring.classifier import load_session_labels
from spatial_manifolds.data.session import clip_trials, vr_paths

PS = str(_paths.DATA_ROOT) + _configured_file('population_state_2')
RUN_SPEED = 3.0


def session(mo, dy):
    z = load_session_labels(mo, dy)
    if z is None:
        return None
    bp, cp = vr_paths(mo, dy)
    if not (os.path.exists(bp) and os.path.exists(cp)):
        return None
    beh = nap.load_file(bp)
    clusters = nap.load_file(cp)
    trials, _ = clip_trials(beh["trials"].as_dataframe(), clusters)
    trials["number"] = trials.number.astype(int)
    ids = [int(t) for t in z["trial"]]
    assert set(trials.number) == set(ids), f"M{mo}D{dy}: trial id mismatch"
    T = trials.set_index("number").loc[ids]

    S = beh["S"]
    st, sv = np.asarray(S.index), np.asarray(S.values, float)
    spd = []
    for s0, e0 in zip(T.start.values, T.end.values):
        m = (st >= s0) & (st <= e0) & (sv >= RUN_SPEED)
        spd.append(float(sv[m].mean()) if m.sum() > 10 else np.nan)

    return pd.DataFrame(
        dict(
            mouse=mo,
            day=dy,
            trial=ids,
            ttype=T.type.values,
            perf=T.performance.values,
            hit=(T.performance.values == "hit").astype(int),
            speed=spd,
            frac_anch=z["frac_anch"],
            pc1=z["pc1"],
            n_cells=int(np.isfinite(z["pc1_load"]).sum()),
        )
    )


TABLE = _configured_file('trial_table_csv', root=PS)


def load_trial_table(verbose=True):
    """Read the trial table produced by scripts/anchoring/build_trial_table.py."""
    A = pd.read_csv(TABLE)
    if verbose:
        print(f"trial_table.csv: {len(A)} trials, {A.groupby(['mouse', 'day']).ngroups} sessions (cached)")
    return A
