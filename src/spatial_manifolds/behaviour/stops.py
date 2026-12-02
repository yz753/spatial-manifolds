"""Reusable behaviour stops methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import numpy as np, pandas as pd
import pynapple as nap

SOURCE = str(_paths.MCVR_ROOT) + "/"
PS = str(_paths.DATA_ROOT) + _configured_file('population_state_2')
OUT = _configured_file('mcvr_stops_csv', root=PS)
RZ = {"rz1": 92.0, "rz2": 122.0}
STOP_SPEED, MIN_POS, TL = 3.0, 30.0, 230.0
ZONE_WIN = 12.0  # zones are 30 cm apart, so +-12 leaves a 6 cm neutral gap


def _derive(A):
    """Zone-window columns, from first_stop alone -- no reload needed."""
    own = A.context.map(RZ).astype(float)
    other = A.context.map({"rz1": RZ["rz2"], "rz2": RZ["rz1"]}).astype(float)
    A["at_own"] = ((A.first_stop - own).abs() <= ZONE_WIN).astype(float)
    A["at_other"] = ((A.first_stop - other).abs() <= ZONE_WIN).astype(float)
    A["off_zone"] = 1.0 - A.at_own - A.at_other
    A.loc[A.first_stop.isna(), ["at_own", "at_other", "off_zone"]] = np.nan
    # `persev` keeps the permissive definition for the record; `at_other` is the
    # one the figure uses.
    return A


def session_stops(mo, dy):
    p = _configured_file('sub_m_mouse_sub_m_mouse_ses_d_day_mcvr_ecephys_behavior_nwb', root=SOURCE, mouse=mo, day=dy)
    if not os.path.exists(p):
        return None
    d = nap.load_file(p)
    tr = d["trials"].as_dataframe()
    S, P = d["S"], d["P"]
    t = np.asarray(S.index)
    sv = np.asarray(S.values, float)
    pos = np.asarray(P.values, float)[np.searchsorted(np.asarray(P.index), t).clip(0, len(P) - 1)]
    below = sv < STOP_SPEED
    edges = np.diff(below.astype(int))
    starts = np.where(edges == 1)[0] + 1
    if below[0]:
        starts = np.r_[0, starts]
    stop_t, stop_p = t[starts], pos[starts]

    rows = []
    for _, r in tr.iterrows():
        m = (stop_t >= r.start) & (stop_t <= r.end) & (stop_p >= MIN_POS)
        sp = stop_p[m]
        first = float(sp[0]) if len(sp) else np.nan
        own = RZ.get(str(r.context), np.nan)
        other = RZ["rz2"] if str(r.context) == "rz1" else RZ["rz1"]
        # ALL stops, not just the first: how many fall in each zone window
        n_own = int((np.abs(sp - own) <= ZONE_WIN).sum())
        n_other = int((np.abs(sp - other) <= ZONE_WIN).sum())
        rows.append(
            dict(
                mouse=mo,
                day=dy,
                trial=int(r.number),
                ttype=str(r.type),
                context=str(r.context),
                hit=int(r.performance == "hit"),
                first_stop=first,
                n_stops=int(m.sum()),
                n_own=n_own,
                n_other=n_other,
                err=first - own if np.isfinite(first) else np.nan,
                persev=(int(abs(first - other) < abs(first - own)) if np.isfinite(first) else np.nan),
            )
        )
    return pd.DataFrame(rows)


def load_stops(verbose=True):
    """Read and derive stop measures from the saved MCVR stop table."""
    A = _derive(pd.read_csv(OUT))
    if verbose:
        print(f"mcvr_stops.csv: {len(A)} trials, {A.groupby(['mouse', 'day']).ngroups} sessions (cached)")
    return A
