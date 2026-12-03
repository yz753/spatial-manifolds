"""Measure pupil size and gaze around anchoring-state transitions."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.pupil.measurements import ANCH, DATA_DIR, FIG, MAX_BLINK, MIN_COVERAGE, MIN_PER_CLASS, MIN_RAD_CV, MIN_TRIALS, NONANCH, SOURCE_PATH, TRIALS_CSV, anchoring_and_eye, load_trials, vr_paths
import glob
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import re
import time
import warnings

def build_trial_measurements():
    """Build the per-trial pupil measurements across sessions."""

    from spatial_manifolds.common import paths as _paths
    # Set ONLY to e.g. 'M22D35' to run one session for a quick check. A partial run
    # writes to its own file: an earlier single-session run overwrote the full
    # 80-session CSV, which is silent and costs 15 minutes to undo.
    ONLY = None

    ds = sorted(glob.glob(_configured_file('m_d_vr_2', root=SOURCE_PATH)))
    out, t0 = [], time.time()
    for i, d in enumerate(ds, 1):
        m = re.search(r'M(\d+)/D(\d+)/VR', d); mo, dy = int(m.group(1)), int(m.group(2))
        if ONLY and f'M{mo}D{dy}' != ONLY:
            continue
        bp, cp = vr_paths(mo, dy)
        if not (os.path.exists(bp) and os.path.exists(cp)):
            continue
        try:
            r = anchoring_and_eye(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if r is None:
            continue
        out.append(r)
        print(f'[{i}/{len(ds)}] M{mo}D{dy}: {len(r)} trials, {r.n_cells.iloc[0]} cells, '
              f'blink {100*r.blink_frac.iloc[0]:.1f}%, cover {r.coverage.mean():.2f}, '
              f'slips {int(r.n_step.iloc[0])}, spikes {int(r.n_spike.iloc[0])}, '
              f'{time.time()-t0:.0f}s', flush=True)

    if not out:
        raise ValueError("No sessions produced pupil measurements")
    D = pd.concat(out, ignore_index=True)
    path = TRIALS_CSV if ONLY is None else TRIALS_CSV.replace('.csv', _configured_file('only_csv', ONLY=ONLY))
    D.to_csv(path, index=False)
    print(f'\n{len(D)} trials from {D.groupby(["mouse","day"]).ngroups} sessions -> {path}')
    if ONLY:
        print('PARTIAL RUN -- the full CSV was left untouched.')


def analyse_transitions():
    """Save the state-pure pupil and gaze transition profiles."""
    from spatial_manifolds.pupil.profiles import transition_profiles
    res, window, lags = transition_profiles()
    arrays = dict(window=window, lags=lags)
    for state, (measures, n) in res.items():
        arrays[state + '_n'] = n
        arrays.update({state + '_' + col: values for col, values in measures.items()})
    np.savez(_configured_file('pupil_transition_profiles', root=DATA_DIR), **arrays)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    build_trial_measurements()
    analyse_transitions()
    from spatial_manifolds.pupil.profiles import position_profiles
    position_profiles(load_trials(verbose=False)[0])

if __name__ == "__main__":
    main()
