"""Does MEC speed tuning flatten when the population is anchored?

The LFP says the speed-coupled components of the signal (theta amplitude, and
80-200 Hz power, which tracks population spiking) lose their dependence on
running speed during anchored epochs, while the speed-independent component is
preserved. The velocity-gain account predicts that this is visible in the
spikes: individual speed-tuned cells should show flatter tuning, and speed
should be less decodable from the population, when anchored.

If instead speed tuning is unchanged while only the LFP decouples, the velocity
input account is in trouble and the effect is about the field potential rather
than about what the network encodes.

DESIGN

Firing rate and running speed in 250 ms bins, running bins only (>= 3 cm/s),
each bin assigned the anchoring state of its trial (from the same per-trial
labels used for the LFP analysis).

Per cell and per state:
  slope     OLS rate on speed, Hz per cm/s -- the primary measure, because it is
            insensitive to the narrower speed range of anchored epochs
  gain      slope / mean rate, %/cm-s, which separates a change in speed
            SENSITIVITY from a change in overall firing rate: a cell that simply
            fires less keeps its gain, a cell that stops tracking speed loses it
  r         Pearson correlation, reported alongside but not relied on

Every measure is computed twice: on all running bins, and after trimming both
states to their common 5-95% speed support, so the comparison is made over the
same speeds.

Speed cells are defined pooled across states (so the definition cannot itself be
state-biased) by a circular-shift null on the binned rate, which preserves the
autocorrelation of firing that makes a parametric p meaningless here.

Population decoding asks the same question without per-cell selection: ridge
regression from population counts to speed, 5-fold CV, with the two states
matched for bin count and speed distribution before fitting.
"""

from spatial_manifolds.common.config import file_path as _configured_file

import time, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
from spatial_manifolds.lfp.speed_tuning import OUT, run_session

warnings.filterwarnings('ignore')


if __name__ == '__main__':
    T = pd.read_csv(_configured_file('theta_frequency_csv', root=OUT))
    sess = sorted(set(zip(T.mouse, T.day)))
    cells, decs, t0 = [], [], time.time()
    for k, (mo, dy) in enumerate(sess, 1):
        st = T[(T.mouse == mo) & (T.day == dy)]
        state = dict(zip(st.trial.astype(int), st.anch.astype(bool)))
        rng = np.random.default_rng(abs(hash((mo, dy))) % 2**32)
        try:
            C, D = run_session(int(mo), int(dy), state, rng)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True)
            raise  # Unexpected failures must not silently change the cohort.
        if C is None or not len(C):
            print(f'  - M{mo}D{dy}: skipped', flush=True)
            continue
        cells.append(C); decs.append(D)
        print(f'[{k}/{len(sess)}] M{mo}D{dy}: {len(C)} cells, '
              f'{time.time()-t0:.0f}s', flush=True)
    A = pd.concat(cells, ignore_index=True)
    B = pd.concat(decs, ignore_index=True)
    A.to_csv(_configured_file('speed_tuning_cells_csv', root=OUT), index=False)
    B.to_csv(_configured_file('speed_tuning_decode_csv', root=OUT), index=False)
    print(f'\n{len(A)} cells from {A.groupby(["mouse","day"]).ngroups} sessions')
