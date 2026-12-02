"""Speed coding beyond position, by anchoring state, via delta pR2.

Raw speed tuning is preserved when the population is anchored and population
speed decoding is slightly BETTER, which contradicts the velocity-gain account.
But both measures can be satisfied without any speed coding at all: anchored
trials have more reliable position coding and a stereotyped speed profile along
the track, so position can stand in for speed. The question that matters is
what speed explains BEYOND position, which is what the delta pR2 architecture
used for the cross-region models answers.

Per cell and per state, three Poisson xgboost models on 250 ms bins:

    pR2(position)        position alone
    pR2(speed)           speed alone
    pR2(position+speed)  both

Position enters as sin and cos of 2*pi*p/L rather than as centimetres. The
track is a ring -- 0 and 200 cm are the same place -- and a tree split cannot
wrap, so a linear position column represents a field spanning the reward zone
as two unrelated regions at opposite ends of the feature. The two-column
encoding costs a little resolution mid-track (isolating a field needs splits on
both columns) but represents the topology correctly.

    dpR2(speed | position)  = pR2(pos+speed) - pR2(pos)    <- the test
    dpR2(position | speed)  = pR2(pos+speed) - pR2(speed)  <- positive control

The positive control matters: anchoring is DEFINED by position coding becoming
reliable, so dpR2(position | speed) must rise when anchored. If it does not,
the pipeline is not detecting the state difference at all and the speed result
is uninterpretable.

Model and scoring are taken from the existing pipeline rather than reinvented:
src/spatial_manifolds/glms/metrics.py, 'count:poisson', 200 rounds, and
poisson_pseudoR2 normalised by the saturated likelihood.

MATCHING. The states are equalised before fitting: bins are matched across
speed deciles and then subsampled to equal count, so neither state gets more
training data or a wider speed range. Matching destroys temporal contiguity, so
folds are shuffled rather than blocked; both states receive identical treatment,
so the comparison stands even though the absolute pR2 values are optimistic
under shuffled folds.

Speed cells are capped at CAP per session, sampled at random from the
positively speed-modulated set, to keep the run within a couple of hours.
"""


from spatial_manifolds.common.config import file_path as _configured_file

import time, warnings
import numpy as np, pandas as pd
import os as _os
from spatial_manifolds.lfp.speed_tuning import OUT, run_session

warnings.filterwarnings('ignore')

_HERE = _os.path.dirname(_os.path.abspath(__file__))

if __name__ == '__main__':
    T = pd.read_csv(_configured_file('theta_frequency_csv', root=OUT))
    C = pd.read_csv(_configured_file('speed_tuning_cells_csv', root=OUT))
    C = C[(C.p_pool < .05) & (C.r_pool > 0)]                 # speed cells
    sess = sorted(set(zip(T.mouse, T.day)))
    out, t0 = [], time.time()
    for i, (mo, dy) in enumerate(sess, 1):
        st = T[(T.mouse == mo) & (T.day == dy)]
        cells = C[(C.mouse == mo) & (C.day == dy)].cluster.astype(int).tolist()
        if not cells:
            continue
        rng = np.random.default_rng(abs(hash((mo, dy))) % 2**32)
        try:
            R = run_session(int(mo), int(dy), dict(zip(st.trial.astype(int),
                                                       st.anch.astype(bool))), cells, rng)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True)
            raise  # Unexpected failures must not silently change the cohort.
        if R is None or not len(R):
            continue
        out.append(R)
        pd.concat(out, ignore_index=True).to_csv(_configured_file('speed_deltapr2_csv', root=OUT), index=False)
        print(f'[{i}/{len(sess)}] M{mo}D{dy}: {len(R)} cells, {time.time()-t0:.0f}s',
              flush=True)
    A = pd.concat(out, ignore_index=True)
    print(f'\n{len(A)} cells from {A.groupby(["mouse","day"]).ngroups} sessions')
