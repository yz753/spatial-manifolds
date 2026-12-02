"""Measure cell speed tuning and population speed decoding by anchoring state.
Uses OLS/ridge analyses with matched speed distributions.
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
