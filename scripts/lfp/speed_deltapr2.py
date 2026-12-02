"""Use cross-validated XGBoost models to measure speed prediction gains beyond position.
Behavioural speed-position redundancy limits interpretation of these gains.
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
