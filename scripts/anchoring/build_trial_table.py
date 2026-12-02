"""Join behaviour and anchoring state into a trial table, without requiring eye tracking."""

from spatial_manifolds.common.config import file_path as _configured_file

import os, time, warnings
import pandas as pd
from spatial_manifolds.behaviour.trial_table import PS, TABLE, session

warnings.filterwarnings('ignore')

def build_all(verbose=True):
    """Build the table for every session that has cached labels (~60 s)."""
    if not os.path.isdir(_configured_file('labels', root=PS)):
        raise FileNotFoundError(
            f'No anchoring labels in {PS}/labels. Run build_anchoring_labels.py '
            'first -- it classifies every cell and derives the per-cell shuffle '
            'thresholds, which takes about 35 minutes across three workers.')
    sess = sorted({(int(f.split('M')[1].split('D')[0]),
                    int(f.split('D')[1].split('.')[0]))
                   for f in os.listdir(_configured_file('labels', root=PS)) if f.endswith('.npz')})
    if not sess:
        raise FileNotFoundError(f'{PS}/labels is empty; run build_anchoring_labels.py')
    out, t0 = [], time.time()
    for mo, dy in sess:
        try:
            t = session(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if t is not None:
            out.append(t)
    A = pd.concat(out, ignore_index=True)
    A.to_csv(TABLE, index=False)
    if verbose:
        print(f'built trial_table.csv: {len(A)} trials, '
              f'{A.groupby(["mouse","day"]).ngroups} sessions ({time.time()-t0:.0f}s)')
    return A

if __name__ == '__main__':
    A = build_all()
    print(f'  trial types: {A.ttype.value_counts().to_dict()}')
    print(f'  hit rate {A.hit.mean():.3f} | frac_anch {A.frac_anch.mean():.3f} | '
          f'speed {A.speed.mean():.1f} cm/s')
