"""One trial table for the whole project: behaviour joined to the anchoring state.

WHY THIS EXISTS. Figure 1's behavioural panels read `eye_anchoring_trials.csv`,
which restricts them to the 58 sessions that have eye tracking -- a constraint
with no scientific content here, since hit rates, trial types and the anchoring
state need no eye data. The eye table was simply where `frac_anch` happened to
live. The same accident had `theta_freq.py` and `lfp_batch.py` taking their
state from it too.

Figure 1 should depend on exactly two things: the anchoring labels (and the
shuffle-derived thresholds behind them) and, if it is ever restricted by cell
type, the classification datasheet. This table supplies both halves and nothing
else, over all 62 sessions with labels.

Columns are named to match the eye table (`ttype`, `perf`, `frac_anch`) so it is
a drop-in replacement.

    mouse, day, trial     trial numbering as in the label files (clip_trials,
                          renumbered from 1 -- NOT the raw trial numbers)
    ttype                 'b' cued / 'nb' uncued / 'p' probe
    perf                  hit / try / run / slow
    hit                   perf == 'hit'
    speed                 mean speed over RUNNING samples (>= 3 cm/s)
    frac_anch, pc1        population state, from the label build
    n_cells               cells contributing to that state

TRIAL NUMBERING IS THE TRAP. `clip_trials` renumbers surviving trials from 1 and
keeps the original in `orig_number`. The label files store the renumbered ids, so
behaviour must be taken through the same call; indexing the raw trials table by
those ids silently pairs each trial with another trial's type and outcome, which
is exactly the bug that made a supplement's trial-type agreement 0.52.
"""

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
