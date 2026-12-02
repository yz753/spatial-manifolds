"""Measure stop locations in familiar and novel VR contexts to assess reward-zone learning."""

from spatial_manifolds.common.config import file_path as _configured_file

import time, warnings
import numpy as np, pandas as pd
from spatial_manifolds.behaviour.stops import OUT, SOURCE, ZONE_WIN, _derive, session_stops

warnings.filterwarnings('ignore')

def build_all(verbose=True):
    import glob, re
    sess = sorted({(int(m.group(1)), int(m.group(2))) for m in
                   (re.search(r'sub-M(\d+)_ses-D(\d+)MCVR', p) for p in
                    glob.glob(_configured_file('sub_m_sub_m_mcvr_nwb', root=SOURCE))) if m})
    out = []
    for mo, dy in sess:
        try:
            s_ = session_stops(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}'); raise  # Unexpected failures must not silently change the cohort.
        if s_ is not None:
            out.append(s_)
    A = pd.concat(out, ignore_index=True)
    A['idx'] = A.groupby('mouse').day.rank(method='dense').astype(int)
    A = _derive(A)
    A.to_csv(OUT, index=False)
    if verbose:
        print(f'built mcvr_stops.csv: {len(A)} trials, '
              f'{A.groupby(["mouse","day"]).ngroups} sessions')
    return A

if __name__ == '__main__':
    import glob, re
    sess = sorted({(int(m.group(1)), int(m.group(2))) for m in
                   (re.search(r'sub-M(\d+)_ses-D(\d+)MCVR', p) for p in
                    glob.glob(_configured_file('sub_m_sub_m_mcvr_nwb', root=SOURCE))) if m})
    t0 = time.time()
    A = build_all()
    print(f'  ({time.time()-t0:.0f}s)\n')

    u = A[(A.ttype == 'nb') & A.first_stop.notna()]
    print('UNCUED trials — first stop position (cm), zones at rz1=92 rz2=122')
    print(u.groupby(['idx', 'context']).first_stop.median().unstack().round(1).to_string())
    print(f'\nUNCUED — perseveration: first stop WITHIN {ZONE_WIN:.0f} cm of the '
          'OTHER zone')
    print(u.groupby(['idx', 'context']).at_other.mean().unstack().round(3).to_string())
    print('\nUNCUED — first stop at its OWN zone')
    print(u.groupby(['idx', 'context']).at_own.mean().unstack().round(3).to_string())
    print('\nUNCUED — first stop at NEITHER zone (disengagement channel)')
    print(u.groupby(['idx', 'context']).off_zone.mean().unstack().round(3).to_string())
    print('\nUNCUED — |error| from own zone (cm)')
    print(u.groupby(['idx', 'context']).err.apply(lambda v: v.abs().median())
          .unstack().round(1).to_string())
    print('\nDAY 1 by block half, uncued rz2 only:')
    d1 = u[(u.idx == 1) & (u.context == 'rz2')].copy()
    d1['half'] = np.where(d1.groupby(['mouse', 'day']).trial.rank(pct=True) <= .5,
                          'first half', 'second half')
    print(d1.groupby('half').agg(first_stop=('first_stop', 'median'),
                                 persev=('persev', 'mean'),
                                 hit=('hit', 'mean'),
                                 n=('trial', 'size')).round(3).to_string())
    c = A[(A.ttype == 'b') & A.first_stop.notna()]
    print('\nCUED trials, for comparison — first stop by context and day')
    print(c.groupby(['idx', 'context']).first_stop.median().unstack().round(1).to_string())
