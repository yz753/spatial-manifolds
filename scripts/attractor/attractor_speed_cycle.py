"""Compare bump speed with running speed after averaging over 2.5-second windows.
Averaging reduces, but does not eliminate, distortion from sparse phase sampling.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import glob
import os
import numpy as np
import pandas as pd
from spatial_manifolds.attractor.speed import session

ROOT = str(_paths.REPO_ROOT)

PS = _configured_file('population_state', root=_paths.DATA_ROOT)

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    rows = []
    for f in sorted(glob.glob(_configured_file('attractor_cache_m_d_npz', root=PS))):
        z = np.load(f)
        o = session(z, rng)
        if o is None:
            continue
        o.update(mouse=int(z['mouse']), day=int(z['day']), n_grid=len(z['module']))
        rows.append(o)
        print(f"  M{o['mouse']}D{o['day']}: cycle {o['cycle_s']:.1f} s; r anchored {o['r_a']:+.3f} "
              f"(100 ms {o['r100_a']:+.3f}, null {o['rnull_a']:+.3f}), non-anchored {o['r_n']:+.3f} "
              f"(100 ms {o['r100_n']:+.3f}, null {o['rnull_n']:+.3f})", flush=True)
    sim = _configured_file('attractor_sim_sim_npz', root=PS)
    if os.path.exists(sim):
        o = session(np.load(sim), rng)
        print(f"  simulated module: cycle {o['cycle_s']:.1f} s; r anchored {o['r_a']:+.3f} "
              f"(100 ms {o['r100_a']:+.3f}), non-anchored {o['r_n']:+.3f} (100 ms {o['r100_n']:+.3f})")
    pd.DataFrame(rows).to_csv(_configured_file('attractor_speed_cycle_csv', root=PS), index=False)
    print('wrote attractor_speed_cycle.csv')
