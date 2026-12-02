"""The bump's speed against the animal's, averaged over 2.5 s.

attractor_coherence.bump_speed correlates the two speeds over consecutive
100 ms bins. At that scale the bump's speed is distorted by the readout
itself: the bump's phase is the rate-weighted circular mean of the cells'
offsets, and a few dozen cells cover the torus unevenly, so the estimate lags
while the bump passes over a cluster of cells and jumps across the gaps
between them. A clean bump moved at a constant 30 cm/s past the 36 offsets of
the simulated module (attractor_sim_session.py) reads out at -5 to 125 cm/s;
with all 1,296 units of the sheet its step varies by 0.4%. The distortion
repeats once per lattice cycle and cancels over one, since the estimate must
advance exactly one cycle in that time.

So here both speeds are averaged over a 2.5 s window before they are
compared: a centred boxcar of 25 100 ms bins, within running stretches (at
least 80% of the window running) and within one state (the whole window in
trials of that state). 2.5 s is one lattice cycle of the simulated module,
over which its distortion cancels (r 0.38 -> 0.82 anchored, 0.41 -> 0.89 non-anchored, in
the simulation without stopping). In the recordings one
cycle along the track is far longer -- 5 to 90 s at the median running speed
(cycle_s), often longer than a trial, since the modules advance at most about
1.4 cycles per 200 cm -- so a full cycle cannot be used there; 2.5 s reduces
the distortion without removing it, and is used for every session alike. Otherwise
as bump_speed: the two axes that advance along the track, converted to cm/s
by their phase advance per cm over anchored trials and averaged; Pearson r
with the animal's speed per state; the same for 20 phase shuffles of the
module's offsets; r with the two states' speed distributions matched (equal
draws per speed decile, 20 draws); and the slope, bump cm per cm run. The
100 ms values are kept beside them for comparison.

Reads data/population_state/attractor_cache/
Writes data/population_state/attractor_speed_cycle.csv (r_* at 2.5 s, r100_* at 100 ms)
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
