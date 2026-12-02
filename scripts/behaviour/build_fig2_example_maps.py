"""Example rate maps for Figure 2D-F, as trial x position maps from -30 to 200 cm
(the last 30 cm of the previous trial first, as the black-box classifier sees
it).

The cells shown are the clearest of those that load most on the session's
whole-track state: of the N_CAND highest PC1 loadings, the N_CELLS whose maps
are most reliable on the trials they are labelled anchored (split-half
correlation of the odd- and even-trial mean maps over 0-200 cm), among cells
firing at least MIN_RATE Hz on the track. Until 2026-10-31 they were simply the
three highest loadings, which can be sparse cells with no visible field.

The maps are built exactly as build_neighbour_labels.py builds the segments it
classifies (moving epochs, 2 cm bins), and kept on the same trials, so each map
lines up row for row with the label rasters beneath it.

The sessions are chosen by pick_fig2_examples.py; Figure 2 reads them from the
output, so EXAMPLES is the only place they are set.

Writes data/population_state/fig2_example_maps.npz.
"""

from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths
import numpy as np
from spatial_manifolds.anchoring import segments as B
from spatial_manifolds.anchoring.example_maps import EXAMPLES, choose_cells, session_maps

HERE = str(_paths.WORK_ROOT)

OUT = _configured_file('b_ps_fig2_example_maps_npz', B_PS=B.PS)

if __name__ == '__main__':
    out = {}
    for region, (mouse, day) in EXAMPLES.items():
        s = session_maps(region, mouse, day)
        pick = choose_cells(s)
        out[f'{region}_maps'] = s['maps'][pick]
        out[f'{region}_cells'] = s['ids'][pick]
        out[f'{region}_session'] = np.array([mouse, day])
        print(f'{region} M{mouse} D{day}: cells {list(s["ids"][pick])}, '
              f'reliability {np.round(s["rel"][pick], 2)}, rate {np.round(s["rate"][pick], 1)} Hz')
    np.savez_compressed(OUT, **out)
    print(f'wrote {OUT}')
