"""Build example trial-by-position rate maps, including the previous trial's final black box."""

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
