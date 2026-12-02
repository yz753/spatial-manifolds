"""Combine session anatomy tables into atlas coordinates for every mouse's probe contacts."""

from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths
import glob
import re

import pandas as pd

ROOT = str(_paths.REPO_ROOT)
CLARK2025 = str(_paths.NWB_ROOT) + '/'
OUT = _configured_file('device_contact_id_annotations_csv_2', root=_paths.DATA_ROOT)

if __name__ == '__main__':
    fs = sorted(glob.glob(_configured_file('m_d_anatomy_m_d_csv', root=CLARK2025)))
    if not fs:
        raise SystemExit(f'no anatomy_M*_D*.csv under {CLARK2025}')
    A = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    A = A.drop_duplicates(['mouse', 'device_contact_id']).copy()
    # shank_id numbers each mouse's shanks medial -> lateral (rank of |ML|),
    # which is not always the device's own s0-s3 order (M21 is reversed)
    A['s'] = A.device_contact_id.map(lambda s: int(re.match(r's(\d+)e', s).group(1)))
    ml = A.groupby(['mouse', 's']).coord_SCs_x.mean().abs()
    rank = ml.groupby(level=0).rank(method='first').astype(int) - 1
    A['shank_id'] = [rank[(m, s)] for m, s in zip(A.mouse, A.s)]
    A['Mouse'] = 'M' + A.mouse.astype(str)
    A = A.rename(columns={'coord_probe_x': 'unit_location_x', 'coord_probe_y': 'unit_location_y'})
    cols = ['device_contact_id', 'unit_location_x', 'unit_location_y', 'mouse', 'shank_id',
            'Mouse', 'coord_SCs_z', 'coord_SCs_y', 'coord_SCs_x', 'coord_CCFs_z',
            'coord_CCFs_y', 'coord_CCFs_x', 'brain_region']
    A = A.sort_values(['mouse', 'shank_id', 'unit_location_y', 'unit_location_x'])[cols]
    A.reset_index(drop=True).to_csv(OUT)
    print(f'{len(A)} contacts from {len(fs)} sessions -> {OUT}')
