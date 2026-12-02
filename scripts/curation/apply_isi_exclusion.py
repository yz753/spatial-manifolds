"""Exclude high-ISI-violation units and qualifying dorsal islands from cell classifications.
Preserve pre-exclusion classes for repeat runs; VR bombcell labels do not exclude units.
"""

from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths
import numpy as np
import pandas as pd
from spatial_manifolds.curation.policy import isi_exclusion

ROOT = str(_paths.REPO_ROOT)
CSV = _configured_file('cell_classifications_v2_csv_3', root=_paths.DATA_ROOT)
WAVE = _configured_file('waveforms_clark2025_waveforms_npz', root=_paths.DATA_ROOT)
OUT = _configured_file('unit_quality_isi_excluded_units_csv', root=_paths.DATA_ROOT)
ISI_MAX = _paths.parameter('curation', 'isi_max')
OUT_ISL = _configured_file('unit_quality_dorsal_island_units_csv', root=_paths.DATA_ROOT)
ISLAND_GAP_UM = _paths.parameter('curation', 'island_gap_um')      # 4x the 99th percentile of gaps between neighbouring units
ISLAND_MAX_N = _paths.parameter('curation', 'island_max_n')
ISLAND_MAX_FRAC = _paths.parameter('curation', 'island_max_fraction')
TYPES = ('VR', 'OF1')

W = np.load(WAVE, allow_pickle=True)
rows = []
for k in W.files:
    s, f = k.split('/')
    if f == 'qm_isi_violations_ratio' and s.split('_')[1] in TYPES:
        rows.append(pd.DataFrame(dict(mouse=int(s[1:3]), day=int(s.split('D')[1].split('_')[0]),
                                      typ=s.split('_')[1], cluster_id=W[f'{s}/unit_ids'], isi=W[k])))
R = pd.concat(rows).pivot_table(index=['mouse', 'day', 'cluster_id'], columns='typ',
                                 values='isi').add_prefix('isi_ratio_').reset_index()

C = pd.read_csv(CSV)
for c in ('cell_class_of1', 'cell_class_of2'):
    if f'{c}_pre_isi' not in C:
        C[f'{c}_pre_isi'] = C[c]
    C[c] = C[f'{c}_pre_isi']
C = C.drop(columns=[c for c in C if c.startswith('isi_ratio_') or c == 'bombcell_VR']).merge(
    R, on=['mouse', 'day', 'cluster_id'], how='left')
bad = isi_exclusion(C['isi_ratio_VR'], C['isi_ratio_OF1'], ISI_MAX) & (C.cell_class_of1 != 'EXCL')
C.loc[bad, ['cell_class_of1', 'cell_class_of2']] = 'EXCL'

# dorsal islands, among the units still curated
K = C[C.cell_class_of1 != 'EXCL'].assign(shank=lambda d: (d.coord_probe_x // 250).astype(int))
island = {}
for (mo, dy, sh), g in K.groupby(['mouse', 'day', 'shank']):
    g = g.sort_values('coord_probe_y', ascending=False)
    gaps = -np.diff(g.coord_probe_y.values)
    for j in np.where(gaps >= ISLAND_GAP_UM)[0]:
        if j + 1 <= min(ISLAND_MAX_N, ISLAND_MAX_FRAC * len(g)):
            island[(mo, dy, sh)] = g.index[:j + 1]
        break
flagged = np.concatenate([v for v in island.values()]) if island else []
body_top = K[~K.index.isin(flagged)].groupby(['mouse', 'shank']).coord_probe_y.max()
isl = []
for (mo, dy, sh), ix in island.items():
    above = K.loc[ix, 'coord_probe_y'].min() > body_top.get((mo, sh), -np.inf)
    # the atlas puts these in visual cortex or outside the brain ('root')
    surface = K.loc[ix, 'brain_region_atlas'].astype(str).str.match(r'VIS|root$').all()
    if above and surface:
        isl += list(ix)
bad_isl = C.index.isin(isl)
C.loc[bad_isl, ['cell_class_of1', 'cell_class_of2']] = 'EXCL'
C.to_csv(CSV, index=False)
C[bad_isl][['mouse', 'day', 'cluster_id', 'brain_region', 'brain_region_atlas',
            'cell_class_of1_pre_isi', 'coord_probe_x', 'coord_probe_y']].to_csv(OUT_ISL, index=False)

C[bad][['mouse', 'day', 'cluster_id', 'brain_region', 'cell_class_of1_pre_isi',
        'isi_ratio_VR', 'isi_ratio_OF1']].round(3).to_csv(OUT, index=False)
print(f'{bad.sum()} of {(C.cell_class_of1_pre_isi != "EXCL").sum()} curated units excluded '
      f'(ISI violation ratio > {ISI_MAX} in VR or OF1)')
print(C[bad].groupby('cell_class_of1_pre_isi').size().to_dict())
print(f'{bad_isl.sum()} more excluded as dorsal islands '
      f'({C[bad_isl].groupby(["mouse", "day"]).ngroups} sessions)')
print(C[bad_isl].groupby('cell_class_of1_pre_isi').size().to_dict())
print(f'{(C.cell_class_of1 != "EXCL").sum()} curated units remain')
