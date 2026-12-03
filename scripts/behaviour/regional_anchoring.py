"""Build trial behaviour and regional anchoring measurements."""
from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import pynapple as nap
from scipy.stats import wilcoxon, pearsonr
from sklearn.metrics import roc_auc_score
from spatial_manifolds.anchoring.classifier import ANCH_COLOR, NONANCH_COLOR, load_session_labels

from spatial_manifolds.data import session as _g
clip_trials = _g.clip_trials

FIG = str(_paths.WORK_ROOT)
PS = str(_paths.DATA_ROOT) + _configured_file('population_state_2')
SRC = str(_paths.NWB_ROOT) + '/'
MIN_CELLS, MIN_TRIALS = 15, 30
# Figure 1 comparison thresholds (inherited; not applied in this table builder).
MIN_N, AUC_MIN = 10, 25
MIN_PER_CELL, MIN_PER_TYPE = 10, 20
MIN_CELLS_CB = 10      # lower cell threshold for cerebellum
REGIONS = ['MEC', 'VIS', 'SUB', 'CB']
RCOL = {'MEC': '#7b4173', 'VIS': '#3f9b4f', 'SUB': '#c0723a', 'CB': '#4c72b0'}
CEREB = ('SIM', 'CUL', 'CENT', 'AN', 'PRM', 'COPY', 'PFL', 'FL', 'DEC', 'FOTU',
         'PYR', 'UVU', 'NOD', 'CB')


def fam(r):
    r = str(r)
    if r.startswith('ENTm'): return 'MEC'
    if r.startswith('VIS'): return 'VIS'
    if r.startswith(('PRE', 'POST', 'PAR', 'SUB')): return 'SUB'
    if r.startswith(CEREB): return 'CB'
    return None


# Include all curated cells; the PC1 table omits constant-label cells.
REG = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('cell_classifications_v2_csv'))
REG = REG[REG.cell_class_of1.isin(['GC', 'NGS', 'NS'])]
REG['fam'] = [fam(x) for x in REG.brain_region]
RMAP = {(int(m), int(d), int(c)): f for m, d, c, f in
        REG[['mouse', 'day', 'cluster_id', 'fam']].values}


def session_table(mo, dy):
    """Per-trial behaviour joined to a population state for each region."""
    z = load_session_labels(mo, dy)
    if z is None:
        return None
    stem = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb_3', root=SRC, mouse=mo, day=dy)
    if not os.path.exists(stem):
        return None
    cp = stem.replace(_configured_file('beh_nwb'), _configured_file('srt_kilosort4_clusters_npz'))
    beh = nap.load_file(stem)
    clusters = nap.load_file(cp)
    # Use the renumbered trial IDs stored in the label files.
    tr, _orig = clip_trials(beh['trials'].as_dataframe(), clusters)
    tr['number'] = tr.number.astype(int)
    # Mean running speed (>=3 cm/s) for the speed-matching control.
    S = beh['S']
    st_, sv_ = np.asarray(S.index), np.asarray(S.values, float)
    keep = tr[tr.number.isin(set(z['trial'].tolist()))].copy()
    if len(keep) < MIN_TRIALS:
        return None
    assert set(keep.number) == set(int(t) for t in z['trial']), 'trial id mismatch'
    spd = {}
    for _, t in tr.iterrows():
        m = (st_ >= t.start) & (st_ <= t.end) & (sv_ >= 3.0)
        spd[int(t.number)] = float(sv_[m].mean()) if m.sum() > 10 else np.nan
    out = pd.DataFrame(dict(mouse=mo, day=dy, trial=z['trial'],
                            speed=[spd.get(int(t), np.nan) for t in z['trial']],
                            ttype=keep.set_index('number').loc[z['trial'], 'type'].values,
                            hit=(keep.set_index('number')
                                 .loc[z['trial'], 'performance'] == 'hit').astype(int).values))
    # Use the same MEC state column as Figure 1.
    TT = pd.read_csv(_configured_file('trial_table_csv', root=PS))
    tt = TT[(TT.mouse == mo) & (TT.day == dy)].set_index('trial')
    out['frac_MEC_canon'] = [tt.frac_anch.get(int(t), np.nan) for t in z['trial']]
    fams = np.array([RMAP.get((mo, dy, int(c))) for c in z['cluster_id']])
    for r in REGIONS:
        m = fams == r
        L = z['labels'][m]
        ok = ~np.isnan(L).all(axis=1)
        need = MIN_CELLS_CB if r == 'CB' else MIN_CELLS
        out[f'frac_{r}'] = np.nanmean(L[ok], axis=0) if ok.sum() >= need else np.nan
        if r == 'MEC':                       # use the canonical column verbatim
            out['frac_MEC'] = out.frac_MEC_canon
        out[f'n_{r}'] = int(ok.sum())
    return out.drop(columns=['frac_MEC_canon'])


sess = sorted({(int(f.split('M')[1].split('D')[0]), int(f.split('D')[1].split('.')[0]))
               for f in os.listdir(_configured_file('labels', root=PS)) if f.endswith('.npz')})
tabs = []
for mo, dy in sess:
    try:
        t = session_table(mo, dy)
    except Exception:
        raise  # Unexpected failures must not silently change the cohort.
    if t is not None:
        tabs.append(t)
D = pd.concat(tabs, ignore_index=True)
D.to_csv(_configured_file('nonmec_population_state_csv', root=PS), index=False)
print(f'{D.groupby(["mouse","day"]).ngroups} sessions, {len(D)} trials')
for r in REGIONS:
    n = D[D[f'frac_{r}'].notna()].groupby(['mouse', 'day']).ngroups
    print(f'  {r}: {n} sessions with >= {MIN_CELLS} cells')

