"""Estimate shank-wise anatomical boundaries from curated cells and LFP spectra."""

from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths
import numpy as np, pandas as pd
from spatial_manifolds.curation.anatomy import CUR, PS, atlas_region, load_spectra, session_rule, shank_of

ROOT = str(_paths.REPO_ROOT)


from spatial_manifolds.curation.anatomy import single_shank_sessions

if __name__ == '__main__':
    R = pd.DataFrame([r for r in (session_rule(mo, dy) for mo, dy in single_shank_sessions()) if r])
    att = []
    for _, r in R.iterrows():
        C = load_spectra(int(r.mouse), int(r.day))[0]
        v, m = C.dv[C.region == 'VIS'], C.dv[C.region == 'MEC']
        att.append((v.max() + m.min()) / 2 if len(v) and len(m) else np.nan)
    R['atlas_border'] = att
    R.to_csv(_configured_file('rule_boundaries_csv', root=PS), index=False)
    S = R.groupby(['mouse', 'shank']).agg(boundary=('boundary', 'mean'), exit=('exit', 'mean'),
                                          top=('top', 'mean'), n_sessions=('day', 'size'),
                                          boundary_sd=('boundary', 'std')).reset_index()
    S.to_csv(_configured_file('rule_shanks_csv', root=PS), index=False)
    Sd = S.set_index(['mouse', 'shank'])
    rows = []
    for _, c in CUR.iterrows():
        mo = int(c.mouse); k = shank_of(mo, c.coord_SCs_x)
        if (mo, k) not in Sd.index:
            continue
        s = Sd.loc[(mo, k)]; y = c.coord_SCs_y
        lab = 'VIS' if y < s.boundary else 'MEC/PARA' if y <= s.exit + 30 else 'below cortex'
        rows.append(dict(mouse=mo, day=int(c.day), cluster_id=int(c.cluster_id), shank=k, dv=y,
                         rule=lab, atlas=atlas_region(c.brain_region), brain_region=c.brain_region))
    L = pd.DataFrame(rows)
    L.to_csv(_configured_file('rule_labels_csv', root=PS), index=False)
    print(R.round(0).to_string(index=False))
    print(pd.crosstab(L.atlas, L.rule))
    m = L.atlas.isin(['VIS', 'MEC/PARA'])
    print(f'agreement where the atlas says VIS or MEC/PARA: {(L.rule[m] == L.atlas[m]).mean():.1%} of {m.sum()} cells')
    print('by mouse:', L[m].groupby('mouse').apply(lambda g: round((g.rule == g.atlas).mean(), 3)).to_dict())
