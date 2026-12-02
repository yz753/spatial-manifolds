"""Rule-based gross anatomy along each shank, from curated cells and LFP spectra.

Every shank enters visual cortex, passes into MEC / parasubiculum, and then
either ends there or leaves cortex into the space above the cerebellum, some
reaching cerebellum. So, per SINGLE-SHANK session (curated cells: open-field
class GC, NGS or NS; LFP spectra from boundary_unsupervised, cached):

  top       the most dorsal curated cell: where the shank enters brain
  boundary  VIS -> MEC/PARA: MEC carries a large block of high power from ~40 to
            300 Hz, topped by a ~60 Hz component, that visual cortex lacks. Per
            channel, the z-scored log power in 40-80, 80-150 and 150-300 Hz
            (smoothed over 3 channels); a channel is in a block if any of the
            three is above the shank average. Among blocks between top and the
            exit that begin at least MIN_MEC_UM above the exit (MEC is never
            thinner), the one with the most power is MEC; the boundary is its
            onset, the shallowest contiguous channel at which power has risen
            ONSET_FRAC of the way from the visual cortex level above it to the
            block's peak. Without such a block the shank shows no VIS crossing
            and everything from top to exit is MEC/PARA (boundary = top).
            Against the atlas border: median offset 194 um, 19 of 32 within
            250 um, none beyond 600 um. The earlier 6-60 Hz rule is kept as
            boundary_6_60 for comparison only.
  exit      leaving cortex. The ventral edge of cortex carries a band of strong
            10-44 Hz power (found without choosing a band: it is one of four
            components of a non-negative factorisation of all single-shank
            sessions' channel spectra, peak 31 Hz). Per channel, the mean of
            the positive z-scored log power at 10-44 Hz, smoothed over 3
            channels and scaled by the 99th percentile over all single-shank
            sessions. Its largest value more than 100 um below the boundary
            marks the edge if it is prominent -- at least EDGE_PROM above the
            minimum 250-500 um above it: shanks with cells below a gap (all of
            them cerebellar) reach 0.43-1.1, while shanks ending inside cortex
            reach at most 0.33. Without a prominent peak the shank ends inside
            cortex, at its deepest curated cell. Channels whose whole spectrum
            stands out from their neighbours (single noisy channels) are first
            replaced by the mean of their neighbours.
  gap_exit  the check from the cells: the first run of >= GAP_UM with no
            curated cell beginning more than 150 um below the boundary (or the
            deepest cell). Cells below the exit are cerebellum.

Multi-shank sessions are not given their own estimate: each (mouse, shank) takes
the mean of its single-shank sessions, applied by the cell's shank (nearest
shank mediolateral position), since the probe is the same chronic implant.

Writes data/population_state/rule_boundaries.csv (per single-shank session),
       data/population_state/rule_shanks.csv (per mouse and shank),
       data/population_state/rule_labels.csv (every curated cell, every session)
"""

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
