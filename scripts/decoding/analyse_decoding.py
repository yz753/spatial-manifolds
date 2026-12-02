"""Compute and summarise position decoding by anchoring state."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.decoding.decoder import ANCH, FIG, MIN_CELL, MIN_TR, NONANCH, OUT, SOURCE_PATH, run_condition, run_matrix, run_within_across, session_bins, vr_paths, wilcoxon
import glob
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import re
import time
import warnings

def block_7():
    """Run position decoding across recording sessions."""
    global D, ONLY, R, _paths, bp, cols, cp, d, ds, dy, i, k, m, mm, mo, n_gc, na, nn, p, pop, r, r0, rng, rows, sh, sp, t0, wr

    from spatial_manifolds.common import paths as _paths
    ONLY = None       # set to e.g. 'M22D35' for a single-session check
    ds = sorted(glob.glob(_configured_file('m_d_vr_2', root=SOURCE_PATH)))
    rows, t0 = [], time.time()
    for i, d in enumerate(ds, 1):
        m = re.search(r'M(\d+)/D(\d+)/VR', d); mo, dy = int(m.group(1)), int(m.group(2))
        if ONLY and f'M{mo}D{dy}' != ONLY:
            continue
        bp, cp = vr_paths(mo, dy)
        if not (os.path.exists(bp) and os.path.exists(cp)):
            continue
        try:
            D = session_bins(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if D is None:
            continue
        na, nn = int(D['state'].sum()), int((~D['state']).sum())
        if min(na, nn) < MIN_TR:
            print(f'  - M{mo}D{dy}: states {na}/{nn}, too few', flush=True); continue
        rng = np.random.default_rng(abs(hash((mo, dy))) % 2**32)
        for pop in ('all', 'GC', 'NGS'):
            cols = D['cols'][pop]
            if len(cols) < MIN_CELL:
                continue
            r = run_matrix(D, cols, rng)
            if r is None:
                continue
            r.update(dict(mouse=mo, day=dy, pop=pop, n_cells=len(cols),
                          n_anch=na, n_nonanch=nn,
                          spd_A=float(np.mean(D['spd'][D['state'][D['trial']-1]])),
                          spd_N=float(np.mean(D['spd'][~D['state'][D['trial']-1]]))))
            # unmatched-rate version, to show what the control is worth
            r0 = run_matrix(D, cols, rng, match_rate=False)
            if r0:
                for k in ('err_AA', 'err_NN', 'err_AN', 'err_NA'):
                    r[k + '_unmatched'] = r0[k]
            sh = run_matrix(D, cols, rng, shuffle=True)
            if sh:
                r['err_AA_shuf'] = sh['err_AA']; r['err_NN_shuf'] = sh['err_NN']
            sp = run_matrix(D, cols, rng, match_speed=True)
            if sp:
                for k in ('AA', 'NN', 'AN', 'NA'):
                    r[f'merr_{k}_spdmatched'] = sp['merr_' + k]
            # cell-count-matched GC vs NGS: subsample both to the GC count, which is
            # the only way the two populations can be compared (median 16 GC against
            # 110-142 NGS, so the raw contrast measures population size)
            n_gc = len(D['cols']['GC'])
            if pop in ('GC', 'NGS') and n_gc >= MIN_CELL:
                mm = run_matrix(D, cols, rng, n_sub=n_gc)
                if mm:
                    for k in ('AA', 'AN', 'NA', 'NN'):
                        r[f'merr_{k}_cellmatched'] = mm['merr_' + k]
                    r['n_cells_matched'] = n_gc
            wr = run_within_across(D, cols, rng)
            if wr:
                r.update(wr)
            r.update(run_condition(D, cols, rng, 'type', ['b', 'nb']))
            r.update(run_condition(D, cols, rng, 'performance', ['hit', 'try', 'run']))
            rows.append(r)
        print(f'[{i}/{len(ds)}] M{mo}D{dy}: cells {D["n_cells"]}, states {na}/{nn}, '
              f'{time.time()-t0:.0f}s', flush=True)
    R = pd.DataFrame(rows)
    p = _configured_file('decoding_by_anchoring_csv', root=OUT)
    R.to_csv(p, index=False)
    print(f'\n{len(R)} rows ({R.groupby(["mouse","day"]).ngroups} sessions) -> {p}')


def block_9():
    """Summarise position-decoding accuracy by anchoring state."""
    global ANCH, CHANCE, D, FIG, M, NONANCH, POPS, _paths, a, ax, axes, b, c, cols, d, field, fig, g, gA, gN, gm, gr, gs, i, j, k, keys, l, lab, labs, m, matplotlib, meds, n, np, os, p, p_, pa, pd, plt, s, v, vals, warnings, wil, wilcoxon
    """Summary and figures for position decoding split by anchoring state."""

    from spatial_manifolds.common import paths as _paths
    import os, warnings, numpy as np, pandas as pd
    warnings.filterwarnings('ignore')
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    plt.rcParams['font.family'] = 'Arial'

    ANCH, NONANCH = '#9d5391', '#5f9ea0'
    FIG = str(_paths.WORK_ROOT)
    D = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('decoding_decoding_by_anchoring_csv'))
    CHANCE = 50.0        # mean |circular error| of a uniform guess on a 200 cm ring
    POPS = [p for p in ('all', 'GC', 'NGS') if (D['pop'] == p).any()]
    M = 'merr_'          # mean error; the median is chunky on 2 cm bins

    print(f'{len(D)} rows, {D.groupby(["mouse","day"]).ngroups} sessions')
    print(D.groupby('pop').agg(n=('mouse', 'size'), cells=('n_cells', 'median')).to_string())


    def wil(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return wilcoxon(a[m], b[m])[1] if m.sum() > 5 else np.nan


    # ------------------------------------------------------- the train x test matrix
    print('\n=== train x test matrix (mean circular error, cm; chance = 50) ===')
    print(f'{"pop":5s} {"n":>3s} {"A->A":>7s} {"A->N":>7s} {"N->A":>7s} {"N->N":>7s} '
          f'{"shufA":>7s} {"p(AA vs NN)":>12s} {"p(NN vs AN)":>12s}')
    for p in POPS:
        d = D[D['pop'] == p]
        v = {k: d[M + k].values for k in ('AA', 'AN', 'NA', 'NN')}
        print(f'{p:5s} {len(d):3d} ' + ' '.join(f'{np.nanmedian(v[k]):7.2f}'
              for k in ('AA', 'AN', 'NA', 'NN')) +
              f' {np.nanmedian(d.err_AA_shuf):7.1f} {wil(v["AA"], v["NN"]):12.3g}'
              f' {wil(v["NN"], v["AN"]):12.3g}')

    print('\n=== what the rate-matching control is worth ===')
    print(f'{"pop":5s} {"AA matched":>11s} {"AA raw":>8s} {"NN matched":>11s} {"NN raw":>8s}'
          f' {"gap matched":>12s} {"gap raw":>9s}')
    for p in POPS:
        d = D[D['pop'] == p]
        gm = np.nanmedian(d.err_NN - d.err_AA)
        gr = np.nanmedian(d.err_NN_unmatched - d.err_AA_unmatched)
        print(f'{p:5s} {np.nanmedian(d.err_AA):11.2f} {np.nanmedian(d.err_AA_unmatched):8.2f} '
              f'{np.nanmedian(d.err_NN):11.2f} {np.nanmedian(d.err_NN_unmatched):8.2f} '
              f'{gm:12.2f} {gr:9.2f}')

    print('\n=== within-run vs pooled decoding (is a non-anchored map drifting?) ===')
    print(f'{"pop":5s} {"N->N pooled":>12s} {"N within-run":>13s} {"gain":>7s} {"p":>10s}'
          f' {"A->A pooled":>12s} {"A within-run":>13s} {"gain":>7s}')
    for p in POPS:
        d = D[D['pop'] == p]
        if 'within_run_merr_N' not in d:
            continue
        gN = d[M + 'NN'].values - d.within_run_merr_N.values
        gA = d[M + 'AA'].values - d.within_run_merr_A.values
        print(f'{p:5s} {np.nanmedian(d[M+"NN"]):12.2f} {np.nanmedian(d.within_run_merr_N):13.2f} '
              f'{np.nanmedian(gN):7.2f} {wil(d[M+"NN"].values, d.within_run_merr_N.values):10.3g}'
              f' {np.nanmedian(d[M+"AA"]):12.2f} {np.nanmedian(d.within_run_merr_A):13.2f} '
              f'{np.nanmedian(gA):7.2f}')

    print('\n=== trial type and outcome (decoding within each state) ===')
    for field, vals, lab in (('type', ['b', 'nb'], ('cued', 'uncued')),
                             ('performance', ['hit', 'try'], ('hit', 'miss'))):
        print(f'\n  -- {field} --')
        print(f'  {"pop":5s} ' + ' '.join(f'{l+" "+s:>12s}' for l in lab for s in ('A', 'N')) +
              f' {"p(A: "+lab[0]+" vs "+lab[1]+")":>20s}')
        for p in POPS:
            d = D[D['pop'] == p]
            cols = [f'{M}{field}_{v}_{s}' for v in vals for s in ('A', 'N')]
            if not all(c in d for c in cols):
                continue
            meds = [np.nanmedian(d[c]) if c in d else np.nan for c in cols]
            pa = wil(d[f'{M}{field}_{vals[0]}_A'].values, d[f'{M}{field}_{vals[1]}_A'].values) \
                if f'{M}{field}_{vals[1]}_A' in d else np.nan
            print(f'  {p:5s} ' + ' '.join(f'{m:12.2f}' for m in meds) + f' {pa:20.3g}')

    print('\n=== controls: speed matching, and cell-count-matched GC vs NGS ===')
    print(f'{"pop":5s} {"AA":>7s} {"AA spd-m":>9s} {"NN":>7s} {"NN spd-m":>9s} '
          f'{"gap":>6s} {"gap spd-m":>10s}')
    for p_ in POPS:
        d = D[D['pop'] == p_]
        if 'merr_AA_spdmatched' not in d:
            continue
        g = np.nanmedian(d[M+'NN'] - d[M+'AA'])
        gs = np.nanmedian(d.merr_NN_spdmatched - d.merr_AA_spdmatched)
        print(f'{p_:5s} {np.nanmedian(d[M+"AA"]):7.2f} {np.nanmedian(d.merr_AA_spdmatched):9.2f} '
              f'{np.nanmedian(d[M+"NN"]):7.2f} {np.nanmedian(d.merr_NN_spdmatched):9.2f} '
              f'{g:6.2f} {gs:10.2f}')

    if 'merr_AA_cellmatched' in D:
        g = D[(D['pop'] == 'GC') & D.merr_AA_cellmatched.notna()]
        n = D[(D['pop'] == 'NGS') & D.merr_AA_cellmatched.notna()]
        j = g.merge(n, on=['mouse', 'day'], suffixes=('_gc', '_ng'))
        if len(j):
            print(f'\n  cell-count-matched GC vs NGS ({len(j)} sessions, '
                  f'{int(j.n_cells_matched_gc.median())} cells each):')
            print(f'  {"":10s} {"GC":>8s} {"NGS":>8s} {"p":>10s}')
            for k in ('AA', 'AN', 'NA', 'NN'):
                a = j[f'merr_{k}_cellmatched_gc'].values
                b = j[f'merr_{k}_cellmatched_ng'].values
                print(f'  {k:10s} {np.nanmedian(a):8.2f} {np.nanmedian(b):8.2f} {wil(a, b):10.3g}')
            print(f'  UNMATCHED for comparison: GC {np.nanmedian(j.merr_AA_gc):.1f} vs '
                  f'NGS {np.nanmedian(j.merr_AA_ng):.1f} cm on '
                  f'{int(j.n_cells_gc.median())} vs {int(j.n_cells_ng.median())} cells')

    # ------------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.4), gridspec_kw=dict(wspace=.34))
    for ax, p in zip(axes, POPS):
        d = D[D['pop'] == p]
        keys = ('AA', 'AN', 'NA', 'NN')
        labs = ('A→A', 'A→N', 'N→A', 'N→N')
        cols = (ANCH, '0.6', '0.6', NONANCH)
        for i, (k, c) in enumerate(zip(keys, cols)):
            v = d[M + k].dropna().values
            ax.scatter(np.full(len(v), i) + np.random.uniform(-.13, .13, len(v)), v,
                       s=8, color=c, alpha=.45, zorder=2, linewidths=0)
            ax.plot([i - .3, i + .3], [np.median(v)] * 2, color='k', lw=2, zorder=3)
        ax.axhline(CHANCE, color='0.5', ls='--', lw=1, zorder=1)
        ax.text(3.45, CHANCE - 1.5, 'chance', fontsize=6.5, color='0.45', ha='right', va='top')
        ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8)
        ax.set_ylim(0, 56)
        ax.set_title(f'{p}  (n={len(d)} sessions,\nmedian {int(d.n_cells.median())} cells)',
                     fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel('mean circular error (cm)', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Position decoding by anchoring state (train → test)', fontsize=11, y=1.03)
    plt.savefig(_configured_file("decoding_by_anchoring_pdf", root=FIG), dpi=200, bbox_inches='tight')
    print('\nsaved', _configured_file("decoding_by_anchoring_pdf", root=FIG))


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    block_7()
    block_9()

if __name__ == "__main__":
    main()
