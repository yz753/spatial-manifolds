"""Simulate a ring attractor with gated landmark correction and theta/gamma activity.
The model does not reproduce theta-slow-gamma coupling or theta-speed decoupling;
its surrogate spikes cannot test spike-field timing invariance.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from spatial_manifolds.attractor.ring_model import DT, G_OPEN, N, analyse, bump_excess, lap_spectra, population_state, ratemap, run, run_blocks, th

matplotlib.use('Agg')

plt.rcParams['font.family'] = 'Arial'

plt.rcParams['pdf.fonttype'] = 42

FIG = str(_paths.WORK_ROOT)

OUT = _configured_file("can_gate_model_pdf", root=FIG)

ANCH_C, NON_C = '#a8559e', '#3f9b8f'

SLOW_C, FAST_C, THETA_C = '#2f7d32', '#e8701a', '#7b4173'

if __name__ == '__main__':
    print('simulating two states ...', flush=True)
    S = {True: run(G_OPEN, 0), False: run(0.0, 0)}
    A = {k: analyse(v) for k, v in S.items()}
    o, s_ = A[True], A[False]

    print('\n=== 1. does the field recur? ================================')
    for anch in (True, False):
        M = ratemap(S[anch], N // 4)
        C = np.corrcoef(np.nan_to_num(M))
        iu = np.triu_indices(len(M), 1)
        pv = np.mean(np.abs((S[anch]['rE'] * np.exp(1j * th)).sum(1))
                     / np.maximum(S[anch]['rE'].sum(1), 1e-9))
        print(f'  gate {"OPEN " if anch else "SHUT "}: lap-to-lap map r '
              f'{C[iu].mean():+.3f}   |mismatch| '
              f'{np.degrees(S[anch]["mism"]).mean():5.1f} deg   bump {pv:.3f}')
        S[anch]['_map'] = M

    print('  -- the same measure the recordings use (phase-shuffle excess):')
    _rng = np.random.default_rng(1)
    BX = {}
    for anch in (True, False):
        ob, nu = bump_excess(S[anch]['rE'], _rng)
        BX[anch] = (ob, nu)
        print(f'     gate {"OPEN " if anch else "SHUT "}: PV {ob:.3f}  '
              f'shuffled {nu:.3f}  excess {ob - nu:+.4f}')
    print(f'     the model keeps '
          f'{100 * (BX[False][0] - BX[False][1]) / (BX[True][0] - BX[True][1]):.0f}'
          f'% of the bump with the gate shut')

    # one continuous session with the gate closing halfway, passed through the
    # recordings' own anchoring classifier, so B and C can be read against
    # Figure 1 rather than against each other
    print('\n=== 1b. the population state, as Figure 1 measures it =======')
    NBLOCK = 33          # ~100 laps, as a recorded session has
    RS, SCHED = run_blocks(nblock=NBLOCK)
    PSW = population_state(RS)
    _n = PSW['labels'].shape[1]
    # Gate blocks span NBLOCK laps; actual lap counts may fall short of NLAP.
    _edge = [min(NBLOCK, _n), min(2 * NBLOCK, _n)]
    _open = np.zeros(_n, bool); _open[_edge[0]:_edge[1]] = True
    _use = ~np.isnan(PSW['labels']).all(1)
    _bi = int(np.where(_use)[0][int(np.argmax(PSW['pc1_load']))])
    print(f'  {PSW["labels"].shape[0]} units, {_n} laps, gate open on laps '
          f'{_edge[0]}-{_edge[1] - 1}')
    print(f'  anchored fraction  open {np.nanmean(PSW["labels"][:, _open]):.2f}'
          f'  shut {np.nanmean(PSW["labels"][:, ~_open]):.2f}')
    print(f'  PC1 positive on {(PSW["pc1"][_open] > 0).sum()}/{_open.sum()} '
          f'open and {(PSW["pc1"][~_open] > 0).sum()}/{(~_open).sum()} shut laps',
          flush=True)
    SW = dict(sw_map=PSW['maps'][_bi], sw_labels=PSW['labels'],
              sw_pc1=PSW['pc1'], sw_load=PSW['pc1_load'],
              sw_edges=np.array(_edge))

    # the same summary the recordings get: whitened spectrum with the mean
    # removed, and each frequency z-scored across laps and averaged by state
    _fl, _Lo = lap_spectra(S[True])
    _, _Ls = lap_spectra(S[False])
    _All = np.vstack([_Lo, _Ls])
    _ok = (_fl >= 2) & (_fl <= 120)
    _Z = (_All - _All.mean(0)) / (_All.std(0) + 1e-12)
    _w = _All.mean(0) * 0
    _wo = _Lo.mean(0) + np.log10(np.maximum(_fl, 1e-9))
    _ws = _Ls.mean(0) + np.log10(np.maximum(_fl, 1e-9))
    _mu = np.concatenate([_wo[_ok], _ws[_ok]]).mean()
    SP = dict(sp_f=_fl[_ok], rel_open=(_wo - _mu)[_ok],
              rel_shut=(_ws - _mu)[_ok],
              z_open=_Z[:len(_Lo)].mean(0)[_ok],
              z_shut=_Z[len(_Lo):].mean(0)[_ok])
    print(f'  per-lap spectra: {len(_Lo)} open laps, {len(_Ls)} shut')

    print('\n=== 2. the field potential ==================================')
    for nm in ('theta', 'slow', 'fast'):
        print(f'  {nm:<6} log10 power  open {o[nm]:+.3f}  shut {s_[nm]:+.3f}  '
              f'open - shut {o[nm] - s_[nm]:+.3f}')
    f = o['f']
    d = np.log10(o['P']) - np.log10(s_['P'])
    m = (f >= 20) & (f <= 120)
    sgn = np.sign(d[m])
    cr = f[m][np.where(np.diff(sgn) != 0)[0]]
    print('  difference crosses zero at ' +
          (', '.join(f'{c:.0f}' for c in cr) + ' Hz' if len(cr) else 'nowhere')
          + ' (20-120 Hz)')

    print('\n=== 3. coupling and spike timing ============================')
    for nm in ('slow', 'fast'):
        print(f'  theta-{nm:<5} MI  open {o[f"mi_{nm}"]:.5f}  '
              f'shut {s_[f"mi_{nm}"]:.5f}  '
              f'{100 * (o[f"mi_{nm}"] - s_[f"mi_{nm}"]) / s_[f"mi_{nm}"]:+.1f}%')
    for nm in ('slow', 'fast'):
        print(f'  {nm:<5} PPC open {o[f"ppc_{nm}"]:.4f} shut {s_[f"ppc_{nm}"]:.4f}'
              f'   theta phase of band peak: open {o[f"thphase_{nm}"]:.0f}, '
              f'shut {s_[f"thphase_{nm}"]:.0f} deg')

    print('\n=== 4. theta against running speed ==========================')
    print(f'  slope  open {o["theta_speed"]:.4f}   shut {s_["theta_speed"]:.4f}')

    print('\n=== 5. the prediction: fast gamma against mismatch ==========')
    r = S[False]
    step = int(round((1 / DT) / 500))
    af = s_['amp_fast'][::step][:len(r['mism'])]
    rho = float(np.corrcoef(r['mism'], af)[0, 1])
    q = np.quantile(r['mism'], np.linspace(0, 1, 11))
    dec = [af[(r['mism'] >= q[i]) & (r['mism'] < q[i + 1])].mean() for i in range(10)]
    print(f'  within the SHUT state, r(|mismatch|, fast-gamma amplitude) '
          f'= {rho:+.3f}')
    print('  by decile: ' + ' '.join(f'{v:.3f}' for v in dec))
    np.savez_compressed(_configured_file('can_gate_model_npz', root=FIG), f=f, d=d,
                        P_open=o['P'], P_shut=s_['P'],
                        map_open=S[True]['_map'], map_shut=S[False]['_map'],
                        mism=r['mism'], ampfast=af, dec=np.array(dec),
                        bump_open=np.array(BX[True]),
                        bump_shut=np.array(BX[False]), **SP, **SW)
    print('\nwrote can_gate_model.npz')

def draw():
    """The figure, from the cached run."""
    z = np.load(_configured_file('can_gate_model_npz', root=FIG))
    fig = plt.figure(figsize=(8.6, 4.5))
    gs = fig.add_gridspec(2, 3, hspace=.62, wspace=.38, left=.07, right=.98,
                          top=.90, bottom=.11)

    for j, (key, nm, col) in enumerate(((('map_open'), 'gate OPEN', ANCH_C),
                                        (('map_shut'), 'gate SHUT', NON_C))):
        ax = fig.add_subplot(gs[j, 0])
        M = z[key]
        ax.imshow(M / np.nanmax(M), aspect='auto', cmap='viridis',
                  interpolation='nearest', origin='upper')
        ax.set_xticks([0, M.shape[1] - 1]); ax.set_xticklabels(['0', 'grid period'],
                                                              fontsize=6)
        ax.set_ylabel('lap', fontsize=7.5)
        ax.set_title(nm, fontsize=8, color=col, loc='left')
        ax.tick_params(labelsize=6.5)
        if j == 0:
            ax.text(-.30, 1.12, 'A', transform=ax.transAxes, fontsize=10,
                    weight='bold', va='bottom')

    ax = fig.add_subplot(gs[0, 1])
    ax.semilogy(z['f'], z['P_open'], color=ANCH_C, lw=1.1, label='open')
    ax.semilogy(z['f'], z['P_shut'], color=NON_C, lw=1.1, label='shut')
    ax.set_xlim(2, 120); ax.set_xlabel('frequency (Hz)', fontsize=7.5)
    ax.set_ylabel('power', fontsize=7.5)
    ax.legend(fontsize=6, frameon=False)
    ax.set_title('the two states as spectra', fontsize=8, loc='left')
    ax.tick_params(labelsize=6.5); ax.spines[['top', 'right']].set_visible(False)
    ax.text(-.26, 1.12, 'B', transform=ax.transAxes, fontsize=10, weight='bold',
            va='bottom')

    ax = fig.add_subplot(gs[1, 1])
    ax.axhline(0, color='0.6', lw=.8, ls=':')
    ax.axvspan(30, 48, color='#2f7d32', alpha=.10, lw=0)
    ax.axvspan(60, 100, color='#e8701a', alpha=.10, lw=0)
    ax.plot(z['f'], z['d'], color='0.25', lw=.9)
    ax.set_xlim(2, 120); ax.set_ylim(-.6, .6)
    ax.set_xlabel('frequency (Hz)', fontsize=7.5)
    ax.set_ylabel('open $-$ shut (log10)', fontsize=7.5)
    ax.set_title('slow band up, fast band down', fontsize=8, loc='left')
    ax.tick_params(labelsize=6.5); ax.spines[['top', 'right']].set_visible(False)
    ax.text(-.26, 1.12, 'C', transform=ax.transAxes, fontsize=10, weight='bold',
            va='bottom')

    ax = fig.add_subplot(gs[0, 2])
    f, d = z['f'], z['d']
    vals = [d[(f >= lo) & (f < hi)].mean() for lo, hi in ((6, 10), (30, 48), (60, 100))]
    ax.bar(range(3), vals, .62, color=[THETA_C, SLOW_C, FAST_C], lw=0)
    ax.axhline(0, color='0.3', lw=.9)
    ax.set_xticks(range(3)); ax.set_xticklabels(['theta', 'slow \u03b3', 'fast \u03b3'],
                                                fontsize=7)
    ax.set_ylabel('open $-$ shut (log10)', fontsize=7.5)
    ax.set_title('the model, by band', fontsize=8, loc='left')
    ax.tick_params(labelsize=6.5); ax.spines[['top', 'right']].set_visible(False)
    ax.text(-.30, 1.12, 'D', transform=ax.transAxes, fontsize=10, weight='bold',
            va='bottom')

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(range(1, 11), z['dec'], color=FAST_C, marker='o', ms=3, lw=1.2)
    ax.set_xlabel('decile of |mismatch|, gate shut', fontsize=7.5)
    ax.set_ylabel('fast-\u03b3 amplitude', fontsize=7.5)
    ax.set_title('the prediction to test in the data', fontsize=8, loc='left')
    ax.tick_params(labelsize=6.5); ax.spines[['top', 'right']].set_visible(False)
    ax.text(-.30, 1.12, 'E', transform=ax.transAxes, fontsize=10, weight='bold',
            va='bottom')

    fig.savefig(OUT, dpi=300, bbox_inches='tight')
    print(f'wrote {OUT}')

if __name__ == '__main__':
    draw()      # defined below main, so it is called once the module is whole
