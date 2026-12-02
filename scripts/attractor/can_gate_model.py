"""A continuous attractor with a gated landmark correction, simulated.

THE QUESTION. Figure 9 proposes that the anchoring state is the gain on a
landmark correction and not a change in the entorhinal circuit. That account
has to produce, from one parameter, four things measured separately: fields
that recur or do not; slow gamma up and fast gamma down with the difference
crossing zero at a fixed frequency; theta-fast coupling weakening while
theta-slow does not; and spike timing that does not move at all. This builds
the circuit and asks whether it does.

WHAT IS IMPOSED AND WHAT IS NOT. Imposed: the architecture, the two inhibitory
delays, and the gate, which scales ONLY the error population's drive onto the
attractor. Not imposed: any gamma amplitude, any coupling strength, any
preferred phase, any crossover frequency. Those are read out of the simulated
field potential afterwards with the estimators used on the recordings.

THE ARCHITECTURE.

    landmark phase --(delay)--> [error ring + fast global I] --(gate)--> [CAN
                                       ^                                  ring
                                       |                                  + slow
                                       +--- subtractive prediction --------+ global I]

Three things took several rebuilds to get right and are worth stating, because
each is a claim about what the circuit has to be like:

  1. THE BUMP LIVES IN A SLOW SYNAPTIC VARIABLE (60 ms, NMDA-like). A gamma
     rhythm strong enough to see in the field potential silences the network
     once a cycle, and a bump held in the firing rate alone has to re-form
     from noise each time -- at a random phase. Held in a slow synapse it
     survives its own rhythm. Without this the attractor dissolves whenever
     the oscillator is strong enough to measure.
  2. THE RHYTHM COMES FROM A GLOBAL INHIBITORY POOL WITH A DELAY, not from
     structured inhibition. Inhibition broad and strong enough to generate
     PING is also broad enough to flatten a Mexican hat; a global pool acts
     only on the uniform mode, so it sharpens the bump instead of erasing it,
     and the delay fixes the frequency at a circuit constant. 7 ms gives 42 Hz
     and 2 ms gives 86 Hz, measured.
  3. PATH INTEGRATION IS AN EXACT (SPECTRAL) TRANSLATION. A finite-difference
     advection diffuses the bump away within a lap, and the gate-shut
     condition then has no attractor left to be wrong about.

The error population receives a bump at the phase the landmark implies and a
subtractive, low-passed copy of the attractor. When the attractor sits where
the landmark says, the two cancel and it falls silent -- so the fast-gamma
generator is driven by MISMATCH, not by whether landmarks are present. That is
why opening the gate, the state in which landmarks are used, should LOWER fast
gamma. The landmark input itself arrives in both states.

RESULTS. Five of the measured results come out, three do not, and one of the
five is a prediction the model made first and the recordings then confirmed.
Read both lists before using this for anything.

REPRODUCED, with a healthy bump in BOTH states (population vector 0.70 and
0.68, so the gate-shut condition is a path-integrating attractor and not a
dead network):

  anchoring      lap-to-lap rate-map correlation +0.99 with the gate open
                 against -0.06 with it shut; mean |mismatch| 10 deg against
                 86, where 86 is the value for a phase drawn uniformly. The
                 phase is RE-DRAWN each lap rather than displaced to a
                 consistent offset -- what the drift test found, and what no
                 displaced-map account gives.
  slow gamma     UP when the gate opens, +0.228 log10 at 42 Hz (data +0.105 z)
  fast gamma     DOWN when the gate opens, -0.295 log10 at 86 Hz (data -0.108)
  theta-fast     coupling FALLS when the gate opens, -58.6% (data -15.9%).
                 Right sign, roughly four times too large.
  THE PREDICTION within the gate-shut state, fast-gamma amplitude scales with
                 the instantaneous |mismatch|. Tested in the recordings by
                 gamma_vs_decode_error.py: partial r = +0.032 over 41 sessions
                 and 133,583 bins, positive in 35 of 41, p = 1.4e-07, and
                 ABSENT in the slow band (19 of 41, p = 0.58). The model
                 generated this before it was looked for.

NOT REPRODUCED:

  theta-slow coupling  the model has it rise 105% when the gate opens; the
                       recordings have it unchanged (-7.9%, p = 0.71). It
                       rises because the slow pool inherits its theta
                       modulation through the bump, so a better-formed bump is
                       more deeply modulated. Giving the pool its own septal
                       theta, which is anatomically real, moves it only from
                       +105% to +84% and was left out.
  theta-speed decoupling  absent (slope 0.049 against 0.048). Theta here is an
                       imposed septal drive the network barely contributes to,
                       so nothing can change its speed gain. Architectural.
  spike-field invariances  cannot be scored: the surrogate spikes are drawn
                       from the population sum, which carries no gamma
                       structure, so PPC is zero in both states. The model is
                       therefore silent on Figures S10 and S11, which are
                       among the strongest constraints on the account.

WHAT MADE THE DIFFERENCE, beyond the three architectural facts below: the fast
band needs an ASYNCHRONOUS BACKGROUND that is not theta-gated. With the error
signal theta-gated and nothing else in the band, the residual when the gate is
open is pure theta-locked error and coupling goes UP. With a background, the
error collapses and the background becomes the larger share of what is left,
so coupling falls while the timing never moves.

NOT YET READY TO REPLACE FIGURE 8: theta-slow coupling goes the wrong way and
the spike-timing invariances cannot be checked at all.

Writes can_gate_model.pdf and prints every measured quantity.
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
    # the blocks are NBLOCK laps each BY CONSTRUCTION; thirds of the
    # recorded lap count are not the same thing, because the number of
    # laps actually run depends on the speed profile and falls short of
    # NLAP. Taking thirds put the boundary nine laps early and made the
    # state look as though it persisted after the gate shut.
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
