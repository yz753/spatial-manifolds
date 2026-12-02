"""Simulate a two-dimensional grid attractor with gated landmark correction in open field and VR."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import numpy as np
from scipy.signal import hilbert, welch
from spatial_manifolds.attractor.sheet_model import DT, F_EE, G_OPEN, _NSC, _W, lfp_of, ratemaps_2d, run

FIG = str(_paths.WORK_ROOT)

OUT = (_configured_file('can_gate_model_2d_npz', root=FIG) if _NSC == 1.0 else
       _configured_file('can_gate_model_2d_noisy_npz', root=FIG))

WF_F = np.fft.fft2(_W) * F_EE

if __name__ == '__main__':
    from spatial_manifolds.attractor import ring_model as CGM
    from spatial_manifolds.grid.scores import GridScorer

    print('foraging, for the rate maps ...', flush=True)
    W = run(G_OPEN, seed=1, walk=True, dur=240.0)
    MAPS = ratemaps_2d(W, nbin=30)
    _sc = GridScorer(30, ((0, 1), (0, 1)),
                     list(zip([0.2] * 10, np.linspace(0.4, 1.0, 10))))
    GS = np.array([_sc.get_scores(MAPS[k])[0] for k in range(len(MAPS))])
    print(f'  grid score: median {np.nanmedian(GS):.2f}, '
          f'{100 * np.nanmean(GS > 0.4):.0f}% above 0.4', flush=True)

    print('the track, in blocks of non-anchored / anchored / non-anchored ...',
          flush=True)
    NBLOCK = 33          # ~100 laps, as a recorded session has
    SCHED = np.r_[np.zeros(NBLOCK), np.full(NBLOCK, G_OPEN), np.zeros(NBLOCK)]
    R = run(G_OPEN, seed=0, schedule=SCHED, nlap=3 * NBLOCK)
    lap = R['lap']
    OPENLAP = (lap >= NBLOCK) & (lap < 2 * NBLOCK)
    print(f'  {int(lap.max()) + 1} laps; mean |mismatch| open '
          f'{np.degrees(R["mism"][OPENLAP].mean()):.0f} deg, shut '
          f'{np.degrees(R["mism"][~OPENLAP].mean()):.0f} deg', flush=True)

    PSW = CGM.population_state(R)
    _n = PSW['labels'].shape[1]
    # Gate blocks span NBLOCK laps; actual lap counts may fall short of NLAP.
    _edge = [min(NBLOCK, _n), min(2 * NBLOCK, _n)]
    _open = np.zeros(_n, bool); _open[_edge[0]:_edge[1]] = True
    _use = ~np.isnan(PSW['labels']).all(1)
    _bi = int(np.where(_use)[0][int(np.argmax(PSW['pc1_load']))])
    print(f'  anchored fraction  open {np.nanmean(PSW["labels"][:, _open]):.2f}'
          f'  shut {np.nanmean(PSW["labels"][:, ~_open]):.2f}')
    print(f'  PC1 positive on {(PSW["pc1"][_open] > 0).sum()}/{_open.sum()} '
          f'open and {(PSW["pc1"][~_open] > 0).sum()}/{(~_open).sum()} shut',
          flush=True)

    # the two states are the two halves of the one session
    lfp = lfp_of(R)
    lf = np.repeat(lap, 4)[:len(lfp)]
    LFOPEN = (lf >= NBLOCK) & (lf < 2 * NBLOCK)
    SP = {}
    for nm, msk in (('open', LFOPEN), ('shut', ~LFOPEN)):
        f, P = welch(lfp[msk], fs=1 / DT, nperseg=4096)
        SP[f'P_{nm}'] = P
        for b, lo, hi in (('theta', 6, 10), ('slow', 30, 48), ('fast', 60, 100)):
            SP[f'{b}_{nm}'] = float(np.log10(P[(f >= lo) & (f < hi)]).mean())
    SP['f'] = f
    print('  log10 power, open - shut: ' + '  '.join(
        f'{b} {SP[f"{b}_open"] - SP[f"{b}_shut"]:+.3f}'
        for b in ('theta', 'slow', 'fast')), flush=True)

    # per-lap spectra, so the figure can be drawn as Figure 8E is
    L = []
    for Lp in range(int(lap.max()) + 1):
        seg = lfp[lf == Lp]
        if len(seg) < 2048:
            continue
        fl, Pl = welch(seg, fs=1 / DT, nperseg=2048)
        L.append((Lp, np.log10(Pl + 1e-30)))
    idx = np.array([a for a, _ in L]); A = np.stack([b for _, b in L])
    ok = (fl >= 2) & (fl <= 120)
    Zs = (A - A.mean(0)) / (A.std(0) + 1e-12)
    IO = (idx >= NBLOCK) & (idx < 2 * NBLOCK)
    wo = A[IO].mean(0) + np.log10(np.maximum(fl, 1e-9))
    ws = A[~IO].mean(0) + np.log10(np.maximum(fl, 1e-9))
    mu = np.concatenate([wo[ok], ws[ok]]).mean()
    MI, AMP = {}, {}
    ph_t = np.angle(hilbert(CGM.band(lfp, 5, 11)))
    for b, lo, hi in (('slow', 30, 48), ('fast', 60, 100)):
        a = np.abs(hilbert(CGM.band(lfp, lo, hi)))
        AMP[b] = a
        for nm, msk in (('open', LFOPEN), ('shut', ~LFOPEN)):
            MI[f'{b}_{nm}'] = CGM.tort_mi(ph_t[msk], a[msk])
        print(f'  theta-{b} MI open {MI[f"{b}_open"]:.5f} shut '
              f'{MI[f"{b}_shut"]:.5f}  '
              f'{100 * (MI[f"{b}_open"] - MI[f"{b}_shut"]) / MI[f"{b}_shut"]:+.1f}%',
              flush=True)
    for b in ('slow', 'fast'):
        for nm, msk in (('open', LFOPEN), ('shut', ~LFOPEN)):
            e = AMP[b][msk]
            pk = e > np.quantile(e, .9)
            MI[f'ph_{b}_{nm}'] = float(np.degrees(np.angle(
                np.mean(np.exp(1j * ph_t[msk][pk])))) % 360)
        print(f'  theta phase of the {b} peak: open '
              f'{MI[f"ph_{b}_open"]:.0f} deg  shut {MI[f"ph_{b}_shut"]:.0f} deg',
              flush=True)
    af = AMP['fast'][::4][:len(R['mism'])]
    shut = ~OPENLAP
    rho = float(np.corrcoef(R['mism'][shut], af[shut])[0, 1])
    q = np.quantile(R['mism'][shut], np.linspace(0, 1, 11))
    dec = [af[shut][(R['mism'][shut] >= q[i]) & (R['mism'][shut] < q[i + 1])].mean()
           for i in range(10)]
    print(f'  prediction, gate shut: r(|mismatch|, fast gamma) = {rho:+.3f}',
          flush=True)

    np.savez_compressed(
        OUT, maps=MAPS[::7], grid_score=GS[::7], gs_all=GS,
        sw_map=PSW['maps'][_bi], sw_labels=PSW['labels'], sw_pc1=PSW['pc1'],
        sw_load=PSW['pc1_load'], sw_edges=np.array(_edge),
        sp_f=fl[ok], rel_open=(wo - mu)[ok], rel_shut=(ws - mu)[ok],
        z_open=Zs[IO].mean(0)[ok], z_shut=Zs[~IO].mean(0)[ok],
        f=SP['f'], P_open=SP['P_open'], P_shut=SP['P_shut'],
        d=np.log10(SP['P_open']) - np.log10(SP['P_shut']),
        dec=np.array(dec), pred_r=rho,
        mi=np.array([MI['slow_open'], MI['slow_shut'],
                     MI['fast_open'], MI['fast_shut']]),
        ph=np.array([MI['ph_slow_open'], MI['ph_slow_shut'],
                     MI['ph_fast_open'], MI['ph_fast_shut']]),
        band_d=np.array([SP[f'{b}_open'] - SP[f'{b}_shut']
                         for b in ('theta', 'slow', 'fast')]))
    print(f'wrote {OUT}')
