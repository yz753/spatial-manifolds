"""Simulate two feedback loops to test how delays affect gamma frequency and coupling.
This illustrative model is not fitted to the recordings.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from spatial_manifolds.attractor.two_loop import session, spec

matplotlib.use('Agg')

plt.rcParams['font.family'] = 'Arial'

plt.rcParams['pdf.fonttype'] = 42

FIG = str(_paths.WORK_ROOT)

OUT = _configured_file("fig8b_two_loop_dummy_pdf", root=FIG)

SLOW = '#2b6cb0'; FAST = '#c04744'

SLOW = '#2b6cb0'; FAST = '#c04744'

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    # 26 simulated sessions, matching the real n. Loop gains vary INDEPENDENTLY
    # between sessions and between states -- no shared budget, no seesaw.
    A_anch, A_non, B_anch, B_non = [], [], [], []
    S_anch, S_non = [], []
    for s in range(26):
        gA = 1.0 * np.exp(rng.normal(0, .18))
        gB = 1.0 * np.exp(rng.normal(0, .18))
        # engaged: return loop up, local loop down; each by its own amount
        la, lb = np.exp(rng.normal(0, .10)), np.exp(rng.normal(0, .10))
        l_anch, x_a, x_b = session(gA * 0.78 * la, gB * 1.30 * lb, rng)
        l_non, _, _ = session(gA * 1.22 * la, gB * 0.80 * lb, rng)
        f, za = spec(l_anch); _, zn = spec(l_non)
        S_anch.append(za); S_non.append(zn)
    S_anch, S_non = np.array(S_anch), np.array(S_non)
    D = S_anch - S_non
    md = D.mean(0)

    bs = (f >= 30) & (f <= 48); bf = (f >= 60) & (f <= 100)
    slow_d = D[:, bs].mean(1); fast_d = D[:, bf].mean(1)
    g = (f >= 25) & (f <= 110)
    pk_a = f[g][np.argmax(S_anch.mean(0)[g] - np.polyval(
        np.polyfit(f[g], S_anch.mean(0)[g], 1), f[g]))]
    pk_n = f[g][np.argmax(S_non.mean(0)[g] - np.polyval(
        np.polyfit(f[g], S_non.mean(0)[g], 1), f[g]))]
    sgn = np.sign(md[g]); ix = np.where(np.diff(sgn) != 0)[0]
    cross = f[g][ix[0] + 1] if len(ix) else np.nan
    from scipy.stats import spearmanr, wilcoxon
    rho, pr = spearmanr(slow_d, fast_d)

    print('CHECK 1  does the difference reverse sign across gamma?')
    print(f'   slow gamma (30-48)  {slow_d.mean():+.3f}  p = {wilcoxon(slow_d).pvalue:.3g}')
    print(f'   fast gamma (60-100) {fast_d.mean():+.3f}  p = {wilcoxon(fast_d).pvalue:.3g}')
    print(f'   -> {"YES, opposite signs" if slow_d.mean()*fast_d.mean()<0 else "NO"}')
    print('\nCHECK 2  where does the crossing sit relative to the peaks?')
    print(f'   peak anchored {pk_a:.0f} Hz, peak non-anchored {pk_n:.0f} Hz, '
          f'shift {pk_a-pk_n:+.0f} Hz')
    print(f'   zero crossing {cross:.0f} Hz  '
          f'(below both peaks by {cross-pk_a:+.0f} / {cross-pk_n:+.0f} Hz)')
    print(f'   real data: peaks 60.7 / 63.5 Hz, shift -2.8 Hz (n.s.), '
          f'crossing 44.9 Hz, -15.8 / -18.6 Hz below')
    print('\nCHECK 3  are the two band changes uncorrelated across sessions?')
    print(f'   Spearman rho = {rho:+.2f}, p = {pr:.2g}   '
          f'(real data: rho = -0.08, p = 0.70)')

    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.0))
    ax[0].plot(f, S_anch.mean(0), color='#1a6b3c', lw=1.4, label='engaged')
    ax[0].plot(f, S_non.mean(0), color='#8a1c1c', lw=1.4, label='disengaged')
    ax[0].set_xlabel('Frequency (Hz)', fontsize=8)
    ax[0].set_ylabel('whitened power (z)', fontsize=8)
    ax[0].legend(fontsize=7, frameon=False); ax[0].set_xlim(2, 130)
    ax[0].set_title('two loops, frequencies emergent from delay',
                    fontsize=8, loc='left', color='0.25')
    ax[1].axhline(0, color='0.6', lw=.8)
    ax[1].fill_between(f, md, 0, where=md > 0, color=SLOW, alpha=.35, lw=0)
    ax[1].fill_between(f, md, 0, where=md < 0, color=FAST, alpha=.35, lw=0)
    ax[1].plot(f, md, color='0.2', lw=1.2)
    ax[1].axvline(cross, color='0.3', ls='--', lw=.9)
    ax[1].text(cross + 2, ax[1].get_ylim()[1] * .8, f'{cross:.0f} Hz', fontsize=7)
    ax[1].set_xlabel('Frequency (Hz)', fontsize=8); ax[1].set_xlim(2, 130)
    ax[1].set_ylabel('engaged − disengaged', fontsize=8)
    ax[1].set_title('the sign reversal, with nothing fitted',
                    fontsize=8, loc='left', color='0.25')
    for a in ax:
        a.tick_params(labelsize=7); a.spines[['top', 'right']].set_visible(False)
    plt.tight_layout(); plt.savefig(OUT, dpi=200, bbox_inches='tight'); plt.close()
    print(f'\nwrote {OUT}')
