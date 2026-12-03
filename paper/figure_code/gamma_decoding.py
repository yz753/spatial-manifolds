"""Draw gamma/decoding comparisons from saved statistics."""
from spatial_manifolds.common import paths as _paths
from spatial_manifolds.common.config import file_path as _configured_file
from spatial_manifolds.statistics.results import read_value
import numpy as np
import pandas as pd
FIG = str(_paths.WORK_ROOT)
OUT_CSV = _configured_file('lfp_gamma_vs_decode_error_csv', root=_paths.DATA_ROOT)

def draw():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['pdf.fonttype'] = 42
    R = pd.read_csv(OUT_CSV)
    FAST_C, SLOW_C = '#e8701a', '#2f7d32'
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    rng = np.random.default_rng(0)

    ax = axes[0]
    cols = [('r_fast_non', 'fast\nnon-anch', FAST_C),
            ('r_fast_anch', 'fast\nanchored', FAST_C),
            ('r_slow_non', 'slow\nnon-anch', SLOW_C),
            ('r_slow_anch', 'slow\nanchored', SLOW_C)]
    for i, (c, lab, col) in enumerate(cols):
        v = R[c].dropna()
        ax.scatter(i + rng.uniform(-.16, .16, len(v)), v, s=7, color=col,
                   alpha=.45, lw=0)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color='k',
                    marker='_', ms=13, lw=1.4, capsize=3, zorder=4)
        p_ = read_value('gamma_decoding', 'drawing_'+c)
        ax.annotate(f'{p_:.0e}'.replace('e-0', 'e-') if p_ < .01 else f'{p_:.2f}',
                    (i, .99), xycoords=('data', 'axes fraction'), ha='center',
                    va='top', fontsize=6,
                    color='#8a1c1c' if p_ < .05 else '0.5')
    ax.axhline(0, color='k', lw=1, ls='--')
    ax.set_xticks(range(4)); ax.set_xticklabels([c[1] for c in cols], fontsize=6.5)
    ax.set_ylabel('partial r, gamma against |decode error|', fontsize=7.5)
    ax.set_title('fast gamma tracks the mismatch;\nslow gamma does not',
                 fontsize=8, loc='left')
    ax.tick_params(labelsize=7); ax.spines[['top', 'right']].set_visible(False)

    ax = axes[1]
    ax.scatter(R.err_non, R.r_fast_non, s=13, color=FAST_C, alpha=.75, lw=0)
    ax.axhline(0, color='k', lw=1, ls='--')
    rho, p_ = read_value('gamma_decoding', 'dose_response')
    ax.set_xlabel('mean |decode error|, non-anchored (cm)', fontsize=7.5)
    ax.set_ylabel('partial r, fast gamma', fontsize=7.5)
    ax.set_title(f'no dose-response across sessions\n'
                 f'(rho = {rho:+.2f}, p = {p_:.2f})', fontsize=8, loc='left')
    ax.tick_params(labelsize=7); ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    out = _configured_file("gamma_vs_decode_error_pdf", root=FIG)
    fig.savefig(out, dpi=300, bbox_inches='tight')
    print(f'wrote {out}')

if __name__ == '__main__':
    draw()
