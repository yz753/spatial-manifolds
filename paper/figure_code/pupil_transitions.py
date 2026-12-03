"""Draw pupil and gaze transitions from saved profiles and comparisons."""
import numpy as np
import matplotlib.pyplot as plt
from spatial_manifolds.common import paths as _paths
from spatial_manifolds.common.config import file_path as _configured_file
from spatial_manifolds.statistics.results import read_table
ANCH, NONANCH = '#9d5391', '#5f9ea0'
FIG = str(_paths.WORK_ROOT)
EA = _configured_file('eye_anchoring_2', root=_paths.DATA_ROOT)
z = np.load(_configured_file('pupil_transition_profiles', root=EA))
WIN, lags = int(z['window']), z['lags']
res = {state: ({col: z[state + '_' + col] for col in ('z_rad', 'z_dev')}, int(z[state + '_n']))
       for state in ('anchored', 'non-anchored')}
# ------------------------------------------------------------------ figure
reports = read_table('pupil_transitions')
fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.4), sharex=True,
                         gridspec_kw=dict(hspace=.14, wspace=.26))
MEAS = (('z_rad', 'z(pupil radius)', 'k'),
        ('z_dev', 'z(gaze deviation)', 'k'))
for r, (col, ylab, cline) in enumerate(MEAS):
    for c, (into, lab) in enumerate(((True, 'anchored'), (False, 'non-anchored'))):
        ax = axes[r, c]
        M, n_tr = res[lab]
        A = M[col]
        if A.size == 0:
            raise ValueError(f"No state-pure transitions into {lab}")
        m = np.nanmean(A, axis=0)
        se = np.nanstd(A, axis=0) / np.sqrt(np.sum(np.isfinite(A), axis=0))
        pre_c = NONANCH if into else ANCH          # state being left
        post_c = ANCH if into else NONANCH         # state being entered

        # highlight the two trial regions, drawn behind everything
        lo, hi = (-0.55, 0.62) if col == 'z_rad' else (-0.30, 0.42)
        ax.fill_between([-WIN, 0], lo, hi, color=pre_c, alpha=.13,
                        linewidth=0, edgecolor='none', zorder=0)
        ax.fill_between([0, WIN - 1], lo, hi, color=post_c, alpha=.13,
                        linewidth=0, edgecolor='none', zorder=0)
        ax.axvline(0, color='0.35', lw=1.1, ls='--', zorder=2)
        ax.axhline(0, color='0.75', lw=.8, zorder=1)

        ax.fill_between(lags, m - se, m + se, color=cline, alpha=.20,
                        linewidth=0, edgecolor='none', zorder=3)
        ax.plot(lags, m, color=cline, lw=1.5, zorder=4)
        ax.scatter(lags, m, s=11, color=cline, zorder=5)

        # paired test: mean of the WIN trials before vs after (both state-pure)
        pre = np.nanmean(A[:, :WIN], axis=1); post = np.nanmean(A[:, WIN:], axis=1)
        ok = np.isfinite(pre) & np.isfinite(post)
        if not ok.any():
            raise ValueError(f"No finite {col} transition contrasts into {lab}")
        p = reports[(reports.state == lab) & (reports.measure == col)].p.iloc[0]
        ax.set_ylim(lo, hi)
        if r == 0:
            ax.set_title(f'entering {lab}\n({n_tr} transitions, {ok.sum()} sessions)',
                         fontsize=8.5, pad=4)
        ax.text(.03, .04, f'Δ = {np.mean(post[ok]-pre[ok]):+.3f}\np = {p:.2g}',
                transform=ax.transAxes, fontsize=7, color='0.25', linespacing=1.3)
        if c == 0:
            ax.set_ylabel(ylab, fontsize=8.5)
        if r == 1:
            ax.set_xlabel('Trial rel. to transition', fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.spines[['top', 'right']].set_visible(False)
        if r == 0:
            ax.text(-WIN + .15, hi - .02, 'non-anch.' if into else 'anch.',
                    fontsize=6.5, color=pre_c, va='top', weight='bold')
            ax.text(.15, hi - .02, 'anch.' if into else 'non-anch.',
                    fontsize=6.5, color=post_c, va='top', weight='bold')

fig.suptitle('Pupil and gaze around anchoring transitions\n'
             '(state-pure windows)', fontsize=10, y=1.005)
p = _configured_file("eye_anchoring_transitions_pdf", root=FIG)
plt.savefig(p, dpi=200, bbox_inches='tight')
print('\nsaved', p)
plt.show()
