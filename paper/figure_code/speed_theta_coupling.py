"""Draw theta-speed coupling from saved session fits and group tests."""
from spatial_manifolds.common import paths as _paths
from spatial_manifolds.common.config import file_path as _configured_file
from spatial_manifolds.statistics.results import read_value
from spatial_manifolds.anchoring.classifier import ANCH_COLOR, NONANCH_COLOR
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
plt.rcParams['font.family'] = 'Arial'
FIG = str(_paths.WORK_ROOT)
MO, DY = None, None
T = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('lfp_theta_frequency_csv'))
T['anch'] = T.anch.astype(bool)
R = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('lfp_speed_theta_coupling_csv'))
trim = read_value('speed_theta_coupling', 'trim')
fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0))
axes = axes.ravel()

if MO is None:
    cand = R[(R.n_anch >= 40) & (R.n_non >= 40)].copy()
    if not len(cand):
        cand = R.copy()
    cand['d'] = cand.r_anch_amp - cand.r_non_amp
    pick = cand.iloc[(cand.d - R.eval('r_anch_amp - r_non_amp').median()).abs().argsort()].iloc[0]
    MO, DY = int(pick.mouse), int(pick.day)
    print(f'scatter panel session chosen from the data: M{MO}D{DY} '
          f'(dr = {pick.d:+.3f}, median {R.eval("r_anch_amp - r_non_amp").median():+.3f})')
d = T[(T.mouse == MO) & (T.day == DY)]
ax = axes[0]
for m, c, lb in ((d.anch, ANCH_COLOR, 'anchored'), (~d.anch, NONANCH_COLOR, 'non-anchored')):
    s_ = d[m]
    ax.scatter(s_.speed, s_.amp, s=9, color=c, alpha=.55, lw=0, label=lb)
    xs = np.linspace(s_.speed.min(), s_.speed.max(), 50)
    ax.plot(xs, np.polyval(np.polyfit(s_.speed, s_.amp, 1), xs), color=c, lw=2)
    r, _ = pearsonr(s_.speed, s_.amp)
    ax.text(.03, .95 if lb == 'anchored' else .87, f'{lb}: r = {r:.2f}',
            transform=ax.transAxes, fontsize=7.5, color=c, va='top')
pi = R.set_index(['mouse','day']).loc[(MO, DY), 'p_inter_amp']
ax.text(.03, .79, f'speed x state p = {pi:.2g}', transform=ax.transAxes,
        fontsize=7.5, color='0.3', va='top')
ax.set_xlabel('Trial mean speed (cm/s)', fontsize=9)
ax.set_ylabel('Theta amplitude', fontsize=9)
ax.set_title(f'M{MO} D{DY}', fontsize=9.5, loc='left')
ax.legend(fontsize=7.5, frameon=False, loc='lower right')


def paired(ax, va, vn, ylab, title, p):
    for i in range(len(va)):
        ax.plot([0, 1], [vn[i], va[i]], color='0.75', lw=.6, zorder=1)
    ax.scatter(np.zeros(len(va)), vn, s=14, color=NONANCH_COLOR, lw=0, zorder=2)
    ax.scatter(np.ones(len(va)), va, s=14, color=ANCH_COLOR, lw=0, zorder=2)
    for x, v, c in ((0, vn, NONANCH_COLOR), (1, va, ANCH_COLOR)):
        ax.plot([x - .18, x + .18], [np.median(v)] * 2, color=c, lw=2.4, zorder=3)
    ax.axhline(0, color='0.5', lw=.7, ls=':')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['non-anch', 'anchored'], fontsize=8)
    ax.set_xlim(-.4, 1.4)
    ax.set_ylabel(ylab, fontsize=9)
    ax.set_title(f'{title} — p = {p:.2g}', fontsize=9.5, loc='left')


paired(axes[1], trim[:, 0], trim[:, 1], 'Slope (amp per cm/s)',
       f'{len(trim)} sessions, matched speed range', read_value('speed_theta_coupling', 'matched_slope'))
paired(axes[2], R.r_anch_amp.values, R.r_non_amp.values, 'r (speed, theta amplitude)',
       f'{len(R)} sessions', read_value('speed_theta_coupling', 'correlation_amp').pvalue)
paired(axes[3], R.r_anch_inst_hz.values, R.r_non_inst_hz.values,
       'r (speed, theta frequency)', f'{len(R)} sessions', read_value('speed_theta_coupling', 'correlation_inst_hz').pvalue)

for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=7.5)
plt.tight_layout()
out = _configured_file("fig6_speed_theta_coupling_pdf", root=FIG)
plt.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)
