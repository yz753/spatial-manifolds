"""Group summaries of speed_state_glm.py, the numbers quoted for Figure S17.

Groups are defined entirely outside the task, as in the Results: open-field
speed modulation (speed_p < 0.05, speed_r > 0 in the unit table) crossed with
the waveform interneuron call. Each cell gives its speed gain when not anchored
(b_n, log-rate per 10 cm/s) and the change when anchored (b_int). Per session
the group's cells are averaged with inverse-variance weights; the change is
then expressed as a percentage of the non-anchored gain, with a 95% interval
from a hierarchical bootstrap (mice, then sessions within mice), and tested
with a mixed model on the session values (mouse random intercept).
"""

from spatial_manifolds.common.config import file_path as _configured_file


import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from spatial_manifolds.lfp.speed_summary import GROUP_ORDER, ROOT, hboot, load, per_session

def summarise(D, label='', **cols):
    rng = np.random.default_rng(0)
    res = {}
    for grp in GROUP_ORDER:
        S = per_session(D[D.group == grp], **cols)
        S = S[S.n >= 2]
        pct = 100 * S.b_i.mean() / S.b_n.mean()
        lo, hi = hboot(S, rng)
        m = smf.mixedlm('b_i ~ 1', S, groups=S['mouse']).fit(reml=True)
        res[grp] = dict(pct=pct, lo=lo, hi=hi, p=float(m.pvalues['Intercept']),
                        gain_n=S.b_n.mean(), gain_a=(S.b_n + S.b_i).mean(),
                        n_sess=len(S), n_mice=S.mouse.nunique(),
                        n_cells=int(D[D.group == grp].shape[0]),
                        up=int((S.b_i > 0).sum()))
        r = res[grp]
        print(f'  {label}{grp:24s} gain {r["gain_n"]:+.4f} -> {r["gain_a"]:+.4f} per 10 cm/s; '
              f'change {pct:+.1f}% (95% CI {lo:+.1f} to {hi:+.1f}), mixed p = {r["p"]:.3g}; '
              f'{r["n_cells"]} cells, {r["n_sess"]} sessions, {r["n_mice"]} mice')
    return res

if __name__ == '__main__':
    D = load()
    print(f'{len(D)} MEC cells, {D.groupby(["mouse", "day"]).ngroups} sessions, '
          f'{D.mouse.nunique()} mice')
    print('position held (the model):')
    summarise(D)
    print('without position terms (what position does):')
    summarise(D, 'nopos ', col_n='b_n_nopos', col_i='b_int_nopos', col_se='se_int_nopos')
    S = pd.read_csv(_configured_file('lfp_speed_state_glm_sessions_csv', root=ROOT)).dropna(subset=['dec_r_a', 'dec_r_n'])
    from scipy.stats import wilcoxon
    for a, n_, lab in (('dec_r_a', 'dec_r_n', 'decoding of unexpected speed r'),
                       ('sres_sd_a', 'sres_sd_n', 'SD of unexpected speed (cm/s)')):
        m = smf.mixedlm('d ~ 1', S.assign(d=S[a] - S[n_]), groups=S['mouse']).fit(reml=True)
        print(f'  {lab}: anchored {S[a].median():.3f} vs {S[n_].median():.3f}; '
              f'{(S[a] > S[n_]).sum()} of {len(S)} higher anchored; Wilcoxon p = '
              f'{wilcoxon(S[a], S[n_]).pvalue:.3g}; mixed p = {m.pvalues["Intercept"]:.3g}')
