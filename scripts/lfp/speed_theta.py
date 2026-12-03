"""Compare theta amplitude/frequency coupling to speed across anchoring states."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, wilcoxon, ttest_1samp
from spatial_manifolds.anchoring.classifier import ANCH_COLOR, NONANCH_COLOR

plt.rcParams['font.family'] = 'Arial'
FIG = str(_paths.WORK_ROOT)
MINTR = 15                      # trials per state before a within-state r means anything
# Choose the eligible two-state session nearest the median coupling change.
MO, DY = None, None

T = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('lfp_theta_frequency_csv'))
T['anch'] = T.anch.astype(bool)


def fit(d, y):
    """OLS y ~ speed * anch. Returns per-state slopes and the interaction test."""
    d = d.dropna(subset=['speed', y])
    s, a, v = d.speed.values, d.anch.values.astype(float), d[y].values
    X = np.column_stack([np.ones_like(s), s, a, s * a])
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    resid = v - X @ beta
    dof = len(v) - X.shape[1]
    cov = np.linalg.pinv(X.T @ X) * (resid @ resid) / dof
    se = np.sqrt(np.diag(cov))
    from scipy.stats import t as tdist
    p_int = 2 * tdist.sf(abs(beta[3] / se[3]), dof)          # gain
    p_state = 2 * tdist.sf(abs(beta[2] / se[2]), dof)        # offset at speed 0
    return beta, se, p_int, p_state


rows = []
for (mo, dy), d in T.groupby(['mouse', 'day']):
    a, n = d[d.anch], d[~d.anch]
    if len(a) < MINTR or len(n) < MINTR:
        continue
    r = dict(mouse=mo, day=dy, n_anch=len(a), n_non=len(n))
    for y in ('amp', 'inst_hz'):
        r[f'r_anch_{y}'] = pearsonr(a.speed, a[y])[0]
        r[f'r_non_{y}'] = pearsonr(n.speed, n[y])[0]
        b, se, pi, ps = fit(d, y)
        r[f'slope_non_{y}'], r[f'slope_anch_{y}'] = b[1], b[1] + b[3]
        r[f'inter_{y}'], r[f'p_inter_{y}'] = b[3], pi
        r[f'state_{y}'], r[f'p_state_{y}'] = b[2], ps
    rows.append(r)
R = pd.DataFrame(rows)
print(f'{len(R)} sessions with >= {MINTR} trials in both states '
      f'(of {T.groupby(["mouse","day"]).ngroups})\n')

R.to_csv(str(_paths.DATA_ROOT) + _configured_file('lfp_speed_theta_coupling_csv'),
         index=False)
