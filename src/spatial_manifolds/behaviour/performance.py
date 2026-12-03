"""Session hit rates and anchoring-dependence index used by Figure 1."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def session_performance(H):
    H = H.copy()
    H['anch'] = H.frac_anch > 0.5
    H['hit'] = (H.perf == 'hit').astype(float)
    MIN_N = 10
    rows = []
    for (mo, dy), g in H.groupby(['mouse', 'day']):
        r = dict(mouse=mo, day=dy)
        ok = True
        for tt, tn_ in (('b', 'cued'), ('nb', 'uncued')):
            for st, sn in ((True, 'A'), (False, 'N')):
                m = (g.ttype == tt) & (g.anch == st)
                if m.sum() < MIN_N:
                    ok = False
                r[f'{tn_}_{sn}'] = g.hit[m].mean() if m.sum() >= MIN_N else np.nan
        # Compare success-prediction AUCs for uncued versus cued trials.
        for tt, tn_ in (('b', 'cued'), ('nb', 'uncued')):
            m = g.ttype == tt
            y = g.hit[m].values
            x = g.frac_anch[m].values
            v = np.isfinite(x) & np.isfinite(y)
            r[f'auc_{tn_}'] = (roc_auc_score(y[v], x[v])
                               if v.sum() >= 25 and 0 < y[v].mean() < 1 else np.nan)
        # Retain sessions meeting the threshold in all four trial-type/state cells.
        if ok:
            rows.append(r)
    HR = pd.DataFrame(rows)
    HR['ADI'] = HR.auc_uncued - HR.auc_cued
    return HR
