"""Reusable lfp speed_glm methods; study execution lives in scripts/."""


import os
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from spatial_manifolds.lfp.speed_deltapr2 import BIN, KFold, OUT, Ridge, TL, binned_full, common_support

N_HARM = int(os.environ.get("N_HARM", 4))  # 8 for the robustness check


def fourier(pos):
    a = 2 * np.pi * pos / TL
    return np.column_stack([f(k * a) for k in range(1, N_HARM + 1) for f in (np.sin, np.cos)])


def design(pos, spd, anch, with_pos=True):
    a = anch.astype(float)
    cols = [1 - a, a]  # one intercept per state
    if with_pos:
        F = fourier(pos)
        cols += list((F * (1 - a)[:, None]).T) + list((F * a[:, None]).T)
    cols += [spd, spd * a]
    return np.column_stack(cols)


def fit_cell(y, X):
    try:
        r = sm.GLM(y, X, family=sm.families.Poisson()).fit(maxiter=100)
    except Exception:
        return None
    b, se = r.params, r.bse
    return b[-2], b[-1], se[-2], se[-1]


def residual(v, B):
    out = np.empty(len(v))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(B):
        coef = np.linalg.lstsq(B[tr], v[tr], rcond=None)[0]
        out[te] = v[te] - B[te] @ coef
    return out


def decode_resid(Y, spd, pos, idx):
    if len(idx) < 300:
        return np.nan, np.nan
    B = np.column_stack([np.ones(len(idx)), fourier(pos[idx])])
    ys = residual(spd[idx], B)
    Xr = np.column_stack([residual(Y[idx, i].astype(float), B) for i in range(Y.shape[1])])
    pred = np.empty(len(ys))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Xr):
        mu, sd = Xr[tr].mean(0), Xr[tr].std(0) + 1e-9
        m = Ridge(alpha=10.0).fit((Xr[tr] - mu) / sd, ys[tr])
        pred[te] = m.predict((Xr[te] - mu) / sd)
    return float(np.corrcoef(pred, ys)[0, 1]), float(ys.std())
