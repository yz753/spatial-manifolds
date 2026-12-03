"""Load pupil samples and calculate state-specific position profiles."""

import os
import numpy as np
import pandas as pd
import pynapple as nap
from spatial_manifolds.common import paths as _paths
from spatial_manifolds.common.config import file_path as _configured_file
from spatial_manifolds.data.session import clip_trials, vr_paths

LM = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']
NPOS = 50
PROFILE_CACHE = str(_paths.DATA_ROOT) + _configured_file('eye_anchoring_eye_position_profiles_gated_npz')

def load_session(mo, dy):
    bp, cp = vr_paths(mo, dy)
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    trials, orig = clip_trials(beh['trials'].as_dataframe(), clusters)
    t = np.asarray(beh['eye_x'].index)
    X = np.array([np.asarray(beh[f'eye_{k}_x'].values) for k in LM])
    Y = np.array([np.asarray(beh[f'eye_{k}_y'].values) for k in LM])
    lik = np.nanmean([np.asarray(beh[f'eye_{k}_likelihood'].values) for k in LM], axis=0)
    cx, cy = X.mean(0), Y.mean(0)
    rad = np.hypot(X - cx, Y - cy).mean(0)
    at = lambda d: np.asarray(d.values)[np.searchsorted(np.asarray(d.index), t)
                                        .clip(0, len(d) - 1)]
    pos, spd, trn = at(beh['P']), at(beh['S']), at(beh['trial_number']).astype(int)
    # Map original NWB trial numbers to the clipped label-table IDs.
    remap = {int(o): int(n) for o, n in zip(orig, trials.number)}
    tr = np.array([remap.get(x, -1) for x in trn])
    good = (lik > 0.5) & np.isfinite(rad) & (tr > 0)
    return dict(t=t, X=X, Y=Y, cx=cx, cy=cy, rad=rad, pos=pos, spd=spd, tr=tr,
                good=good, trials=trials)


def position_profiles(E, rebuild=False):
    """Build or load session profiles using current gated labels.
    Z-score running samples within session; each session contributes one profile per state."""
    if os.path.exists(PROFILE_CACHE) and not rebuild:
        z = np.load(PROFILE_CACHE)
        return z['anch'], z['non'], z['keys']
    A, N, K = [], [], []
    for (mo, dy), g in E.groupby(['mouse', 'day']):
        try:
            S = load_session(int(mo), int(dy))
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        ok = S['good'] & (S['spd'] >= 3.0)
        if ok.sum() < 1000:
            continue
        r = S['rad'].astype(float)
        # Normalise using valid running samples from this session.
        zr = (r - np.nanmean(r[ok])) / np.nanstd(r[ok])
        pb = np.clip((S['pos'] / (200.0 / NPOS)).astype(int), 0, NPOS - 1)
        st = dict(zip(g.trial.astype(int), (g.frac_anch > .5).values))
        lab = np.array([st.get(int(t), np.nan) if t > 0 else np.nan
                        for t in S['tr']], dtype=float)
        out = {}
        for nm, want in (('a', 1.0), ('n', 0.0)):
            m = ok & (lab == want)
            prof = np.full(NPOS, np.nan)
            if m.sum() > 200:
                cnt = np.bincount(pb[m], minlength=NPOS).astype(float)
                tot = np.bincount(pb[m], weights=zr[m], minlength=NPOS)
                prof = np.where(cnt > 20, tot / np.maximum(cnt, 1), np.nan)
            out[nm] = prof
        if np.isfinite(out['a']).sum() > NPOS * .8 and \
           np.isfinite(out['n']).sum() > NPOS * .8:
            A.append(out['a']); N.append(out['n']); K.append(f'M{mo}D{dy}')
            print(f'  M{mo}D{dy}: profiles built', flush=True)
    A, N, K = np.array(A), np.array(N), np.array(K)
    np.savez_compressed(PROFILE_CACHE, anch=A, non=N, keys=K)
    print(f'built {PROFILE_CACHE}: {len(K)} sessions')
    return A, N, K


def transition_profiles():
    """Average the original state-pure pupil/gaze windows within each session."""
    from spatial_manifolds.common import paths as _paths
    from spatial_manifolds.common.config import file_path as _configured_file
    D = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('eye_anchoring_eye_anchoring_trials_csv'))

    MIN_COVERAGE, MAX_BLINK, MIN_TRIALS = 0.50, 0.20, 40
    MIN_RAD_CV, MIN_PER_CLASS = 0.015, 30
    WIN = 4          # trials either side; the state must be constant across each half

    D['ok_trial'] = (D.coverage >= MIN_COVERAGE) & D.z_rad.notna() & D.z_dev.notna()
    D['anch'] = D.frac_anch > 0.5
    _ok = D[D.ok_trial]
    _c = _ok.groupby(['mouse', 'day']).anch.agg(n_a='sum', n_t='size').reset_index()
    _c['minority'] = np.minimum(_c.n_a, _c.n_t - _c.n_a)
    sess = D.groupby(['mouse', 'day']).agg(
        blink=('blink_frac', 'first'), rad_sd=('rad_raw', 'std'),
        rad_med=('rad_raw', 'median'), n_ok=('ok_trial', 'sum')).reset_index().merge(
            _c[['mouse', 'day', 'minority']], on=['mouse', 'day'], how='left')
    sess['minority'] = sess.minority.fillna(0)
    sess['include'] = ((sess.blink <= MAX_BLINK) & (sess.n_ok >= MIN_TRIALS) &
                       (sess.rad_sd / sess.rad_med >= MIN_RAD_CV) &
                       (sess.minority >= MIN_PER_CLASS))
    E = D.merge(sess[['mouse', 'day', 'include']], on=['mouse', 'day'])
    E = E[E.include].copy()
    print(f'{E.groupby(["mouse","day"]).ngroups} sessions')


    from spatial_manifolds.pupil.statistics import transition_indices
    def transitions(state, into):
        return transition_indices(state, into, WIN)


    lags = np.arange(-WIN, WIN)
    res = {}
    for into, lab in ((True, 'anchored'), (False, 'non-anchored')):
        per_sess = {'z_rad': [], 'z_dev': []}
        n_tr = 0
        for _, g in E.groupby(['mouse', 'day']):
            g = g.sort_values('trial')
            st = g.anch.values
            idx = transitions(st, into)
            if not idx:
                continue
            for col in ('z_rad', 'z_dev'):
                v = g[col].values
                segs = []
                for i in idx:
                    lo, hi = i - WIN, i + WIN
                    if lo < 0 or hi > len(v):
                        continue
                    segs.append(v[lo:hi])
                if segs:
                    # Average transitions within session before comparing sessions.
                    per_sess[col].append(np.nanmean(segs, axis=0))
            n_tr += len(idx)
        res[lab] = ({k: np.array(v) for k, v in per_sess.items()}, n_tr)
        print(f'  entering {lab:13s}: {n_tr} transitions in {len(per_sess["z_rad"])} sessions')

    return res, WIN, lags
