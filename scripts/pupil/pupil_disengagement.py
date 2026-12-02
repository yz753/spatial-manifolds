"""Compare pupil size during running, stops with/without licking and consecutive failed trials.
Use position-matched and anchoring-state-specific contrasts with the shared pupil measure.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os, glob, re, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import pynapple as nap

ROOT = str(_paths.REPO_ROOT)
from spatial_manifolds.pupil.measurements import SOURCE_PATH, TL, RZ, vr_paths, clip_trials, LM, LIK_MIN, head_movement

OUT = _configured_file('eye_anchoring_pupil_disengagement_csv', root=_paths.DATA_ROOT)
OUT_NPZ = _configured_file('eye_anchoring_pupil_disengagement_profiles_npz', root=_paths.DATA_ROOT)

# Use the pupil table's states to match its session cohort; the population-state
# table applies a stricter cell-count filter.
STATE = pd.read_csv(_configured_file('eye_anchoring_eye_anchoring_trials_csv_2', root=_paths.DATA_ROOT))


def _paper_inclusion(D):
    """Figure 6's session filter, applied to its own per-trial table."""
    D = D.copy()
    D['ok'] = D.coverage > 0.5
    cls = D.groupby(['mouse', 'day']).agg(
        n_anch=('frac_anch', lambda s: (s > 0.5).sum()),
        n_tot=('frac_anch', 'size')).reset_index()
    cls['minority'] = np.minimum(cls.n_anch, cls.n_tot - cls.n_anch)
    g = D.groupby(['mouse', 'day']).agg(
        blink=('blink_frac', 'first'), rad_sd=('rad_raw', 'std'),
        rad_med=('rad_raw', 'median'), n_ok=('ok', 'sum')).reset_index()
    g = g.merge(cls[['mouse', 'day', 'minority']], on=['mouse', 'day'])
    g['cv'] = g.rad_sd / g.rad_med
    g['paper_inc'] = ((g.blink <= .20) & (g.n_ok >= 40) & (g.cv >= .015) &
                      (g.minority >= 30))
    return g[['mouse', 'day', 'paper_inc', 'minority']]


INC = _paper_inclusion(STATE)

BLACK_BOX = 30.0        # cm; black-box length at each track end
SPEED_THR = 3.0         # cm/s, the paper's moving threshold
MIN_STAT_S = 1.0        # a stop must last this long to count as a stop
LONG_STAT_S = 5.0       # a long stop: clearly not a brief hesitation
LICK_PAD_S = 0.5        # a lick this close to a stop still counts as licking in it
POS_BIN = 10.0          # cm, the position-matching bin
NPB = int(TL / POS_BIN)
MIN_FR = 30             # frames of each class a bin needs to contribute
NOHIT_RUN = 3           # trials; a no-hit block is at least this long


def runs(mask, t, min_s):
    """Index arrays of contiguous True runs of `mask` lasting >= min_s."""
    m = np.asarray(mask)
    if m.sum() == 0:
        return []
    out = []
    edge = np.diff(np.r_[0, m.view(np.int8), 0])
    for a, b in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
        if t[b - 1] - t[a] >= min_s:
            out.append(np.arange(a, b))
    return out


def nohit_block_trials(tr):
    """Trial numbers inside runs of >= NOHIT_RUN consecutive non-hit trials that
    contain at least one CUED trial -- rewards missed that the cue alone would
    have given, which is the email's "miss cued as well as uncued"."""
    tr = tr.sort_values('number')
    hit = (tr.performance == 'hit').to_numpy()
    cued = (tr.type == 'b').to_numpy()
    num = tr.number.to_numpy().astype(int)
    out, i, n = [], 0, len(tr)
    while i < n:
        if hit[i]:
            i += 1
            continue
        j = i
        while j < n and not hit[j]:
            j += 1
        if (j - i) >= NOHIT_RUN and cued[i:j].any():
            out.extend(num[i:j].tolist())
        i = j
    return set(out)


def session(mouse, day):
    bp, cp = vr_paths(mouse, day)
    if not (os.path.exists(bp) and os.path.exists(cp)):
        return None
    beh = nap.load_file(bp)
    ks = set(beh.keys())
    if 'lick' not in ks:
        return None
    if not all(f'eye_{k}_{c}' in ks for k in LM for c in ('x', 'y', 'likelihood')):
        return None
    st = STATE[(STATE.mouse == mouse) & (STATE.day == day)]
    if not len(st):
        return None
    _inc = INC[(INC.mouse == mouse) & (INC.day == day)]
    # Map original NWB trial IDs to the clipped, renumbered IDs used by state tables.
    trials_all = beh['trials'].as_dataframe()
    tr, orig = clip_trials(trials_all, nap.load_file(cp))
    to_clipped = {int(o): int(n) for o, n in zip(orig, tr.number.astype(int))}
    # Convert to Python bool for the identity checks below.
    anch = {int(k): bool(v) for k, v in zip(st.trial, st.frac_anch > .5)}

    # --- pupil radius at camera rate, exactly the paper's definition ---------
    lik = np.nanmean([np.asarray(beh[f'eye_{k}_likelihood'].values) for k in LM], axis=0)
    X = np.array([np.asarray(beh[f'eye_{k}_x'].values, float) for k in LM])
    Y = np.array([np.asarray(beh[f'eye_{k}_y'].values, float) for k in LM])
    cx, cy = X.mean(axis=0), Y.mean(axis=0)
    rad = np.hypot(X - cx, Y - cy).mean(axis=0)
    t = np.asarray(beh['eye_x'].index, float)
    fps = 1.0 / np.median(np.diff(t))
    blink = lik < LIK_MIN
    cxm, cym, radm = cx.copy(), cy.copy(), rad.copy()
    cxm[blink] = cym[blink] = radm[blink] = np.nan
    hm_bad, _, _, _, _ = head_movement(cxm, cym, radm, fps=fps)
    bad = blink | hm_bad
    r = rad.copy(); r[bad] = np.nan
    good = np.isfinite(r)
    if good.sum() < 1000:
        return None
    mu, sd = np.nanmean(r), np.nanstd(r)
    if not (sd > 0):
        return None
    z = (r - mu) / sd

    # --- behaviour at camera times -----------------------------------------
    def at(key):
        s = beh[key]
        return np.interp(t, np.asarray(s.index, float), np.asarray(s.values, float))
    spd, pos = at('S'), at('P')
    trn = np.round(at('trial_number')).astype(int)

    lk = beh['lick']
    lt = np.asarray(lk.index, float)[np.asarray(lk.values, float) > 0]

    trn_c = np.array([to_clipped.get(int(n), -1) for n in trn])
    state = np.array([anch.get(int(n), None) for n in trn_c], dtype=object)
    # Missing trial labels belong to neither state.
    is_a = np.array([v is True for v in state])
    is_n = np.array([v is False for v in state])

    moving = spd > SPEED_THR
    # in_bb = pos < BLACK_BOX
    in_rz = (pos >= RZ[0]) & (pos <= RZ[1])

    # --- stops, split by whether the animal licked in them ------------------
    stop_any = np.zeros(len(t), bool)       # every stop >= MIN_STAT_S
    dis = np.zeros(len(t), bool)            # stopped, no lick: disengaged
    eng = np.zeros(len(t), bool)            # stopped, licking: engaged but still
    dis_long = np.zeros(len(t), bool)       # the same, stops >= LONG_STAT_S
    n_stop = n_stop_lick = 0
    durs_dis, durs_eng = [], []
    for ix in runs(spd <= SPEED_THR, t, MIN_STAT_S):
        t0, t1 = t[ix[0]], t[ix[-1]]
        licked = np.any((lt >= t0 - LICK_PAD_S) & (lt <= t1 + LICK_PAD_S))
        stop_any[ix] = True
        n_stop += 1
        if licked:
            eng[ix] = True; n_stop_lick += 1; durs_eng.append(t1 - t0)
        else:
            dis[ix] = True; durs_dis.append(t1 - t0)
            if (t1 - t0) >= LONG_STAT_S:
                dis_long[ix] = True

    # --- no-hit blocks (on the clipped, renumbered trials) ------------------
    nohit = nohit_block_trials(tr)
    in_nohit = np.array([int(n) in nohit for n in trn_c])
    hit_tr = set(tr.number[tr.performance == 'hit'].astype(int))
    in_hit = np.array([int(n) in hit_tr for n in trn_c])

    # --- position-matched contrast -----------------------------------------
    def matched(sel_a, sel_b, lo=0.0, drop_rz=False):
        """Mean within-position-bin difference a - b, over bins holding at least
        MIN_FR frames of each. Holding position fixed holds luminance fixed."""
        b = np.floor(pos / POS_BIN).astype(int)
        # Trim both track ends; lo=BLACK_BOX keeps the lit section.
        keep = (pos >= lo) & good & (pos < TL-lo)
        if drop_rz:
            keep &= ~in_rz
        ds = []
        for k in np.unique(b[keep]):
            ka, kb = (b == k) & sel_a & keep, (b == k) & sel_b & keep
            if ka.sum() >= MIN_FR and kb.sum() >= MIN_FR:
                ds.append(np.nanmean(z[ka]) - np.nanmean(z[kb]))
        # Weight qualifying position bins equally, regardless of frame count.
        return (float(np.mean(ds)), len(ds)) if ds else (np.nan, 0)

    def prof(sel):
        """Mean z in each 10 cm bin, for the figure's position profiles."""
        b = np.floor(pos / POS_BIN).astype(int)
        out = np.full(NPB, np.nan)
        for k in range(NPB):
            m_ = (b == k) & sel & good
            if m_.sum() >= MIN_FR:
                out[k] = np.nanmean(z[m_])
        return out

    def m(sel):
        sel = sel & good
        return float(np.nanmean(z[sel])) if sel.sum() >= MIN_FR else np.nan

    # the three epoch classes, and the two disengagement contrasts
    d_dis_move, nb1 = matched(dis, moving)
    d_dis_move_lit, nb2 = matched(dis, moving, lo=BLACK_BOX)
    d_dis_eng, nb3 = matched(dis, eng)
    d_eng_move, nb4 = matched(eng, moving, lo=BLACK_BOX)
    d_dislong_move, nb5 = matched(dis_long, moving, lo=BLACK_BOX)

    # Compare stop and running epochs within each anchoring state, and vice versa.
    d_dis_move_a, nb6 = matched(dis & is_a, moving & is_a, lo=BLACK_BOX)
    d_dis_move_n, nb7 = matched(dis & is_n, moving & is_n, lo=BLACK_BOX)
    d_state_move, nb8 = matched(moving & is_a, moving & is_n, lo=BLACK_BOX, drop_rz=True)
    # Exclude the reward zone from running contrasts to limit consumption effects.
    # Keep it for non-licking stops, with an excluded-zone control below.
    d_state_dis, nb9 = matched(dis & is_a, dis & is_n, lo=BLACK_BOX)
    d_state_dis_norz, nb9b = matched(dis & is_a, dis & is_n, lo=BLACK_BOX, drop_rz=True)
    d_state_eng, nb9c = matched(eng & is_a, eng & is_n, lo=BLACK_BOX, drop_rz=True)

    # Restrict failed-trial comparisons to running frames to separate them from stops.
    d_nohit, nb10 = matched(moving & in_nohit, moving & ~in_nohit, lo=BLACK_BOX)
    d_nohit_vs_hit, nb11 = matched(moving & in_nohit, moving & in_hit, lo=BLACK_BOX)
    # Repeat within each state to separate failed-reward effects from anchoring state.
    d_nohit_in_non, nb12 = matched(moving & in_nohit & is_n,
                                   moving & ~in_nohit & is_n, lo=BLACK_BOX)
    d_nohit_in_anch, nb13 = matched(moving & in_nohit & is_a,
                                    moving & ~in_nohit & is_a, lo=BLACK_BOX)

    n_tr = len(tr)
    frac_lab = float(np.mean(is_a | is_n))
    return dict(
        frac_labelled=frac_lab,
        mouse=mouse, day=day, fps=round(fps, 1), n_frames=int(good.sum()),
        blink=float(np.mean(blink)), rad_med=float(np.nanmedian(r)),
        rad_cv=float(np.nanstd(r) / np.nanmedian(r)),
        n_trials=int(n_tr), frac_anch=float((st.frac_anch > .5).mean()),
        minority=int(min((st.frac_anch > .5).sum(), (st.frac_anch <= .5).sum())),
        paper_inc=bool(_inc.paper_inc.iloc[0]) if len(_inc) else False,
        # how much of each class there is
        frac_moving=float(moving.mean()), frac_stop=float(stop_any.mean()),
        frac_dis=float(dis.mean()), frac_eng=float(eng.mean()),
        frac_dis_long=float(dis_long.mean()),
        n_stop=n_stop, n_stop_lick=n_stop_lick,
        dur_dis=float(np.mean(durs_dis)) if durs_dis else np.nan,
        dur_eng=float(np.mean(durs_eng)) if durs_eng else np.nan,
        frac_dis_in_rz=float((dis & in_rz).sum() / max(dis.sum(), 1)),
        frac_eng_in_rz=float((eng & in_rz).sum() / max(eng.sum(), 1)),
        # raw means per class (unmatched; for magnitude only)
        z_move=m(moving), z_dis=m(dis), z_eng=m(eng), z_dis_long=m(dis_long),
        z_move_a=m(moving & is_a), z_move_n=m(moving & is_n),
        z_dis_a=m(dis & is_a), z_dis_n=m(dis & is_n),
        # position-matched contrasts: the answers
        d_dis_move=d_dis_move, nb_dis_move=nb1,
        d_dis_move_lit=d_dis_move_lit, nb_dis_move_lit=nb2,
        d_dis_eng=d_dis_eng, nb_dis_eng=nb3,
        d_eng_move=d_eng_move, nb_eng_move=nb4,
        d_dislong_move=d_dislong_move, nb_dislong_move=nb5,
        d_dis_move_a=d_dis_move_a, nb_dis_move_a=nb6,
        d_dis_move_n=d_dis_move_n, nb_dis_move_n=nb7,
        d_state_move=d_state_move, nb_state_move=nb8,
        d_state_dis=d_state_dis, nb_state_dis=nb9,
        d_state_dis_norz=d_state_dis_norz, nb_state_dis_norz=nb9b,
        d_state_eng=d_state_eng, nb_state_eng=nb9c,
        # no-hit blocks
        n_nohit_trials=int(len(nohit)),
        frac_nohit=float(len(nohit) / max(n_tr, 1)),
        frac_anch_in_nohit=float(np.mean([anch.get(int(n), False) for n in nohit]))
        if nohit else np.nan,
        d_nohit=d_nohit, nb_nohit=nb10,
        d_nohit_vs_hit=d_nohit_vs_hit, nb_nohit_vs_hit=nb11,
        d_nohit_in_non=d_nohit_in_non, nb_nohit_in_non=nb12,
        d_nohit_in_anch=d_nohit_in_anch, nb_nohit_in_anch=nb13,
        _prof=np.vstack([prof(moving), prof(dis), prof(eng),
                         prof(moving & is_a), prof(moving & is_n),
                         prof(dis & is_a), prof(dis & is_n)]),
    )


PROF_NAMES = ['moving', 'stopped_nolick', 'stopped_lick',
              'moving_anch', 'moving_non', 'dis_anch', 'dis_non']

if __name__ == '__main__':
    rows, profs, t0 = [], [], time.time()
    ds = sorted(glob.glob(_configured_file('m_d_vr_2', root=SOURCE_PATH)))
    for i, d in enumerate(ds, 1):
        mo, dy = (int(x) for x in re.search(r'M(\d+)/D(\d+)/VR', d).groups())
        try:
            res = session(mo, dy)
        except Exception as e:
            print(f'[{i}/{len(ds)}] M{mo} D{dy}: {type(e).__name__}: {e}')
            raise  # Unexpected failures must not silently change the cohort.
        if res is None:
            continue
        profs.append(res.pop('_prof'))
        rows.append(res)
        print(f'[{i}/{len(ds)}] M{mo} D{dy}: dis {res["frac_dis"]:.3f} '
              f'eng {res["frac_eng"]:.3f}  d_dis_move_lit {res["d_dis_move_lit"]:+.3f}  '
              f'({time.time()-t0:.0f}s)')
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    np.savez_compressed(OUT_NPZ, profiles=np.array(profs),
                        names=np.array(PROF_NAMES),
                        mouse=df.mouse.to_numpy(), day=df.day.to_numpy(),
                        pos=np.arange(NPB) * POS_BIN + POS_BIN / 2)
    print(f'\nwrote {OUT}  ({len(df)} sessions, {time.time()-t0:.0f}s)')
    print(f'wrote {OUT_NPZ}')
