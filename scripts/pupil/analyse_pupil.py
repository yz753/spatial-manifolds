"""Measure pupil size and gaze around anchoring-state transitions."""
from spatial_manifolds.pupil.measurements import ANCH, DATA_DIR, FIG, MAX_BLINK, MIN_COVERAGE, MIN_PER_CLASS, MIN_RAD_CV, MIN_TRIALS, NONANCH, SOURCE_PATH, TRIALS_CSV, anchoring_and_eye, load_trials, vr_paths, wilcoxon
import glob
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import re
import time
import warnings

def block_9():
    """Build the per-trial pupil measurements across sessions."""
    global D, ONLY, _paths, bp, cp, d, ds, dy, i, m, mo, out, path, r, t0

    from spatial_manifolds.common import paths as _paths
    # Set ONLY to e.g. 'M22D35' to run one session for a quick check. A partial run
    # writes to its own file: an earlier single-session run overwrote the full
    # 80-session CSV, which is silent and costs 15 minutes to undo.
    ONLY = None

    ds = sorted(glob.glob(f'{SOURCE_PATH}M*/D*/VR'))
    out, t0 = [], time.time()
    for i, d in enumerate(ds, 1):
        m = re.search(r'M(\d+)/D(\d+)/VR', d); mo, dy = int(m.group(1)), int(m.group(2))
        if ONLY and f'M{mo}D{dy}' != ONLY:
            continue
        bp, cp = vr_paths(mo, dy)
        if not (os.path.exists(bp) and os.path.exists(cp)):
            continue
        try:
            r = anchoring_and_eye(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if r is None:
            continue
        out.append(r)
        print(f'[{i}/{len(ds)}] M{mo}D{dy}: {len(r)} trials, {r.n_cells.iloc[0]} cells, '
              f'blink {100*r.blink_frac.iloc[0]:.1f}%, cover {r.coverage.mean():.2f}, '
              f'slips {int(r.n_step.iloc[0])}, spikes {int(r.n_spike.iloc[0])}, '
              f'{time.time()-t0:.0f}s', flush=True)

    D = pd.concat(out, ignore_index=True)
    path = TRIALS_CSV if ONLY is None else TRIALS_CSV.replace('.csv', f'_{ONLY}.csv')
    D.to_csv(path, index=False)
    print(f'\n{len(D)} trials from {D.groupby(["mouse","day"]).ngroups} sessions -> {path}')
    if ONLY:
        print('PARTIAL RUN -- the full CSV was left untouched.')


def block_13():
    """Analyse transitions with a constant state throughout each flanking window."""
    global A, ANCH, D, E, FIG, M, MAX_BLINK, MEAS, MIN_COVERAGE, MIN_PER_CLASS, MIN_RAD_CV, MIN_TRIALS, NONANCH, WIN, _, _c, _ok, _paths, ax, axes, c, cline, col, fig, g, hi, i, idx, into, k, lab, lags, lo, m, matplotlib, n_tr, np, ok, os, out, p, pd, per_sess, plt, post, post_c, pre, pre_c, r, res, se, segs, sess, st, transitions, v, warnings, wilcoxon, ylab
    """Pupil radius and gaze deviation around anchoring state transitions.

    Trials are aligned to the FIRST trial of a new population state, separately for
    entries into the anchored state and entries into the non-anchored state.

    The window must be CLEAN: the state is required to be constant for the whole of
    -WIN..-1 and constant for the whole of 0..WIN-1. This is stricter than requiring
    a run of 3 either side, and the difference is not cosmetic. Under the weaker
    3-trial rule the state outside +-3 flickers badly -- at lag -8, 46% of trials
    were already in the state being entered, and only 15% of windows were clean
    across +-8. That contamination pulls the pre-transition plateau toward the
    post-transition value, shrinking the apparent total change and inflating the
    fraction of it that appears to happen in one trial: entry into the non-anchored
    state looked like a 95% one-trial step, when on clean windows it is 31% of a
    change twice as large. The earlier reading -- an instantaneous pupil step and a
    4-trial pupil lead -- was an artifact of window contamination, not biology.

    WIN = 4 is the working compromise: it keeps ~196 transitions across 56 sessions.
    WIN = 6 leaves only ~80 transitions in ~46 sessions.

    Averaging is WITHIN session first and then across sessions. Pooling raw
    transitions would weight sessions by how often they switched, and switch rate
    varies several-fold between sessions.
    """

    from spatial_manifolds.common import paths as _paths
    import os, warnings, numpy as np, pandas as pd
    warnings.filterwarnings('ignore')
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    plt.rcParams['font.family'] = 'Arial'

    ANCH, NONANCH = '#9d5391', '#5f9ea0'
    FIG = str(_paths.WORK_ROOT)
    D = pd.read_csv(str(_paths.DATA_ROOT) + '/eye_anchoring/eye_anchoring_trials.csv')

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


    def transitions(state, into):
        """First trial of each run of `into` whose +-WIN window is state-pure."""
        out = []
        for i in range(WIN, len(state) - WIN + 1):
            if state[i] != into or state[i - 1] == into:
                continue
            if (state[i - WIN:i] == into).any() or (state[i:i + WIN] != into).any():
                continue                      # flicker anywhere in the window
            out.append(i)
        return out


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
                    per_sess[col].append(np.nanmean(segs, axis=0))
            n_tr += len(idx)
        res[lab] = ({k: np.array(v) for k, v in per_sess.items()}, n_tr)
        print(f'  entering {lab:13s}: {n_tr} transitions in {len(per_sess["z_rad"])} sessions')

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.4), sharex=True,
                             gridspec_kw=dict(hspace=.14, wspace=.26))
    MEAS = (('z_rad', 'z(pupil radius)', 'k'),
            ('z_dev', 'z(gaze deviation)', 'k'))
    for r, (col, ylab, cline) in enumerate(MEAS):
        for c, (into, lab) in enumerate(((True, 'anchored'), (False, 'non-anchored'))):
            ax = axes[r, c]
            M, n_tr = res[lab]
            A = M[col]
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
            p = wilcoxon(pre[ok], post[ok])[1]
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
    p = f'{FIG}/eye_anchoring_transitions.pdf'
    plt.savefig(p, dpi=200, bbox_inches='tight')
    print('\nsaved', p)
    plt.show()


def block_15():
    """Analyse transitions using a minimum run length on either side."""
    global A, E, M, MEAS, MIN_RUN, WIN, _, _paths, ax, axes, c, cline, col, fig, g, hi, i, idx, into, k, lab, lags, lo, m, n, n_tr, ok, out, p, per_sess, post, post_c, pre, pre_c, r, res, se, segs, st, transitions, v, ylab
    """Pupil radius and gaze deviation around anchoring state transitions.

    Trials are aligned to the FIRST trial of a new population state, separately for
    entries into the anchored state and entries into the non-anchored state. A
    transition only counts if the previous state held for MIN_RUN trials and the new
    one holds for MIN_RUN as well, so the window is not contaminated by flicker; the
    classifier's median filter already erases runs shorter than three trials, which
    sets the floor.

    Averaging is done WITHIN session first and then across sessions. Pooling raw
    transitions would weight sessions by how often they switched, and switch rate
    varies several-fold between sessions.
    """

    from spatial_manifolds.common import paths as _paths

    WIN     = 8      # trials shown either side of the transition
    MIN_RUN = 3      # trials the old and new states must each hold

    E, _ = load_trials(verbose=False)
    print(f'{E.groupby(["mouse","day"]).ngroups} sessions')


    def transitions(state, into):
        """Indices of the first trial of each qualifying run of `into`."""
        out = []
        n = len(state)
        for i in range(MIN_RUN, n - MIN_RUN + 1):
            if state[i] != into or state[i - 1] == into:
                continue
            if all(state[i - k] == (not into) for k in range(1, MIN_RUN + 1)) and \
               all(state[i + k] == into for k in range(MIN_RUN)):
                out.append(i)
        return out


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
                    per_sess[col].append(np.nanmean(segs, axis=0))
            n_tr += len(idx)
        res[lab] = ({k: np.array(v) for k, v in per_sess.items()}, n_tr)
        print(f'  entering {lab:13s}: {n_tr} transitions in {len(per_sess["z_rad"])} sessions')

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.4), sharex=True,
                             gridspec_kw=dict(hspace=.14, wspace=.20))
    MEAS = (('z_rad', 'z(pupil radius)', '#3b6ea5'),
            ('z_dev', 'z(gaze deviation)', '#c04744'))
    for r, (col, ylab, cline) in enumerate(MEAS):
        for c, (into, lab) in enumerate(((True, 'anchored'), (False, 'non-anchored'))):
            ax = axes[r, c]
            M, n_tr = res[lab]
            A = M[col]
            m = np.nanmean(A, axis=0)
            se = np.nanstd(A, axis=0) / np.sqrt(np.sum(np.isfinite(A), axis=0))
            pre_c = NONANCH if into else ANCH          # state being left
            post_c = ANCH if into else NONANCH         # state being entered

            # highlight the two trial regions, drawn behind everything
            lo, hi = (-0.42, 0.78) if col == 'z_rad' else (-0.30, 0.62)
            ax.fill_between([-WIN, 0], lo, hi, color=pre_c, alpha=.13,
                            linewidth=0, edgecolor='none', zorder=0)
            ax.fill_between([0, WIN - 1], lo, hi, color=post_c, alpha=.13,
                            linewidth=0, edgecolor='none', zorder=0)
            ax.axvline(0, color='0.35', lw=1.1, ls='--', zorder=2)
            ax.axhline(0, color='0.75', lw=.8, zorder=1)

            ax.fill_between(lags, m - se, m + se, color=cline, alpha=.30,
                            linewidth=0, edgecolor='none', zorder=3)
            ax.plot(lags, m, color=cline, lw=1.8, zorder=4)
            ax.scatter(lags, m, s=13, color=cline, zorder=5)

            # paired test: mean of the WIN trials before vs after
            pre = np.nanmean(A[:, :WIN], axis=1); post = np.nanmean(A[:, WIN:], axis=1)
            ok = np.isfinite(pre) & np.isfinite(post)
            p = wilcoxon(pre[ok], post[ok])[1]
            ax.set_ylim(lo, hi)
            if r == 0:
                ax.set_title(f'entering {lab}\n({n_tr} transitions, {ok.sum()} sessions)',
                             fontsize=9.5, pad=5)
            ax.text(.03, .04, f'Δ = {np.mean(post[ok]-pre[ok]):+.3f}   p = {p:.2g}',
                    transform=ax.transAxes, fontsize=8, color='0.25')
            if c == 0:
                ax.set_ylabel(ylab, fontsize=9)
            if r == 1:
                ax.set_xlabel('Trial relative to transition', fontsize=9)
            ax.tick_params(labelsize=8)
            ax.spines[['top', 'right']].set_visible(False)
            if r == 0:
                ax.text(-WIN + .3, hi - .03, 'non-anchored' if into else 'anchored',
                        fontsize=7.5, color=pre_c, va='top', weight='bold')
                ax.text(.3, hi - .03, 'anchored' if into else 'non-anchored',
                        fontsize=7.5, color=post_c, va='top', weight='bold')

    fig.suptitle('Pupil and gaze around anchoring state transitions', fontsize=11.5, y=.99)
    p = f'{FIG}/eye_anchoring_transitions.pdf'
    plt.savefig(p, dpi=200, bbox_inches='tight')
    print('\nsaved', p)
    plt.show()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    block_9()
    block_13()
    block_15()

if __name__ == "__main__":
    main()
