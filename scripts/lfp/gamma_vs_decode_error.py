"""Does fast gamma track the positional mismatch, within non-anchored trials?

THE PREDICTION. can_gate_model.py has the fast-gamma generator driven by the
error between where the landmark says the animal is and where the attractor
says it is, with the gate controlling whether that error is ACTED ON rather
than whether it is transmitted. The sharp consequence is that inside the
non-anchored state, where the error is never corrected, fast-gamma amplitude
should rise and fall with the instantaneous size of that error. A model in
which landmarks are simply not transmitted when non-anchored predicts no such
relationship.

HOW THE MISMATCH IS MEASURED. A Bayesian decoder is trained on ANCHORED trials
only, so its tuning curves define the task frame, and then applied to every
200 ms bin of every non-anchored trial. The circular distance between decoded
and true position is the mismatch: how far the code is from the frame it was
anchored to.

THE CONFOUNDS, and they are serious. Gamma power varies with running speed and
with position on the track; decode error does too. A raw correlation between
them would be carried by both. Each session's gamma envelope and |error| are
therefore residualised on speed and on position -- position entering as the
sine and cosine of track phase plus a 10-bin indicator, so a profile of any
shape is removed -- and the partial correlation taken on the residuals.
Sessions are the unit of analysis, as everywhere else in this paper.

SLOW GAMMA IS THE SPECIFICITY CONTROL. The account says the mismatch drives
the fast band only. If slow gamma tracks the error just as well, the result is
about arousal or engagement rather than about an error signal.

Writes data/lfp/gamma_vs_decode_error.csv, one row per session.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import glob
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from spatial_manifolds.lfp.session import LFP_ROOT  # noqa
from spatial_manifolds.decoding.decoder import FIG, circ_err_cm, decode, tuning, wilcoxon
import matplotlib.pyplot as plt
from spatial_manifolds.lfp.gamma_decoding import GAMMA, gamma_env, partial_r, session

warnings.filterwarnings('ignore')

ROOT = str(_paths.REPO_ROOT)

FIG = str(_paths.WORK_ROOT)

OUT_CSV = _configured_file('lfp_gamma_vs_decode_error_csv', root=_paths.DATA_ROOT)

def main():
    sess = sorted(glob.glob(_configured_file('m_d_vr', root=LFP_ROOT)))
    if not sess:
        raise SystemExit(
            f'no sessions under {LFP_ROOT} -- mount the LFP volume. The '
            'behaviour and spikes are read from elsewhere and are available, '
            'but this test needs the field potential.')
    print(f'{len(sess)} LFP sessions')
    rows = []
    for d in sess:
        mo = int(d.split(_configured_file('m'))[1].split('/')[0])
        dy = int(d.split(_configured_file('d'))[1].split('/')[0])
        try:
            S = session(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True)
            raise  # Unexpected failures must not silently change the cohort.
        if S is None or S['state'].sum() < 50 or (~S['state']).sum() < 50:
            continue
        E = gamma_env(mo, dy, S['t'])
        if E is None:
            continue
        # tuning curves from ANCHORED bins define the task frame
        f_tc = tuning(S['counts'][S['state']], S['pbin'][S['state']])
        dec, _ = decode(S['counts'], f_tc)
        err = circ_err_cm(dec, S['pbin'])
        st = S['state']
        rec = dict(mouse=mo, day=dy, n_non=int((~st).sum()),
                   n_anch=int(st.sum()), err_non=float(err[~st].mean()),
                   err_anch=float(err[st].mean()))
        for nmb, _, _ in GAMMA:
            for tag, m in (('non', ~st), ('anch', st)):
                r, p = partial_r(E[nmb][m], err[m], S['spd'][m], S['pbin'][m])
                rec[f'r_{nmb}_{tag}'] = r
        rows.append(rec)
        print(f'  M{mo}D{dy}: {rec["n_non"]:4d} non-anchored bins, '
              f'err {rec["err_non"]:5.1f} cm, '
              f'fast r={rec["r_fast_non"]:+.3f} slow r={rec["r_slow_non"]:+.3f}',
              flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT_CSV, index=False)
    print(f'\n{len(R)} sessions')
    for nmb in ('fast', 'slow'):
        for tag in ('non', 'anch'):
            v = R[f'r_{nmb}_{tag}'].dropna()
            if len(v) > 5:
                print(f'  {nmb:<5} gamma, {tag:<4} trials: partial r = '
                      f'{v.mean():+.4f}  p = {wilcoxon(v).pvalue:.3g}  n = {len(v)}')
    v = (R.r_fast_non - R.r_slow_non).dropna()
    if len(v) > 5:
        print(f'  fast minus slow, non-anchored: {v.mean():+.4f}  '
              f'p = {wilcoxon(v).pvalue:.3g}')
    print(f'wrote {OUT_CSV}')
    draw()

def draw():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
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
        p_ = wilcoxon(v).pvalue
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
    rho, p_ = spearmanr(R.err_non, R.r_fast_non)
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
    main()
