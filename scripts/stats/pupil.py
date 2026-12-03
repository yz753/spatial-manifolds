"""Test pupil differences by anchoring state, position, and disengagement."""

import argparse
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon
from spatial_manifolds.common import paths
from spatial_manifolds.common.config import file_path
from spatial_manifolds.pupil.measurements import load_trials
from spatial_manifolds.pupil.profiles import position_profiles, NPOS
from spatial_manifolds.statistics.results import write_table

MIN_BINS = 3

CONTRASTS = [
    ("stopped+licking - running", "d_eng_move", "nb_eng_move"),
    ("disengaged - running (lit)", "d_dis_move_lit", "nb_dis_move_lit"),
    ("long disengaged - running", "d_dislong_move", "nb_dislong_move"),
    ("disengaged - running, UNMATCHED", "d_dis_move", "nb_dis_move"),
    ("disengaged - licking stops", "d_dis_eng", "nb_dis_eng"),
    ("state, running", "d_state_move", "nb_state_move"),
    ("state, disengaged", "d_state_dis", "nb_state_dis"),
    ("state, disengaged (no RZ)", "d_state_dis_norz", "nb_state_dis_norz"),
    ("state, licking stops", "d_state_eng", "nb_state_eng"),
    ("disengaged - running, anchored", "d_dis_move_a", "nb_dis_move_a"),
    ("disengaged - running, non-anchored", "d_dis_move_n", "nb_dis_move_n"),
    ("no-hit blocks - rest", "d_nohit", "nb_nohit"),
    ("no-hit - rest, within non-anchored", "d_nohit_in_non", "nb_nohit_in_non"),
    ("no-hit - rest, within anchored", "d_nohit_in_anch", "nb_nohit_in_anch"),
    ("no-hit blocks - hit trials", "d_nohit_vs_hit", "nb_nohit_vs_hit"),
]


def stats(v, mouse):
    """Median, Wilcoxon against zero, the same with mouse as a random effect,
    and the minimum detectable effect at 80% power."""
    v = np.asarray(v, float)
    k = np.isfinite(v)
    v, mo = v[k], np.asarray(mouse)[k]
    n = len(v)
    if n < 5:
        return dict(n=n, med=np.nan, p=np.nan, p_me=np.nan, mde=np.nan)
    p = wilcoxon(v)[1]
    try:
        d = pd.DataFrame(dict(y=v, mouse=mo))
        p_me = smf.mixedlm("y ~ 1", d, groups=d.mouse).fit(reml=False).pvalues["Intercept"]
    except Exception:
        p_me = np.nan
    return dict(
        n=n,
        med=float(np.median(v)),
        p=float(p),
        p_me=float(p_me),
        mde=float(2.8 * np.std(v, ddof=1) / np.sqrt(n)),
        n_mice=int(len(set(mo.tolist()))),
    )


def state():
    E = load_trials(verbose=False)[0]
    # Pair the two state means within mouse and day.
    W = (
        E.groupby(["mouse", "day", "anch"])
        .z_rad.mean()
        .unstack()
        .rename(columns={True: "a", False: "n"})
        .dropna()
    )
    result = wilcoxon(W.a, W.n)
    write_table(
        "pupil_state",
        [
            dict(
                comparison="mean_radius",
                n=len(W),
                estimate=(W.a - W.n).mean(),
                statistic=result.statistic,
                pvalue=result.pvalue,
            )
        ],
    )
    A, N, K = position_profiles(E)
    rows = []
    for i in range(NPOS):
        result = wilcoxon(A[:, i], N[:, i]) if np.isfinite(A[:, i] - N[:, i]).all() else None
        rows.append(
            dict(
                bin=i,
                position_cm=(i + 0.5) * (200.0 / NPOS),
                n=len(K),
                estimate=np.nanmean(A[:, i] - N[:, i]),
                statistic=result.statistic if result is not None else np.nan,
                pvalue=result.pvalue if result is not None else np.nan,
            )
        )
    write_table("pupil_position", rows)


def disengagement():
    ea = file_path("eye_anchoring_2", root=paths.DATA_ROOT)
    df = pd.read_csv(file_path("ea_pupil_disengagement_csv", EA=ea))
    df = df[df.paper_inc.astype(bool)].reset_index(drop=True)
    rows = []
    # Require sufficient contributing position bins for each contrast separately.
    for label, column, bins in CONTRASTS:
        rows.append(
            dict(comparison=column, label=label, **stats(df[column].where(df[bins] >= MIN_BINS), df.mouse))
        )
    write_table("pupil_disengagement", rows)
    k = np.isfinite(df.frac_anch_in_nohit)
    a_in, a_all = df.frac_anch_in_nohit[k].to_numpy(), df.frac_anch[k].to_numpy()
    pw = wilcoxon(a_in, a_all)[1]
    d_ = pd.DataFrame(dict(y=a_in - a_all, mouse=df.mouse[k].to_numpy()))
    try:
        pm = smf.mixedlm("y ~ 1", d_, groups=d_.mouse).fit(reml=False).pvalues["Intercept"]
    except Exception:
        pm = np.nan
    write_table(
        "pupil_nohit_fraction",
        [
            dict(
                n=int(k.sum()),
                p=pw,
                p_me=pm,
                whole_session_median=np.median(a_all),
                nohit_median=np.median(a_in),
            )
        ],
    )


def transitions():
    ea = file_path("eye_anchoring_2", root=paths.DATA_ROOT)
    z = np.load(file_path("pupil_transition_profiles", root=ea))
    window = int(z["window"])
    reports = []
    for col in ("z_rad", "z_dev"):
        for state in ("anchored", "non-anchored"):
            values = z[state + "_" + col]
            if values.size == 0:
                raise ValueError(f"No state-pure transitions into {state}")
            # Each row is a session average; pair its pre- and post-transition windows.
            pre = np.nanmean(values[:, :window], axis=1)
            post = np.nanmean(values[:, window:], axis=1)
            ok = np.isfinite(pre) & np.isfinite(post)
            if not ok.any():
                raise ValueError(f"No finite {col} transition contrasts into {state}")
            p = wilcoxon(pre[ok], post[ok])[1]
            reports.append(
                dict(
                    state=state,
                    measure=col,
                    window=window,
                    n_transitions=int(z[state + "_n"]),
                    n_sessions=int(ok.sum()),
                    mean_change=float(np.mean(post[ok] - pre[ok])),
                    p=float(p),
                )
            )
    write_table("pupil_transitions", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=["state", "disengagement", "transitions"], required=True)
    args = parser.parse_args()
    {"state": state, "disengagement": disengagement, "transitions": transitions}[args.analysis]()
