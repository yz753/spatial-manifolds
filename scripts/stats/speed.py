"""Calculate speed-gain intervals and mouse-intercept tests used in the figures."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from spatial_manifolds.common.config import file_path as _configured_file
from spatial_manifolds.lfp.speed_glm import OUT
from spatial_manifolds.lfp.speed_summary import GROUP_ORDER, hboot, load, per_session
from spatial_manifolds.statistics.results import write_values


def main():
    D = load()
    SS = pd.read_csv(_configured_file("speed_state_glm_sessions_csv", root=OUT)).dropna(
        subset=["dec_r_a", "dec_r_n"]
    )
    rng = np.random.default_rng(0)
    RES, RES0, PS_ = {}, {}, {}
    for g in GROUP_ORDER:
        for cols, store in (
            ({}, RES),
            (dict(col_n="b_n_nopos", col_i="b_int_nopos", col_se="se_int_nopos"), RES0),
        ):
            S = per_session(D[D.group == g], **cols)
            S = S[S.n >= 2]
            # Resample mice and sessions for the gain interval.
            lo, hi = hboot(S, rng)
            p = smf.mixedlm("b_i ~ 1", S, groups=S["mouse"]).fit(reml=True).pvalues["Intercept"]
            store[g] = dict(pct=100 * S.b_i.mean() / S.b_n.mean(), lo=lo, hi=hi, p=p)

    # Test within-session state differences with a mouse random intercept.
    paired = {}
    for name, ca, cn in [("D", "dec_r_a", "dec_r_n"), ("E", "sres_sd_a", "sres_sd_n")]:
        a, n = SS[ca].values, SS[cn].values
        paired[name] = (
            smf.mixedlm("d ~ 1", SS.assign(d=a - n), groups=SS["mouse"]).fit(reml=True).pvalues["Intercept"]
        )
    write_values("speed_tuning", dict(held=RES, unadjusted=RES0, paired=paired))


def speed_gain_summary():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    results = {}
    """Summarise speed-state GLM gains by open-field and waveform class.
    Use hierarchical mouse/session bootstrap intervals and mouse-intercept mixed models.
    """
    from spatial_manifolds.common.config import file_path as _configured_file
    import numpy as np, pandas as pd
    import statsmodels.formula.api as smf
    from spatial_manifolds.lfp.speed_summary import GROUP_ORDER, ROOT, hboot, load, per_session

    def summarise(D, label="", **cols):
        rng = np.random.default_rng(0)
        res = {}
        for grp in GROUP_ORDER:
            S = per_session(D[D.group == grp], **cols)
            S = S[S.n >= 2]
            pct = 100 * S.b_i.mean() / S.b_n.mean()
            lo, hi = hboot(S, rng)
            m = smf.mixedlm("b_i ~ 1", S, groups=S["mouse"]).fit(reml=True)
            res[grp] = dict(
                pct=pct,
                lo=lo,
                hi=hi,
                p=float(m.pvalues["Intercept"]),
                gain_n=S.b_n.mean(),
                gain_a=(S.b_n + S.b_i).mean(),
                n_sess=len(S),
                n_mice=S.mouse.nunique(),
                n_cells=int(D[D.group == grp].shape[0]),
                up=int((S.b_i > 0).sum()),
            )
            r = res[grp]
            print(
                f"  {label}{grp:24s} gain {r['gain_n']:+.4f} -> {r['gain_a']:+.4f} per 10 cm/s; change {pct:+.1f}% (95% CI {lo:+.1f} to {hi:+.1f}), mixed p = {r['p']:.3g}; {r['n_cells']} cells, {r['n_sess']} sessions, {r['n_mice']} mice"
            )
        return res

    D = load()
    print(f"{len(D)} MEC cells, {D.groupby(['mouse', 'day']).ngroups} sessions, {D.mouse.nunique()} mice")
    print("position held (the model):")
    save_result(results, "held", summarise(D))
    print("without position terms (what position does):")
    save_result(
        results,
        "unadjusted",
        summarise(D, "nopos ", col_n="b_n_nopos", col_i="b_int_nopos", col_se="se_int_nopos"),
    )
    S = pd.read_csv(_configured_file("lfp_speed_state_glm_sessions_csv", root=ROOT)).dropna(
        subset=["dec_r_a", "dec_r_n"]
    )
    from scipy.stats import wilcoxon

    for a, n_, lab in (
        ("dec_r_a", "dec_r_n", "decoding of unexpected speed r"),
        ("sres_sd_a", "sres_sd_n", "SD of unexpected speed (cm/s)"),
    ):
        m = save_result(
            results,
            f"mixed_{lab}",
            smf.mixedlm("d ~ 1", S.assign(d=S[a] - S[n_]), groups=S["mouse"]).fit(reml=True),
        )
        print(
            f"  {lab}: anchored {S[a].median():.3f} vs {S[n_].median():.3f}; {(S[a] > S[n_]).sum()} of {len(S)} higher anchored; Wilcoxon p = {save_result(results, f'paired_{lab}', wilcoxon(S[a], S[n_]).pvalue):.3g}; mixed p = {m.pvalues['Intercept']:.3g}"
        )
    write_values("speed_gain_summary", results)


def speed_theta_controls():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    results = {}
    """Controls for the speed-theta gain result."""
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import warnings

    warnings.filterwarnings("ignore")
    import numpy as np, pandas as pd
    from scipy.stats import pearsonr, wilcoxon

    rng = np.random.default_rng(0)
    T = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file("lfp_theta_frequency_csv"))
    T["anch"] = T.anch.astype(bool)
    MINTR = 15

    def slope(x, y):
        return np.polyfit(x, y, 1)[0]

    rows = []
    for (mo, dy), d in T.groupby(["mouse", "day"]):
        a, n = (d[d.anch], d[~d.anch])
        if len(a) < MINTR or len(n) < MINTR:
            continue
        rows.append(
            dict(
                sd_a=a.speed.std(),
                sd_n=n.speed.std(),
                r_a=pearsonr(a.speed, a.amp)[0],
                r_n=pearsonr(n.speed, n.amp)[0],
                sl_a=slope(a.speed, a.amp),
                sl_n=slope(n.speed, n.amp),
                ra_hz=pearsonr(a.speed, a.inst_hz)[0],
                rn_hz=pearsonr(n.speed, n.inst_hz)[0],
                sla_hz=slope(a.speed, a.inst_hz),
                sln_hz=slope(n.speed, n.inst_hz),
            )
        )
    R = pd.DataFrame(rows)
    print(
        f"speed SD   anchored {R.sd_a.mean():.2f}  non {R.sd_n.mean():.2f}  p = {save_result(results, 'speed_sd', wilcoxon(R.sd_a, R.sd_n).pvalue):.3g}  ({(R.sd_a > R.sd_n).sum()}/{len(R)} wider when anchored)"
    )
    print(
        f"raw slope  amp  anchored {R.sl_a.mean():+.4f}  non {R.sl_n.mean():+.4f}  p = {save_result(results, 'amplitude_slope', wilcoxon(R.sl_a, R.sl_n).pvalue):.3g}"
    )
    print(
        f"raw slope  freq anchored {R.sla_hz.mean():+.5f}  non {R.sln_hz.mean():+.5f}  p = {save_result(results, 'frequency_slope', wilcoxon(R.sla_hz, R.sln_hz).pvalue):.3g}"
    )
    import scipy.stats as ss

    dr, dsd = ((R.r_a - R.r_n).values, (R.sd_a - R.sd_n).values)
    print(
        f"  dr vs dSD across sessions: rho = {save_result(results, 'attenuation', ss.spearmanr(dr, dsd))[0]:+.3f}, p = {save_result(results, 'attenuation', ss.spearmanr(dr, dsd))[1]:.3g}"
    )

    def gain(d, mask):
        a, n = (d[mask], d[~mask])
        if len(a) < MINTR or len(n) < MINTR:
            return np.nan
        return slope(a.speed, a.amp) - slope(n.speed, n.amp)

    obs, nulls = ([], [])
    for (mo, dy), d in T.groupby(["mouse", "day"]):
        d = d.sort_values("trial")
        m = d.anch.values
        if m.sum() < MINTR or (~m).sum() < MINTR:
            continue
        obs.append(gain(d, m))
        nulls.append([gain(d, np.roll(m, k)) for k in rng.integers(1, len(m), 200)])
    obs = np.array(obs)
    nulls = np.array(nulls)
    nm = np.nanmean(nulls, axis=0)
    print(f"\ncircular-shift null (200x, state vector rolled within session):")
    print(f"  observed mean gain difference {np.nanmean(obs):+.4f}")
    print(
        f"  null mean {np.nanmean(nm):+.4f}  sd {np.nanstd(nm):.4f}  p = {save_result(results, 'state_shift', (np.sum(nm <= np.nanmean(obs)) + 1) / (len(nm) + 1)):.4g}"
    )
    keep = []
    for (mo, dy), d in T.groupby(["mouse", "day"]):
        a, n = (d[d.anch], d[~d.anch])
        if len(a) < MINTR or len(n) < MINTR:
            continue
        lo = max(a.speed.quantile(0.05), n.speed.quantile(0.05))
        hi = min(a.speed.quantile(0.95), n.speed.quantile(0.95))
        a2, n2 = (a[a.speed.between(lo, hi)], n[n.speed.between(lo, hi)])
        if len(a2) < MINTR or len(n2) < MINTR:
            continue
        keep.append(
            (
                slope(a2.speed, a2.amp),
                slope(n2.speed, n2.amp),
                pearsonr(a2.speed, a2.amp)[0],
                pearsonr(n2.speed, n2.amp)[0],
            )
        )
    K = np.array(keep)
    print(f"\ncommon speed support ({len(K)} sessions, 5-95% overlap):")
    print(
        f"  slope anchored {K[:, 0].mean():+.4f}  non {K[:, 1].mean():+.4f}  p = {save_result(results, 'matched_slope', wilcoxon(K[:, 0], K[:, 1]).pvalue):.3g}"
    )
    print(
        f"  r     anchored {np.tanh(np.arctanh(K[:, 2]).mean()):+.3f}  non {np.tanh(np.arctanh(K[:, 3]).mean()):+.3f}  p = {save_result(results, 'matched_correlation', wilcoxon(K[:, 2], K[:, 3]).pvalue):.3g}"
    )
    write_values("speed_theta_controls", results)


def speed_theta_windows():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import pandas as pd
    from scipy.stats import wilcoxon, spearmanr, binomtest

    results = {}
    R = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file("lfp_speed_theta_timecourse_csv"))
    WIN = 25
    neg = (R.rho < 0).sum()
    from scipy.stats import binomtest

    print(f"{len(R)} sessions, window {WIN} trials")
    print(
        f"  per-session rho: median {R.rho.median():+.3f}, {neg}/{len(R)} negative, sign test p = {save_result(results, 'negative_sessions', binomtest(neg, len(R)).pvalue):.3g}"
    )
    print(f"  vs 0 (Wilcoxon): p = {save_result(results, 'coupling_above_zero', wilcoxon(R.rho).pvalue):.3g}")
    print(
        f"  individually significant against own shift null: {(R.p < 0.05).sum()}/{len(R)} ({(R[R.p < 0.05].rho < 0).sum()} of them negative)"
    )
    P = R.dropna(subset=["r_anch", "r_non"])
    print(
        f"  window r when mostly anchored {P.r_anch.mean():+.3f} vs mostly non {P.r_non.mean():+.3f}, p = {save_result(results, 'coupling_state', wilcoxon(P.r_anch, P.r_non).pvalue):.3g}  (n = {len(P)})"
    )
    print(f"  state blocks per session: median {R.nblk.median():.0f}, range {R.nblk.min()}-{R.nblk.max()}")
    print(
        f"  rho vs n blocks: rho = {save_result(results, 'state_blocks', spearmanr(R.rho, R.nblk))[0]:+.3f}, p = {save_result(results, 'state_blocks', spearmanr(R.rho, R.nblk))[1]:.3g}"
    )
    write_values("speed_theta_windows", results)


def regional_speed_theta():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    import pandas as pd
    from scipy.stats import wilcoxon

    results = {}
    from spatial_manifolds.lfp.session import OUT

    A = pd.read_csv(_configured_file("region_speed_slope_csv", root=OUT))
    A["d"] = A.nslope_a - A.nslope_n
    print("\n--- TEST 1: normalised speed->theta slope by region (session medians)")
    for fam, d in A.groupby("family"):
        g = d.groupby(["mouse", "day"])[["nslope_a", "nslope_n"]].median().dropna()
        if len(g) < 5:
            print(f"  {fam:20s} only {len(g)} sessions, skipped")
            continue
        p = save_result(results, f"normalised_{fam}", wilcoxon(g.nslope_a, g.nslope_n).pvalue)
        ch = 100 * (g.nslope_a.median() - g.nslope_n.median()) / abs(g.nslope_n.median())
        r = d.groupby(["mouse", "day"])[["slope_a", "slope_n"]].median().dropna()
        pr = save_result(results, f"raw_{fam}", wilcoxon(r.slope_a, r.slope_n).pvalue)
        print(
            f"  {fam:20s} nslope anchored {g.nslope_a.median():+.5f}  non {g.nslope_n.median():+.5f}  ({ch:+6.1f}%)  p = {p:.3g}   [raw {r.slope_a.median():+.4f} vs {r.slope_n.median():+.4f}, p = {pr:.3g}]  n = {len(g)} sessions, {len(d)} groups"
        )
    print("\n--- TEST 2: MEC laminar profile of the change (nslope anchored - non)")
    E = A[A.family == "MEC"]
    for lay, d in E.groupby("layer"):
        g = d.groupby(["mouse", "day"])["d"].median().dropna()
        if len(g) < 5:
            continue
        print(
            f"  {lay:8s} {g.median():+.5f}  p = {save_result(results, f'layer_{lay}', wilcoxon(g).pvalue):.3g}  ({len(g)} sessions, {len(d)} groups)"
        )
    from scipy.stats import kruskal

    med = E.groupby(["mouse", "day", "layer"]).d.median().reset_index()
    grp = [g.d.values for _, g in med.groupby("layer") if len(g) >= 5]
    if len(grp) > 2:
        print(
            f"  Kruskal-Wallis across layers (session medians): p = {save_result(results, 'layers', kruskal(*grp).pvalue):.3g}"
        )
    write_values("regional_speed_theta", results)


def speed_theta_coupling():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon, ttest_1samp

    results = {}
    MINTR = 15
    T = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file("lfp_theta_frequency_csv"))
    T["anch"] = T.anch.astype(bool)
    R = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file("lfp_speed_theta_coupling_csv"))
    fz = lambda x: np.arctanh(np.clip(x, -0.999, 0.999))
    for y, lab in (("amp", "theta amplitude"), ("inst_hz", "theta frequency")):
        ra, rn = (R[f"r_anch_{y}"], R[f"r_non_{y}"])
        w = save_result(results, f"correlation_{y}", wilcoxon(ra, rn))
        print(f"--- speed vs {lab} ---")
        print(
            f"  within-state r   anchored {np.tanh(fz(ra).mean()):+.3f}   non-anchored {np.tanh(fz(rn).mean()):+.3f}   Wilcoxon p = {w.pvalue:.3g}  ({(ra > rn).sum()}/{len(R)} higher when anchored)"
        )
        sl_a, sl_n = (R[f"slope_anch_{y}"], R[f"slope_non_{y}"])
        ti = save_result(results, f"gain_{y}", ttest_1samp(R[f"inter_{y}"], 0))
        print(
            f"  slope            anchored {sl_a.mean():+.4f}   non-anchored {sl_n.mean():+.4f}   per unit speed"
        )
        print(
            f"  GAIN  (speed x state)  mean {R[f'inter_{y}'].mean():+.4f}, t p = {ti.pvalue:.3g}, {(R[f'p_inter_{y}'] < 0.05).sum()}/{len(R)} sessions individually p<.05"
        )
        print(
            f"  OFFSET (state)         mean {R[f'state_{y}'].mean():+.4f}, t p = {save_result(results, f'offset_{y}', ttest_1samp(R[f'state_{y}'], 0).pvalue):.3g}, {(R[f'p_state_{y}'] < 0.05).sum()}/{len(R)} sessions individually p<.05\n"
        )
    trim = []
    for (mo, dy), d in T.groupby(["mouse", "day"]):
        a, n = (d[d.anch], d[~d.anch])
        if len(a) < MINTR or len(n) < MINTR:
            continue
        lo = max(a.speed.quantile(0.05), n.speed.quantile(0.05))
        hi = min(a.speed.quantile(0.95), n.speed.quantile(0.95))
        a, n = (a[a.speed.between(lo, hi)], n[n.speed.between(lo, hi)])
        if len(a) < MINTR or len(n) < MINTR:
            continue
        trim.append((np.polyfit(a.speed, a.amp, 1)[0], np.polyfit(n.speed, n.amp, 1)[0]))
    trim = np.array(trim)
    save_result(results, "trim", trim)
    save_result(results, "matched_slope", wilcoxon(trim[:, 0], trim[:, 1]).pvalue)
    write_values("speed_theta_coupling", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        choices=[
            "figure",
            "speed_gain_summary",
            "speed_theta_controls",
            "speed_theta_windows",
            "regional_speed_theta",
            "speed_theta_coupling",
        ],
        default="figure",
    )
    args = parser.parse_args()
    analyses = {
        "figure": main,
        "speed_gain_summary": speed_gain_summary,
        "speed_theta_controls": speed_theta_controls,
        "speed_theta_windows": speed_theta_windows,
        "regional_speed_theta": regional_speed_theta,
        "speed_theta_coupling": speed_theta_coupling,
    }
    analyses[args.analysis]()
