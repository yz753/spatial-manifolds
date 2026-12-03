"""Statistical comparisons for attractor figures; calculations retain their source definitions."""


def fig8_supp_attractor_more():
    """Comparisons from fig8_supp_attractor_more.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr, wilcoxon

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    ANCH, NON = ("#a8559e", "#3f9b8f")
    MIN_RELIABLE = 15

    def mixed(y):
        """Mean and p of a per-session quantity, mouse as a random effect."""
        d = y.dropna().reset_index()
        d.columns = ["mouse", "day", "y"]
        # Account for repeated sessions from the same mouse.
        r = smf.mixedlm("y ~ 1", d, groups=d.mouse).fit(reml=True)
        return (r.params.iloc[0], r.pvalues.iloc[0])

    D = pd.read_csv(_configured_file("attractor_coherence_csv", root=PS))
    BT = pd.read_csv(_configured_file("attractor_bump_by_trial_csv", root=PS))
    SPD = pd.read_csv(_configured_file("attractor_speed_cycle_csv", root=PS)).drop(columns=["n_grid"])
    pa, pn_ = (
        save_result(results, "D.bump_anch", wilcoxon(D.bump_anch).pvalue),
        save_result(results, "D.bump_non", wilcoxon(D.bump_non).pvalue),
    )
    pd_ = save_result(results, "D.bump_anch-D.bump_non", wilcoxon(D.bump_anch - D.bump_non).pvalue)
    psp = save_result(results, "D.sm_anch-D.sm_non", wilcoxon(D.sm_anch - D.sm_non).pvalue)
    WLAG = 8

    def _epochs(a):
        """State epochs, with runs shorter than three trials absorbed into the
        preceding one -- the definition of a transition used everywhere else."""
        a, out, i = a.astype(int).copy(), [], 0
        while i < len(a):
            j = i
            while j < len(a) and a[j] == a[i]:
                j += 1
            if out and j - i < 3:
                a[i:j] = a[i - 1]
                out[-1] = (out[-1][0], j, out[-1][2])
            else:
                out.append((i, j, bool(a[i])))
            i = j
        return out

    segs, slopes = ([], [])
    for (mo_s, dy_s), g in BT.groupby(["mouse", "day"]):
        g = g.sort_values("trial")
        tr_, bb_, aa_ = (g.trial.values, g.bump.values, g.anch.values)
        full = np.full(tr_.max() + 1, np.nan)
        full[tr_] = bb_
        fa = np.zeros(tr_.max() + 1, bool)
        fa[tr_] = aa_
        ep = _epochs(fa)
        for i, j, state in ep:
            # Only epochs with at least eight trials enter this trajectory summary.
            if j - i >= 8:
                seg = full[i:j]
                kk_ = np.arange(j - i)
                o = np.isfinite(seg)
                if o.sum() >= 6:
                    slopes.append((state, np.polyfit(kk_[o], seg[o], 1)[0]))
        for i, j, state in ep[1:]:
            if state or not fa[i - 1]:
                continue
            if i - WLAG < 0 or i + WLAG > len(full):
                continue
            q = full[i - WLAG : i + WLAG]
            if np.isfinite(q).sum() >= 1.4 * WLAG:
                segs.append(q)
    SEG = np.array(segs)
    step = np.nanmean(SEG[:, WLAG : WLAG + 3], 1) - np.nanmean(SEG[:, WLAG - 3 : WLAG], 1)
    p_step = save_result(results, "step[np.isfinite(step)]", wilcoxon(step[np.isfinite(step)]).pvalue)
    sl_non = np.array([v for s_, v in slopes if not s_])
    p_slope = save_result(results, "sl_non", wilcoxon(sl_non).pvalue)
    _pt = BT.groupby(["mouse", "day", "anch"]).bump.mean().unstack()
    sl_anc = np.array([v for s_, v in slopes if s_])
    save_result(results, "_pt[True]-_pt[False]", wilcoxon(_pt[True] - _pt[False]).pvalue)
    save_result(results, "sl_anc", wilcoxon(sl_anc).pvalue)
    _rows = []
    for (mo_s, dy_s), g in BT.groupby(["mouse", "day"]):
        g = g.sort_values("trial")
        fa = np.zeros(g.trial.max() + 1, bool)
        fa[g.trial.values] = g.anch.values
        ep = _epochs(fa)
        if len(ep) < 2:
            continue
        st = np.zeros(len(fa), bool)
        for i, j, s_ in ep:
            st[i:j] = s_
        sw = np.array([i for i, _, _ in ep[1:]])
        for t, b in zip(g.trial.values, g.bump.values):
            _rows.append((mo_s, dy_s, st[t], int(np.min(np.where(t >= sw, t - sw, sw - t - 1))) + 1, b))
    _R = pd.DataFrame(_rows, columns=["mouse", "day", "anch", "dist", "bump"])
    for lo, hi in ((1, 2), (3, 5), (6, 10), (11, 10**6)):
        m_ = _R[_R.dist.between(lo, hi)].groupby(["mouse", "day", "anch"]).bump.mean().unstack().dropna()
        d_ = m_[True] - m_[False]
        save_result(results, f"consecutive_{lo}_{hi}", wilcoxon(d_).pvalue)
    SPD = SPD.merge(D[["mouse", "day", "n_grid"]], on=["mouse", "day"])
    p_ea = save_result(results, "SPD.r_a-SPD.rnull_a", wilcoxon(SPD.r_a - SPD.rnull_a).pvalue)
    p_en = save_result(results, "SPD.r_n-SPD.rnull_n", wilcoxon(SPD.r_n - SPD.rnull_n).pvalue)
    p_d = save_result(results, "SPD.r_a,SPD.r_n", wilcoxon(SPD.r_a, SPD.r_n).pvalue)
    p_m = save_result(results, "SPD.rm_a,SPD.rm_n", wilcoxon(SPD.rm_a, SPD.rm_n).pvalue)
    G100 = pd.read_csv(_configured_file("attractor_speed_csv", root=PS))[
        ["mouse", "day", "slope_a", "slope_n"]
    ].merge(D[["mouse", "day", "n_grid"]], on=["mouse", "day"])
    g_a1, g_n1 = (
        save_result(results, "G100.slope_a-1", wilcoxon(G100.slope_a - 1).pvalue),
        save_result(results, "G100.slope_n-1", wilcoxon(G100.slope_n - 1).pvalue),
    )
    g_d = save_result(results, "G100.slope_a,G100.slope_n", wilcoxon(G100.slope_a, G100.slope_n).pvalue)
    g_mm, g_mp = save_result(
        results, "gain_mixed_100", mixed(G100.set_index(["mouse", "day"]).eval("slope_a - slope_n"))
    )
    _p25 = save_result(
        results, "gain_mixed_25", mixed(SPD.set_index(["mouse", "day"]).eval("slope_a - slope_n"))
    )[1]
    save_result(results, "SPD.slope_a-1", wilcoxon(SPD.slope_a - 1).pvalue)
    save_result(results, "SPD.slope_n-1", wilcoxon(SPD.slope_n - 1).pvalue)
    save_result(results, "SPD.slope_a,SPD.slope_n", wilcoxon(SPD.slope_a, SPD.slope_n).pvalue)
    RL = pd.read_csv(_configured_file("attractor_reliability_csv", root=PS))
    AG = RL.dropna(subset=["agree_a"]).assign(ag=lambda d: (d.agree_a + d.agree_n) / 2)
    k4 = AG[AG.k == 4].groupby(["mouse", "day"]).agg(ag=("ag", "first"), n=("n_grid", "first"))
    rho4, prho4 = save_result(results, "cells_agreement", spearmanr(k4.n, k4.ag))
    Db = D[D.n_grid >= MIN_RELIABLE]
    Sb = SPD[SPD.n_grid >= MIN_RELIABLE]
    p_b = save_result(results, "Db.bump_anch-Db.bump_non", wilcoxon(Db.bump_anch - Db.bump_non).pvalue)
    p_r = save_result(
        results,
        "recruited_speed_mixed",
        smf.mixedlm("d ~ 1", Sb.assign(d=Sb.r_a - Sb.r_n), groups=Sb["mouse"])
        .fit(reml=True)
        .pvalues["Intercept"],
    )
    save_result(results, "Db.bump_anch", wilcoxon(Db.bump_anch).pvalue)
    save_result(results, "Db.bump_non", wilcoxon(Db.bump_non).pvalue)
    MB = pd.read_csv(_configured_file("attractor_multibump_csv", root=PS))
    A_ = MB[MB.state == "anchored"].set_index(["mouse", "day"])
    N_ = MB[MB.state == "non-anchored"].set_index(["mouse", "day"])
    Fz = np.load(_configured_file("attractor_multibump_frames_npz", root=PS))
    F = pd.DataFrame({k: Fz[k] for k in Fz.files})
    diff = []
    for (mo, dy), g in F.groupby(["mouse", "day"]):
        q = pd.qcut(g.bump, 10, labels=False, duplicates="drop")
        if q.max() < 9:
            continue
        d_ = []
        for b in range(10):
            a, n = (g[g.state & (q == b)], g[~g.state & (q == b)])
            if len(a) > 30 and len(n) > 30:
                d_.append(n.p2.mean() - a.p2.mean())
        diff.append(dict(mouse=mo, day=dy, matched=np.mean(d_)))
    M = pd.DataFrame(diff).set_index(["mouse", "day"])
    raw = (N_.p2 - A_.p2).reindex(M.index)
    dB = (N_.bump - A_.bump).reindex(M.index)
    m1, p1 = save_result(results, "speed_raw", mixed(raw))
    m2, p2 = save_result(results, "speed_matched", mixed(M.matched))
    m3, p3 = save_result(results, "speed_adjustment", mixed(dB))
    ma, pa = save_result(results, "two_bump_anchored", mixed(A_.two - A_.two_null))
    mn, pn = save_result(results, "two_bump_nonanchored", mixed(N_.two - N_.two_null))
    mt, pt = save_result(results, "two_bump_state", mixed(N_.two - A_.two))
    cols = [
        ("d_top", A_, "top peak,\nanchored", ANCH, 1),
        ("d_top", N_, "top peak,\nnon-anch.", NON, 1),
        ("d_second", N_, "second peak,\nnon-anch.", NON, 0.45),
    ]
    for x, (k, T, lab, c, al) in enumerate(cols):
        v = T[k] - T.d_chance
        m_, p_ = save_result(results, f"two_bump_{lab}", mixed(v))
    write_values("fig8_supp_attractor_more", results)


def fig8_supp_attractor_state():
    """Comparisons from fig8_supp_attractor_state.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    D = pd.read_csv(_configured_file("attractor_coherence_csv", root=PS))
    D1 = pd.read_csv(_configured_file("attractor_coherence_s1_csv", root=PS))
    D0 = pd.read_csv(_configured_file("attractor_coherence_s0_01_csv", root=PS))
    BT = pd.read_csv(_configured_file("attractor_bump_by_trial_csv", root=PS))
    MIN_RELIABLE = 15
    pa, pn_ = (
        save_result(results, "D.bump_anch", wilcoxon(D.bump_anch).pvalue),
        save_result(results, "D.bump_non", wilcoxon(D.bump_non).pvalue),
    )
    pd_ = save_result(results, "D.bump_anch-D.bump_non", wilcoxon(D.bump_anch - D.bump_non).pvalue)
    psp = save_result(results, "D.sm_anch-D.sm_non", wilcoxon(D.sm_anch - D.sm_non).pvalue)
    WLAG = 8

    def _epochs(a):
        """State epochs, with runs shorter than three trials absorbed into the
        preceding one -- the definition of a transition used everywhere else in
        the paper, since a trial or two across the axis is a crossing rather than
        a state the population entered."""
        a, out, i = a.astype(int).copy(), [], 0
        while i < len(a):
            j = i
            while j < len(a) and a[j] == a[i]:
                j += 1
            if out and j - i < 3:
                a[i:j] = a[i - 1]
                out[-1] = (out[-1][0], j, out[-1][2])
            else:
                out.append((i, j, bool(a[i])))
            i = j
        return out

    segs, slopes, dist = ([], [], [])
    for (mo_s, dy_s), g in BT.groupby(["mouse", "day"]):
        g = g.sort_values("trial")
        tr, bb, aa = (g.trial.values, g.bump.values, g.anch.values)
        full = np.full(tr.max() + 1, np.nan)
        full[tr] = bb
        fa = np.zeros(tr.max() + 1, bool)
        fa[tr] = aa
        ep = _epochs(fa)
        for i, j, state in ep:
            if j - i >= 8:
                seg = full[i:j]
                kk = np.arange(j - i)
                o = np.isfinite(seg)
                if o.sum() >= 6:
                    slopes.append((state, np.polyfit(kk[o], seg[o], 1)[0]))
        for i, j, state in ep[1:]:
            if state or not fa[i - 1]:
                continue
            if i - WLAG < 0 or i + WLAG > len(full):
                continue
            q = full[i - WLAG : i + WLAG]
            if np.isfinite(q).sum() >= 1.4 * WLAG:
                segs.append(q)
        cl = np.concatenate([np.full(j - i, st_) for i, j, st_ in ep])
        sw = np.flatnonzero(np.diff(cl.astype(int)) != 0) + 0.5
        d = (
            np.min(np.abs(np.arange(len(fa))[:, None] - sw[None, :]), 1)
            if len(sw)
            else np.full(len(fa), np.inf)
        )
        for t, v in zip(tr, bb):
            dist.append((mo_s, dy_s, d[t], bool(cl[t]), v))
    SEG = np.array(segs)
    D2 = pd.DataFrame(dist, columns=["mouse", "day", "dist", "anch", "bump"])
    step = np.nanmean(SEG[:, WLAG : WLAG + 3], 1) - np.nanmean(SEG[:, WLAG - 3 : WLAG], 1)
    p_step = save_result(results, "step[np.isfinite(step)]", wilcoxon(step[np.isfinite(step)]).pvalue)
    sl_non = np.array([v for s_, v in slopes if not s_])
    p_slope = save_result(results, "sl_non", wilcoxon(sl_non).pvalue)
    BINS = ((0, 2, "0-2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 1000000000.0, ">10"))
    mm, ee, pp = ([], [], [])
    for lo, hi, _ in BINS:
        q = D2[(D2.dist >= lo) & (D2.dist <= hi)]
        S_ = (
            q.groupby(["mouse", "day"])
            .apply(
                lambda g: pd.Series({"a": g[g.anch].bump.mean(), "n": g[~g.anch].bump.mean()}),
                include_groups=False,
            )
            .dropna()
        )
        d_ = (S_.a - S_.n).values
        pp.append(save_result(results, f"consecutive_{lo}_{hi}", wilcoxon(d_).pvalue))
    RET = np.stack([100 * T.bump_non.values / T.bump_anch.values for T in (D0, D1, D)])
    p_sm = save_result(results, "RET[0]-RET[2]", wilcoxon(RET[0] - RET[2]).pvalue)
    import statsmodels.formula.api as smf

    SP = pd.read_csv(_configured_file("attractor_speed_csv", root=PS))
    SP = SP.merge(D[["mouse", "day", "n_grid"]], on=["mouse", "day"])
    p_ea = save_result(results, "SP.r_a-SP.rnull_a", wilcoxon(SP.r_a - SP.rnull_a).pvalue)
    p_en = save_result(results, "SP.r_n-SP.rnull_n", wilcoxon(SP.r_n - SP.rnull_n).pvalue)
    p_d = save_result(results, "SP.r_a,SP.r_n", wilcoxon(SP.r_a, SP.r_n).pvalue)
    p_dm = save_result(
        results,
        "speed_mixed",
        smf.mixedlm("d ~ 1", SP.assign(d=SP.r_a - SP.r_n), groups=SP["mouse"])
        .fit(reml=True)
        .pvalues["Intercept"],
    )
    p_m = save_result(results, "SP.rm_a,SP.rm_n", wilcoxon(SP.rm_a, SP.rm_n).pvalue)
    p_sl = save_result(results, "SP.slope_a,SP.slope_n", wilcoxon(SP.slope_a, SP.slope_n).pvalue)
    Db = D[D.n_grid >= MIN_RELIABLE]
    Sb = SP[SP.n_grid >= MIN_RELIABLE]
    p_b = save_result(results, "Db.bump_anch-Db.bump_non", wilcoxon(Db.bump_anch - Db.bump_non).pvalue)
    p_r = save_result(
        results,
        "recruited_speed_mixed",
        smf.mixedlm("d ~ 1", Sb.assign(d=Sb.r_a - Sb.r_n), groups=Sb["mouse"])
        .fit(reml=True)
        .pvalues["Intercept"],
    )
    save_result(results, "Db.bump_anch", wilcoxon(Db.bump_anch).pvalue)
    save_result(results, "Db.bump_non", wilcoxon(Db.bump_non).pvalue)
    from scipy.stats import spearmanr

    RL = pd.read_csv(_configured_file("attractor_reliability_csv", root=PS))
    AG = RL.dropna(subset=["agree_a"]).assign(ag=lambda d: (d.agree_a + d.agree_n) / 2)
    k4 = AG[AG.k == 4].groupby(["mouse", "day"]).agg(ag=("ag", "first"), n=("n_grid", "first"))
    save_result(results, "cells_agreement", spearmanr(k4.n, k4.ag))
    write_values("fig8_supp_attractor_state", results)


def fig8_supp_can_model():
    """Comparisons from fig8_supp_can_model.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import pandas as pd
    from scipy.stats import wilcoxon

    BANDS = [("theta", 6, 10), ("slow\n$\\gamma$", 30, 48), ("fast\n$\\gamma$", 60, 100)]
    LINE = [(48, 52), (98, 102), (148, 152)]
    _S = pd.read_csv(_configured_file("lfp_spectrum_by_anchoring_csv", root=_paths.DATA_ROOT))
    _S = _S[~_S.freq.apply(lambda f: any((lo <= f <= hi for lo, hi in LINE)))]
    _S = _S.pivot_table(index=["mouse", "day", "freq"], columns="state", values="log_p").reset_index()

    def measured(lo, hi):
        b = _S[(_S.freq >= lo) & (_S.freq <= hi)].groupby(["mouse", "day"])[["anch", "non"]].mean()
        return (b.anch - b.non).dropna()

    for j, (nm, lo, hi) in enumerate(BANDS):
        g = measured(lo, hi)
        p = save_result(results, f"gain_{nm}", wilcoxon(g).pvalue)
    write_values("fig8_supp_can_model", results)


def fig8_supp_can_model_2d():
    """Comparisons from fig8_supp_can_model_2d.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import pandas as pd
    from scipy.stats import wilcoxon

    BANDS = [("theta", 6, 10), ("slow\n$\\gamma$", 30, 48), ("fast\n$\\gamma$", 60, 100)]
    LINE = [(48, 52), (98, 102), (148, 152)]
    _S = pd.read_csv(_configured_file("lfp_spectrum_by_anchoring_csv", root=_paths.DATA_ROOT))
    _S = _S[~_S.freq.apply(lambda f: any((lo <= f <= hi for lo, hi in LINE)))]
    _S = _S.pivot_table(index=["mouse", "day", "freq"], columns="state", values="log_p").reset_index()

    def measured(lo, hi):
        b = _S[(_S.freq >= lo) & (_S.freq <= hi)].groupby(["mouse", "day"])[["anch", "non"]].mean()
        return (b.anch - b.non).dropna()

    for j, (nm, lo, hi) in enumerate(BANDS):
        g = measured(lo, hi)
        p = save_result(results, f"gain_{nm}", wilcoxon(g).pvalue)
    write_values("fig8_supp_can_model_2d", results)


def fig_supp_attractor_population():
    """Comparisons from fig_supp_attractor_population.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import os
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    PS = str(_paths.DATA_ROOT) + _configured_file("population_state_2")
    ANCH, NON = ("#a8559e", "#3f9b8f")
    HP = 50

    def load(sfx):
        out = dict(
            S=pd.read_csv(_configured_file("attractor_search_sessions_sfx_csv", root=PS, sfx=sfx)),
            C=pd.read_csv(_configured_file("attractor_search_cells_sfx_csv", root=PS, sfx=sfx)),
            K=pd.read_csv(_configured_file("attractor_search_curves_sfx_csv", root=PS, sfx=sfx)),
            E=pd.read_csv(_configured_file("attractor_search_eval_sfx_csv_2", root=PS, sfx=sfx)),
        )
        f = _configured_file("attractor_search_drift_sfx_csv", root=PS, sfx=sfx)
        out["D"] = pd.read_csv(f) if os.path.exists(f) else None
        return out

    def star(p):
        return f"p = {p:.1e}".replace("e-0", "e-") if p < 0.001 else f"p = {p:.2g}"

    def mixed_p(d):
        """p for a per-session difference with mouse as a random effect."""
        d = d.dropna().reset_index()
        d.columns = ["mouse", "day", "y"]
        return smf.mixedlm("y ~ 1", d, groups=d.mouse).fit(reml=True).pvalues.iloc[0]

    R_, N_ = (load(""), load("_null"))
    S_ = R_["S"].groupby(["mouse", "day"]).mean(numeric_only=True)
    pa = save_result(results, "S__both_a_minus_S__mod_a", mixed_p(S_.both_a - S_.mod_a))
    pn = save_result(results, "S__both_n_minus_S__mod_n", mixed_p(S_.both_n - S_.mod_n))
    D0 = R_["D"][R_["D"].sig == HP].set_index(["mouse", "day"])
    txt = []
    for s_i, (stt, c_st) in enumerate((("a", ANCH), ("n", NON))):
        e = D0.dropna(subset=[f"sel_{stt}", f"half_{stt}", f"un_{stt}"])
        txt.append(
            f"{('anchored' if stt == 'a' else 'non-anch.')}: chosen {e[f'sel_{stt}'].median():.2f}, half A {e[f'half_{stt}'].median():.2f} ({star(save_result(results, f'e_sel_{stt}_minus_e_half_{stt}', mixed_p(e[f'sel_{stt}'] - e[f'half_{stt}'])))});\n   vs unchosen {star(save_result(results, f'e_sel_{stt}_minus_e_un_{stt}', mixed_p(e[f'sel_{stt}'] - e[f'un_{stt}'])))}"
        )
    V = pd.read_csv(_configured_file("attractor_recruit_speed_csv", root=PS)).set_index(["mouse", "day"])
    pv = []
    for s_i, (stt, c_st) in enumerate((("a", ANCH), ("n", NON))):
        a_ = V[f"r_mod_{stt}"] - V[f"rnull_mod_{stt}"]
        b_ = V[f"r_both_{stt}"] - V[f"rnull_both_{stt}"]
        pv.append((np.median(a_), np.median(b_), save_result(results, f"speed_{stt}", mixed_p(b_ - a_))))
    write_values("fig_supp_attractor_population", results)


def fig_supp_manifold():
    """Comparisons from fig_supp_manifold.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import glob
    import os
    import numpy as np
    from scipy.stats import wilcoxon

    RES = _configured_file("manifold_supp_results", root=_paths.DATA_ROOT)

    def load_all():
        R = []
        for f in sorted(glob.glob(_configured_file("res_m_d_npz", RES=RES))):
            z = np.load(f, allow_pickle=True)
            d = dict(zip(z["dec_keys"], z["dec_vals"]))
            r = dict(key=os.path.basename(f)[:-4], n_cells=int(z["n_cells"]))
            for st in ("anch", "non"):
                H, Hs, Hc = (z[f"H_{st}"], z[f"Hs_{st}"], z[f"Hc_{st}"])
                r[f"top_{st}"] = H[0]
                r[f"null95_{st}"] = np.percentile(Hs[:, 0], 95)
                r[f"p_{st}"] = (np.sum(Hs[:, 0] >= H[0]) + 1) / (len(Hs) + 1)
                r[f"dom_{st}"] = H[0] / H[1]
                r[f"ctrl_top_{st}"] = Hc[0]
                r[f"ctrl_dom_{st}"] = Hc[0] / Hc[1]
                for e in ("pca", "umap", "cebra"):
                    r[f"dec_{e}_{st}"] = d[f"{e}_{st}"]
                    r[f"dec_{e}_{st}_null"] = d[f"{e}_{st}_null"]
            R.append(r)
        import pandas as pd

        return pd.DataFrame(R)

    D = load_all()
    p = save_result(
        results, "topology_above_null", wilcoxon(D.top_anch - D.null95_anch, D.top_non - D.null95_non).pvalue
    )
    for j, e in enumerate(("pca", "umap", "cebra")):
        p_ = save_result(results, f"decoding_{e}", wilcoxon(D[f"dec_{e}_anch"], D[f"dec_{e}_non"]).pvalue)
    write_values("fig_supp_manifold", results)


def coherence_summary():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    results = {}
    SIGMA = 2.5
    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    sfx = "" if SIGMA == 2.5 else f"_s{SIGMA:g}"
    D = pd.read_csv(
        _configured_file("attractor_coherence_csv", root=PS).replace(
            ".csv", _configured_file("sfx_csv", sfx=sfx)
        )
    )
    if len(D) > 5:

        def show(lab, v):
            v = np.asarray(v, float)
            v = v[np.isfinite(v)]
            print(
                f"  {lab:40s} {v.mean():+.4f}  p = {save_result(results, lab, wilcoxon(v).pvalue):.3g}   n = {len(v)}"
            )

        print(f"  population vector  anchored {D.pv_anch.mean():.3f}  non-anchored {D.pv_non.mean():.3f}")
        print(f"  phase-shuffled     anchored {D.null_anch.mean():.3f}  non-anchored {D.null_non.mean():.3f}")
        show("bump above shuffle, anchored", D.bump_anch)
        show("bump above shuffle, non-anchored", D.bump_non)
        show("anchored - non-anchored", D.bump_anch - D.bump_non)
        K = D.dropna(subset=["sm_anch"])
        print(f"  with running speed equated, {len(K)} sessions")
        show("speed-matched, anchored", K.sm_anch)
        show("speed-matched, non-anchored", K.sm_non)
        show("speed-matched, anchored - non-anchored", K.sm_anch - K.sm_non)
        d = (D.bump_anch - D.bump_non) / D.bump_anch
        print(
            f"  the bump keeps {100 * (1 - d.median()):.0f}% of its strength in the non-anchored state (median)"
        )
    write_values("coherence_summary", results)


def coherence_sigma_1bin():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    results = {}
    SIGMA = 1
    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    sfx = "" if SIGMA == 2.5 else f"_s{SIGMA:g}"
    D = pd.read_csv(
        _configured_file("attractor_coherence_csv", root=PS).replace(
            ".csv", _configured_file("sfx_csv", sfx=sfx)
        )
    )
    if len(D) > 5:

        def show(lab, v):
            v = np.asarray(v, float)
            v = v[np.isfinite(v)]
            print(
                f"  {lab:40s} {v.mean():+.4f}  p = {save_result(results, lab, wilcoxon(v).pvalue):.3g}   n = {len(v)}"
            )

        print(f"  population vector  anchored {D.pv_anch.mean():.3f}  non-anchored {D.pv_non.mean():.3f}")
        print(f"  phase-shuffled     anchored {D.null_anch.mean():.3f}  non-anchored {D.null_non.mean():.3f}")
        show("bump above shuffle, anchored", D.bump_anch)
        show("bump above shuffle, non-anchored", D.bump_non)
        show("anchored - non-anchored", D.bump_anch - D.bump_non)
        K = D.dropna(subset=["sm_anch"])
        print(f"  with running speed equated, {len(K)} sessions")
        show("speed-matched, anchored", K.sm_anch)
        show("speed-matched, non-anchored", K.sm_non)
        show("speed-matched, anchored - non-anchored", K.sm_anch - K.sm_non)
        d = (D.bump_anch - D.bump_non) / D.bump_anch
        print(
            f"  the bump keeps {100 * (1 - d.median()):.0f}% of its strength in the non-anchored state (median)"
        )
    write_values("coherence_sigma_1bin", results)


def coherence_sigma_0p01bin():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    results = {}
    SIGMA = 0.01
    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    sfx = "" if SIGMA == 2.5 else f"_s{SIGMA:g}"
    D = pd.read_csv(
        _configured_file("attractor_coherence_csv", root=PS).replace(
            ".csv", _configured_file("sfx_csv", sfx=sfx)
        )
    )
    if len(D) > 5:

        def show(lab, v):
            v = np.asarray(v, float)
            v = v[np.isfinite(v)]
            print(
                f"  {lab:40s} {v.mean():+.4f}  p = {save_result(results, lab, wilcoxon(v).pvalue):.3g}   n = {len(v)}"
            )

        print(f"  population vector  anchored {D.pv_anch.mean():.3f}  non-anchored {D.pv_non.mean():.3f}")
        print(f"  phase-shuffled     anchored {D.null_anch.mean():.3f}  non-anchored {D.null_non.mean():.3f}")
        show("bump above shuffle, anchored", D.bump_anch)
        show("bump above shuffle, non-anchored", D.bump_non)
        show("anchored - non-anchored", D.bump_anch - D.bump_non)
        K = D.dropna(subset=["sm_anch"])
        print(f"  with running speed equated, {len(K)} sessions")
        show("speed-matched, anchored", K.sm_anch)
        show("speed-matched, non-anchored", K.sm_non)
        show("speed-matched, anchored - non-anchored", K.sm_anch - K.sm_non)
        d = (D.bump_anch - D.bump_non) / D.bump_anch
        print(
            f"  the bump keeps {100 * (1 - d.median()):.0f}% of its strength in the non-anchored state (median)"
        )
    write_values("coherence_sigma_0p01bin", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        required=True,
        choices=[
            "coherence_summary",
            "coherence_sigma_1bin",
            "coherence_sigma_0p01bin",
            "fig8_supp_attractor_more",
            "fig8_supp_attractor_state",
            "fig8_supp_can_model",
            "fig8_supp_can_model_2d",
            "fig_supp_attractor_population",
            "fig_supp_manifold",
        ],
    )
    args = parser.parse_args()
    analyses = {
        "coherence_summary": coherence_summary,
        "coherence_sigma_1bin": coherence_sigma_1bin,
        "coherence_sigma_0p01bin": coherence_sigma_0p01bin,
        "fig8_supp_attractor_more": fig8_supp_attractor_more,
        "fig8_supp_attractor_state": fig8_supp_attractor_state,
        "fig8_supp_can_model": fig8_supp_can_model,
        "fig8_supp_can_model_2d": fig8_supp_can_model_2d,
        "fig_supp_attractor_population": fig_supp_attractor_population,
        "fig_supp_manifold": fig_supp_manifold,
    }
    analyses[args.analysis]()
