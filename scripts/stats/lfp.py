"""Statistical comparisons for lfp figures; calculations retain their source definitions."""


def fig7_theta_gamma():
    """Comparisons from fig7_theta_gamma.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import glob
    import os
    import numpy as np
    import pandas as pd
    from scipy.stats import fisher_exact, pearsonr, wilcoxon

    def merged_or_shards(stem):
        """Use the merged CSV when present; otherwise read worker shards."""
        if os.path.exists(stem + ".csv"):
            return [stem + ".csv"]
        return sorted(glob.glob(stem + _configured_file("w_csv")))

    MIN_TRIALS = 8
    LINE = [(48, 52), (98, 102), (148, 152)]
    PBANDS = [
        ("delta", 2, 5),
        ("theta", 6, 10),
        ("beta", 12, 20),
        ("slow\ngamma", 30, 48),
        ("high\ngamma", 100, 150),
    ]

    def not_mains(f):
        return not any((lo <= f <= hi for lo, hi in LINE))

    S = pd.concat(
        [
            pd.read_csv(f)
            for f in merged_or_shards(_configured_file("lfp_spectrum_by_anchoring", root=_paths.DATA_ROOT))
        ],
        ignore_index=True,
    )
    P = pd.concat(
        [
            pd.read_csv(f)
            for f in merged_or_shards(_configured_file("lfp_pac_by_anchoring", root=_paths.DATA_ROOT))
        ],
        ignore_index=True,
    )
    _n = S.drop_duplicates(["mouse", "day", "state"]).pivot_table(
        index=["mouse", "day"], columns="state", values="n_trials"
    )
    # Apply the trial-count threshold to the available state counts per session.
    KEEP = set(_n[_n.min(axis=1) >= MIN_TRIALS].index)
    S = S[[k in KEEP for k in zip(S.mouse, S.day)]].copy()
    P = P[[k in KEEP for k in zip(P.mouse, P.day)]]
    S["whit"] = S.log_p + np.log10(S.freq)
    S["rel"] = S.whit - S.groupby(["mouse", "day"]).whit.transform("mean")
    W = S.pivot_table(index=["mouse", "day", "freq"], columns="state", values="z").dropna().reset_index()
    W["d"] = W.anch - W.non
    # Exclude mains frequencies and harmonics from band comparisons.
    Wok = W[W.freq.map(not_mains)]

    def pband(lo, hi):
        return Wok[(Wok.freq >= lo) & (Wok.freq < hi)].groupby(["mouse", "day"]).d.mean()

    TR = pd.concat([pband(30, 48).rename("slow"), pband(60, 100).rename("fast")], axis=1).dropna()
    TR["shift"] = TR.slow - TR.fast
    TR["sum"] = TR.slow + TR.fast
    TR["broad"] = Wok.groupby(["mouse", "day"]).d.mean()
    _LP = (
        S.pivot_table(index=["mouse", "day", "freq"], columns="state", values="log_p").dropna().reset_index()
    )
    _LP["d"] = _LP.anch - _LP.non
    _LP = _LP[_LP.freq.map(not_mains)]
    _lb = lambda lo, hi: _LP[(_LP.freq >= lo) & (_LP.freq < hi)].groupby(["mouse", "day"]).d.mean()
    LPSUM = (_lb(30, 48) + _lb(60, 100)).dropna()
    LPSUM_BW = (_lb(30, 48) * 18 + _lb(60, 100) * 40).dropna()
    P_SUM = save_result(results, "band_sum", wilcoxon(TR["sum"]).pvalue)
    P_SHIFT = save_result(results, "band_shift", wilcoxon(TR["shift"]).pvalue)
    P_BROAD = save_result(results, "broadband", wilcoxon(TR["broad"]).pvalue)
    R_SF, _ = save_result(results, "band_correlation", pearsonr(TR.slow, TR.fast))
    _su, _fd = (TR.slow > 0, TR.fast < 0)
    TAB = [
        [int((_su & _fd).sum()), int((_su & ~_fd).sum())],
        [int((~_su & _fd).sum()), int((~_su & ~_fd).sum())],
    ]
    P_QUAD = save_result(results, "band_quadrant", fisher_exact(TAB)[1])
    save_result(results, "log_power_sum", wilcoxon(LPSUM).pvalue)
    save_result(results, "weighted_log_power_sum", wilcoxon(LPSUM_BW).pvalue)
    for j, (nm, lo, hi) in enumerate(PBANDS):
        g = pband(lo, hi).dropna()
        p = save_result(results, f"power_{nm}", wilcoxon(g).pvalue)
    for j, b in enumerate(["slow_gamma", "fast_gamma"]):
        g = P[P.band == b].groupby(["mouse", "day", "state"]).mi_excess.mean().unstack().dropna() * 1000.0
        p = save_result(results, f"coupling_{b}", wilcoxon(g.anch, g.non).pvalue)
    write_values("fig7_theta_gamma", results)


def fig7_spectrum_pac():
    """Comparisons from fig7_spectrum_pac.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import glob
    import os
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    def merged_or_shards(stem):
        """Use the merged CSV when present; otherwise read worker shards."""
        if os.path.exists(stem + ".csv"):
            return [stem + ".csv"]
        return sorted(glob.glob(stem + _configured_file("w_csv")))

    BANDS = [
        ("delta", 1, 4),
        ("theta", 6, 10),
        ("beta", 12, 20),
        ("slow\ngamma", 30, 48),
        ("mid\ngamma", 60, 100),
        ("high\ngamma", 100, 150),
        ("HFO", 150, 250),
    ]
    LINE = [(48, 52), (98, 102), (148, 152), (198, 202)]

    def not_mains(f):
        return not any((lo <= f <= hi for lo, hi in LINE))

    S = pd.concat(
        [
            pd.read_csv(f)
            for f in merged_or_shards(_configured_file("lfp_spectrum_by_anchoring", root=_paths.DATA_ROOT))
        ],
        ignore_index=True,
    )
    P = pd.concat(
        [
            pd.read_csv(f)
            for f in merged_or_shards(_configured_file("lfp_pac_by_anchoring", root=_paths.DATA_ROOT))
        ],
        ignore_index=True,
    )
    MIN_TRIALS = 8
    _n = S.drop_duplicates(["mouse", "day", "state"]).pivot_table(
        index=["mouse", "day"], columns="state", values="n_trials"
    )
    KEEP = set(_n[_n.min(axis=1) >= MIN_TRIALS].index)
    S = S[[k in KEEP for k in zip(S.mouse, S.day)]]
    P = P[[k in KEEP for k in zip(P.mouse, P.day)]]
    S = S.copy()
    S["whit"] = S.log_p + np.log10(S.freq)
    S["rel"] = S.whit - S.groupby(["mouse", "day"]).whit.transform("mean")
    W = S.pivot_table(index=["mouse", "day", "freq"], columns="state", values="z").dropna().reset_index()
    W["d"] = W.anch - W.non
    for j, (nm, lo, hi) in enumerate(BANDS):
        g = (
            W[(W.freq >= lo) & (W.freq < hi) & W.freq.map(not_mains)]
            .groupby(["mouse", "day"])
            .d.mean()
            .dropna()
        )
        p = save_result(results, f"power_{nm}", wilcoxon(g).pvalue)
    for j, b in enumerate(["slow_gamma", "fast_gamma"]):
        g = P[P.band == b].groupby(["mouse", "day", "state"]).mi_excess.mean().unstack().dropna()
        p = save_result(results, f"coupling_{b}", wilcoxon(g.anch, g.non).pvalue)
    write_values("fig7_spectrum_pac", results)


def fig7_supp_comodulogram():
    """Comparisons from fig7_supp_comodulogram.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    from scipy.stats import wilcoxon

    z = np.load(_configured_file("lfp_theta_phase_comodulogram_npz", root=_paths.DATA_ROOT))
    A, N, f = (z["anch"], z["non"], z["freqs"])
    NP = int(z["n_phase"])
    cent = np.linspace(-np.pi, np.pi, NP + 1)[:-1] + np.pi / NP
    SLOW, FAST = ((30.0, 48.0), (60.0, 100.0))

    def band_phase(M, lo, hi):
        """Preferred theta phase per session, over one frequency band."""
        m = (f >= lo) & (f <= hi)
        r = M[:, m, :].mean(1)
        return np.angle((r * np.exp(1j * cent)[None, :]).sum(1))

    def paired(a, b):
        """Wrapped within-session difference, its circular mean, and a p value."""
        d = np.degrees(np.angle(np.exp(1j * (a - b))))
        return (
            float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(d)))))),
            float(np.median(d)),
            float(wilcoxon(d).pvalue),
            d,
        )

    STATS = {}
    for _nm, (_lo, _hi) in (("slow", SLOW), ("fast", FAST)):
        _pa, _pn = (band_phase(A, _lo, _hi), band_phase(N, _lo, _hi))
        STATS[_nm] = save_result(results, f"state_{_nm}", paired(_pa, _pn))
    for _tag, _M in (("anchored", A), ("non-anchored", N)):
        _m, _md, _p, _ = save_result(
            results, f"separation_{_tag}", paired(band_phase(_M, *SLOW), band_phase(_M, *FAST))
        )
    _m, _md, _p, _ = save_result(
        results,
        "separation_state",
        paired(band_phase(A, *SLOW) - band_phase(A, *FAST), band_phase(N, *SLOW) - band_phase(N, *FAST)),
    )
    LAYERS = ["ENTm1", "ENTm2", "ENTm3", "ENTm5", "ENTm6"]
    REF_LAYER = "ENTm2"
    zd = np.load(_configured_file("lfp_theta_depth_profile_npz", root=_paths.DATA_ROOT), allow_pickle=True)
    SESS = sorted({k.split("__")[0] for k in zd.files})
    rows = {L: {"a": [], "n": []} for L in LAYERS}
    for _s in SESS:
        lay = zd[f"{_s}__layer"]
        if (lay == REF_LAYER).sum() == 0:
            continue
        for _tag, _key in (("a", "phase_anch"), ("n", "phase_non")):
            ph = zd[f"{_s}__{_key}"]
            ref = np.angle(np.mean(np.exp(1j * ph[lay == REF_LAYER])))
            for L in LAYERS:
                m = lay == L
                rows[L][_tag].append(np.angle(np.mean(np.exp(1j * (ph[m] - ref)))) if m.sum() else np.nan)
    PH = {t: np.array([np.array(rows[L][t], float) for L in LAYERS]) for t in "an"}
    for i, L in enumerate(LAYERS):
        a, n_ = (PH["a"][i], PH["n"][i])
        m = np.isfinite(a) & np.isfinite(n_)
        d = np.degrees(np.angle(np.exp(1j * (a[m] - n_[m]))))
        pv = (
            save_result(results, f"laminar_{L}", wilcoxon(d).pvalue)
            if m.sum() >= 5 and L != REF_LAYER
            else np.nan
        )
    write_values("fig7_supp_comodulogram", results)


def fig7_supp_gamma_locking():
    """Comparisons from fig7_supp_gamma_locking.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    ORDER = ["grid", "non-grid spatial", "non-spatial", "putative interneuron"]
    BANDS = [("slow", "slow gamma\n30–48 Hz"), ("fast", "fast gamma\n60–100 Hz")]
    D = pd.read_csv(_configured_file("lfp_gamma_locking_csv", root=_paths.DATA_ROOT))
    D = D[D.identity.isin(ORDER)].copy()
    for j, (bn, _) in enumerate(BANDS):
        s = (
            D.assign(i=D.identity == "putative interneuron")
            .groupby(["mouse", "day", "i"])[f"ppc_{bn}_a"]
            .median()
            .unstack()
            .dropna()
        )
        p = save_result(results, f"identity_{bn}", wilcoxon(s[True], s[False]).pvalue)
    lag = {}
    for bn, _ in BANDS:
        rows = []
        for (mo, dy), g in D.groupby(["mouse", "day"]):
            a = g[g.identity == "putative interneuron"][f"phi_{bn}_a"].dropna()
            b = g[g.identity != "putative interneuron"][f"phi_{bn}_a"].dropna()
            if len(a) < 4 or len(b) < 10:
                continue
            rows.append(
                np.degrees(
                    np.angle(
                        np.exp(1j * (np.angle(np.mean(np.exp(1j * a))) - np.angle(np.mean(np.exp(1j * b)))))
                    )
                )
            )
        lag[bn] = np.array(rows)
    for j, (bn, _) in enumerate(BANDS):
        v = lag[bn]
        p = save_result(results, f"lag_{bn}", wilcoxon(v).pvalue)
    labs, ps = ([], [])
    for bn, _ in BANDS:
        for who, m in (
            ("int", D.identity == "putative interneuron"),
            ("rest", D.identity != "putative interneuron"),
        ):
            s = D[m].groupby(["mouse", "day"])[[f"ppc_{bn}_a", f"ppc_{bn}_n"]].median().dropna()
            ps.append((s[f"ppc_{bn}_a"], s[f"ppc_{bn}_n"]))
    raw = save_result(results, "state_raw", [wilcoxon(a, n).pvalue for a, n in ps])
    order = np.argsort(raw)
    run = 0.0
    holm = np.empty(len(raw))
    for r_, i_ in enumerate(order):
        run = max(run, raw[i_] * (len(raw) - r_))
        holm[i_] = min(run, 1.0)
    save_result(results, "state_holm", holm)
    write_values("fig7_supp_gamma_locking", results)


def fig7_supp_gamma_envelope():
    import numpy as np

    """Comparisons from fig7_supp_gamma_envelope.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import pandas as pd
    from scipy.stats import wilcoxon

    CINT, CPRN = ("#d95f02", "#555555")
    BANDS = [("slow", "slow gamma\n30–48 Hz"), ("fast", "fast gamma\n60–100 Hz")]
    D = pd.read_csv(_configured_file("lfp_gamma_envelope_rate_csv", root=_paths.DATA_ROOT))
    S = D.groupby(["mouse", "day", "band"]).median(numeric_only=True).reset_index()
    for b, _ in BANDS:
        g = S[S.band == b][["r_int_own", "r_int", "r_int_far"]].dropna()
        save_result(results, f"own_vs_window_{b}", wilcoxon(g.r_int_own, g.r_int).pvalue)
        save_result(results, f"window_vs_far_{b}", wilcoxon(g.r_int, g.r_int_far).pvalue)
    for j, (b, _) in enumerate(BANDS):
        g = S[S.band == b][["r_int", "r_princ"]].dropna()
        p = save_result(results, f"identity_{b}", wilcoxon(g.r_int, g.r_princ).pvalue)
    for j, (b, _) in enumerate(BANDS):
        for i, (c_, col_, lab) in enumerate((("z_int", CINT, "interneuron"), ("z_princ", CPRN, "principal"))):
            v = S[S.band == b][c_].dropna().values
            p = save_result(results, f"above_null_{b}_{c_}", wilcoxon(v).pvalue)
    piv = S.pivot_table(index=["mouse", "day"], columns="band", values=["r_int", "r_princ"]).dropna()
    dif = {
        "interneuron": (piv["r_int", "fast"] - piv["r_int", "slow"]).values,
        "principal": (piv["r_princ", "fast"] - piv["r_princ", "slow"]).values,
    }
    for j, (k, c) in enumerate((("interneuron", CINT), ("principal", CPRN))):
        save_result(results, f"band_contrast_{k}", wilcoxon(dif[k]).pvalue)
    pint = save_result(
        results, "band_identity_interaction", wilcoxon(dif["interneuron"], dif["principal"]).pvalue
    )
    labs, prs = ([], [])
    for b, _ in BANDS:
        for cl, who in (("r_int", "int"), ("r_princ", "princ")):
            g = S[S.band == b][[f"{cl}_a", f"{cl}_n"]].dropna()
            prs.append((g.iloc[:, 0].values, g.iloc[:, 1].values))
    raw = save_result(results, "state_raw", [wilcoxon(a_, n_).pvalue for a_, n_ in prs])
    order = np.argsort(raw)
    run_ = 0.0
    holm = np.empty(len(raw))
    for r_, i_ in enumerate(order):
        run_ = max(run_, raw[i_] * (len(raw) - r_))
        holm[i_] = min(run_, 1.0)
    save_result(results, "state_holm", holm)
    write_values("fig7_supp_gamma_envelope", results)


def phase_locking_fig():
    """Comparisons from phase_locking_fig.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    import pandas as pd
    from spatial_manifolds.lfp.phase_locking import OUT, wilcoxon

    A = pd.read_csv(_configured_file("phase_locking_csv", root=OUT)).dropna(subset=["mrl_a", "mrl_n"])
    g = A.groupby(["mouse", "day"])[["mrl_a", "mrl_n"]].median().dropna()
    save_result(results, "mrl_state", wilcoxon(g.mrl_a, g.mrl_n).pvalue)
    D = A.dropna(subset=["mrl_lo_a", "mrl_hi_a", "mrl_lo_n", "mrl_hi_n"]).copy()
    D["dep_a"], D["dep_n"] = (D.mrl_hi_a - D.mrl_lo_a, D.mrl_hi_n - D.mrl_lo_n)
    gd = D.groupby(["mouse", "day"])[["dep_a", "dep_n"]].median().dropna()
    save_result(results, "depth_state", wilcoxon(gd.dep_a, gd.dep_n).pvalue)
    write_values("phase_locking_fig", results)


def fig6_theta_panel():
    """Comparisons from fig6_theta_panel.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import pandas as pd
    from scipy.stats import wilcoxon, mannwhitneyu, pearsonr
    from spatial_manifolds.anchoring.classifier import load_session_labels

    LFP = str(_paths.DATA_ROOT) + _configured_file("lfp")
    MINTR, SMOOTH = (15, 5)
    T = pd.read_csv(_configured_file("theta_frequency_csv", root=LFP))
    T["anch"] = T.anch.astype(bool)
    rows = []
    for (mo, dy), d in T.groupby(["mouse", "day"]):
        a, n = (d[d.anch], d[~d.anch])
        if len(a) < MINTR or len(n) < MINTR:
            continue
        m = d[d.speed_matched] if "speed_matched" in d else d
        ma, mn = (m[m.anch], m[~m.anch])
        r = dict(
            mouse=mo,
            day=dy,
            n_a=len(a),
            n_n=len(n),
            amp_a=a.amp.mean() / d.amp.mean(),
            amp_n=n.amp.mean() / d.amp.mean(),
            hz_a=a.inst_hz.mean(),
            hz_n=n.inst_hz.mean(),
            spd_a=a.speed.mean(),
            spd_n=n.speed.mean(),
        )
        if len(ma) >= 5 and len(mn) >= 5:
            r["amp_a_m"] = ma.amp.mean() / m.amp.mean()
            r["amp_n_m"] = mn.amp.mean() / m.amp.mean()
            r["hz_a_m"], r["hz_n_m"] = (ma.inst_hz.mean(), mn.inst_hz.mean())
        for tag, col in (("r_amp", "amp"), ("r_hz", "inst_hz")):
            r[f"{tag}_a"] = pearsonr(a.speed, a[col])[0]
            r[f"{tag}_n"] = pearsonr(n.speed, n[col])[0]
        rows.append(r)
    S = pd.DataFrame(rows)
    for _, r in S.iterrows():
        z = load_session_labels(int(r.mouse), int(r.day))
        if z is None:
            continue
        d = T[(T.mouse == r.mouse) & (T.day == r.day)]
        p = save_result(
            results, f"example_M{int(r.mouse)}D{int(r.day)}", mannwhitneyu(d[d.anch].amp, d[~d.anch].amp)[1]
        )

    def test_pair(va, vn, title):
        p = save_result(results, title, wilcoxon(va, vn).pvalue)
        return p

    p_amp = test_pair(S.amp_a.values, S.amp_n.values, "amplitude")
    p_hz = test_pair(S.hz_a.values, S.hz_n.values, "frequency")
    p_sp = test_pair(S.spd_a.values, S.spd_n.values, "speed")

    def test_pair_correlation(va, vn, title):
        p = save_result(results, title, wilcoxon(va, vn).pvalue)
        return p

    p_ra = test_pair_correlation(S.r_amp_a.values, S.r_amp_n.values, "gain: amplitude")
    p_rh = test_pair_correlation(S.r_hz_a.values, S.r_hz_n.values, "gain: frequency")
    if "amp_a_m" in S:
        M = S.dropna(subset=["amp_a_m", "amp_n_m"])
        save_result(results, "matched_amplitude", wilcoxon(M.amp_a_m, M.amp_n_m).pvalue)
        save_result(results, "matched_frequency", wilcoxon(M.hz_a_m, M.hz_n_m).pvalue)
    write_values("fig6_theta_panel", results)


def fig6_layouts():
    """Comparisons from fig6_layouts.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import warnings
    import numpy as np
    import pandas as pd

    warnings.filterwarnings("ignore")
    import statsmodels.formula.api as smf
    from scipy.stats import pearsonr, wilcoxon

    FIG = str(_paths.WORK_ROOT)
    LFP = str(_paths.DATA_ROOT) + _configured_file("lfp")
    MINTR, SMOOTH = (15, 5)
    TRACES = (
        ("amp", "Theta\namp.", "#b5651d"),
        ("inst_hz", "Theta\nHz", "#3b6ea5"),
        ("speed", "Speed\ncm/s", "#4f8f4f"),
    )
    T = pd.read_csv(_configured_file("theta_frequency_csv", root=LFP))
    T["anch"] = T.anch.astype(bool)

    def summarise():
        rows = []
        for (mo, dy), d in T.groupby(["mouse", "day"]):
            a, n = (d[d.anch], d[~d.anch])
            if len(a) < MINTR or len(n) < MINTR:
                continue
            r = dict(
                mouse=mo,
                day=dy,
                amp_a=a.amp.mean() / d.amp.mean(),
                amp_n=n.amp.mean() / d.amp.mean(),
                hz_a=a.inst_hz.mean(),
                hz_n=n.inst_hz.mean(),
                spd_a=a.speed.mean(),
                spd_n=n.speed.mean(),
            )
            for tag, col in (("r_amp", "amp"), ("r_hz", "inst_hz")):
                r[f"{tag}_a"] = pearsonr(a.speed, a[col])[0]
                r[f"{tag}_n"] = pearsonr(n.speed, n[col])[0]
            for tag, col in (("sl_amp", "z_amp"), ("sl_hz", "inst_hz")):
                r[f"{tag}_a"] = np.polyfit(a.speed, a[col], 1)[0]
                r[f"{tag}_n"] = np.polyfit(n.speed, n[col], 1)[0]
            rows.append(r)
        return pd.DataFrame(rows)

    def lmm_p(va, vn, mouse):
        """Test within-day paired differences with a mouse random intercept."""
        D = pd.DataFrame(dict(mouse=np.asarray(mouse), d=np.asarray(va) - np.asarray(vn)))
        try:
            m = smf.mixedlm("d ~ 1", D, groups=D["mouse"]).fit(reml=True, method="lbfgs")
            p = float(m.pvalues["Intercept"])
        except Exception:
            p = np.nan
        return p if np.isfinite(p) else wilcoxon(va, vn).pvalue

    S = summarise()
    for key in ("amp", "hz", "spd", "sl_amp", "sl_hz"):
        save_result(results, key, lmm_p(S[key + "_a"].values, S[key + "_n"].values, S.mouse.values))
    write_values("fig6_layouts", results)


def fig8_supp_tsc():
    """Comparisons from fig8_supp_tsc.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    from spatial_manifolds.attractor import spectral_components as A

    LFP = _configured_file("lfp_2", root=_paths.DATA_ROOT)
    CACHE = _configured_file("tsc_figure_cache_npz", root=LFP)
    z = np.load(CACHE, allow_pickle=True)
    T, D = (z["T"], pd.DataFrame(z["D"]))
    N = pd.read_csv(_configured_file("tsc_neural_csv", root=LFP))
    K = len(T)
    dat = [D[f"d{c}"].values for c in range(K + 1)]
    ps = save_result(results, "amplitude_raw", [wilcoxon(v[np.isfinite(v)]).pvalue for v in dat])
    for x, p, h in zip(range(K + 1), ps, save_result(results, "amplitude_holm", A.holm(ps))):
        pass
    au = [D.auc_cycle.dropna().values, D.auc_trial.dropna().values]
    for x, v in enumerate(au):
        save_result(results, f"anchoring_auc_{x}", wilcoxon(v - 0.5).pvalue)
        save_result(results, f"anchoring_auc_{x}", wilcoxon(v - 0.5).pvalue)
    xs, dd, cc = ([], [], [])
    for si, (st, off) in enumerate((("anch", -0.2), ("non", 0.2))):
        for c, nm in enumerate([0, 1, 2, 3, "level"]):
            v = N[(N.state == st) & (N.component.astype(str) == str(nm))].rho.dropna().values
            dd.append(v)
    for si, st in enumerate(("anch", "non")):
        ps = save_result(
            results, f"decoding_raw_{st}", [wilcoxon(v).pvalue for v in dd[si * 5 : (si + 1) * 5]]
        )
        for c, (p, h) in enumerate(zip(ps, save_result(results, f"decoding_holm_{st}", A.holm(ps)))):
            pass
    write_values("fig8_supp_tsc", results)


def gamma_decoding():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import pandas as pd
    from scipy.stats import wilcoxon, spearmanr

    results = {}
    OUT_CSV = _configured_file("lfp_gamma_vs_decode_error_csv", root=_paths.DATA_ROOT)
    R = pd.read_csv(OUT_CSV)
    print(f"\n{len(R)} sessions")
    for nmb in ("fast", "slow"):
        for tag in ("non", "anch"):
            v = R[f"r_{nmb}_{tag}"].dropna()
            if len(v) > 5:
                print(
                    f"  {nmb:<5} gamma, {tag:<4} trials: partial r = {v.mean():+.4f}  p = {save_result(results, f'{nmb}_{tag}', wilcoxon(v).pvalue):.3g}  n = {len(v)}"
                )
    v = (R.r_fast_non - R.r_slow_non).dropna()
    nmb, tag = "fast_minus_slow", "non"
    if len(v) > 5:
        print(
            f"  fast minus slow, non-anchored: {v.mean():+.4f}  p = {save_result(results, f'{nmb}_{tag}', wilcoxon(v).pvalue):.3g}"
        )
    print(f"wrote {OUT_CSV}")
    for c in ["r_fast_non", "r_fast_anch", "r_slow_non", "r_slow_anch"]:
        save_result(results, "drawing_" + c, wilcoxon(R[c].dropna()).pvalue)
    save_result(results, "dose_response", spearmanr(R.err_non, R.r_fast_non))
    write_values("gamma_decoding", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        required=True,
        choices=[
            "gamma_decoding",
            "fig7_theta_gamma",
            "fig7_spectrum_pac",
            "fig7_supp_comodulogram",
            "fig7_supp_gamma_locking",
            "fig7_supp_gamma_envelope",
            "phase_locking_fig",
            "fig6_theta_panel",
            "fig6_layouts",
            "fig8_supp_tsc",
        ],
    )
    args = parser.parse_args()
    analyses = {
        "gamma_decoding": gamma_decoding,
        "fig7_theta_gamma": fig7_theta_gamma,
        "fig7_spectrum_pac": fig7_spectrum_pac,
        "fig7_supp_comodulogram": fig7_supp_comodulogram,
        "fig7_supp_gamma_locking": fig7_supp_gamma_locking,
        "fig7_supp_gamma_envelope": fig7_supp_gamma_envelope,
        "phase_locking_fig": phase_locking_fig,
        "fig6_theta_panel": fig6_theta_panel,
        "fig6_layouts": fig6_layouts,
        "fig8_supp_tsc": fig8_supp_tsc,
    }
    analyses[args.analysis]()
