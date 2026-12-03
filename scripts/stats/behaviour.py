"""Statistical comparisons for behaviour figures; calculations retain their source definitions."""


def figure1_panels():
    """Comparisons from figure1_panels.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    import numpy as np
    from scipy.stats import wilcoxon
    from spatial_manifolds.behaviour.trial_table import load_trial_table
    from spatial_manifolds.behaviour.performance import session_performance

    HR = session_performance(load_trial_table())
    # Pair anchored and non-anchored hit rates within each session.
    for k0, k1 in (("cued_A", "cued_N"), ("uncued_A", "uncued_N")):
        a, b = (HR[k0].values, HR[k1].values)
        m = np.isfinite(a) & np.isfinite(b)
        save_result(results, k0, wilcoxon(a[m], b[m])[1])
    A = HR.dropna(subset=["auc_cued", "auc_uncued"])
    save_result(results, "ADI", wilcoxon(A.ADI)[1])
    write_values("figure1_panels", results)


def fig1_supp_neighbour_bars():
    """Comparisons from fig1_supp_neighbour_bars.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    import numpy as np, pandas as pd
    from scipy.stats import wilcoxon
    from spatial_manifolds.anchoring.neighbours import NT, PS, SPEED_PROF

    REGIONS = ["MEC", "SUB", "VIS", "CB"]
    CUED_C, UNCUED_C = ("#3f9b4f", "#c0398d")
    R = pd.read_csv(_configured_file("neighbour_test_csv", root=PS))
    SP = np.load(SPEED_PROF)
    SEG = [("box", None), ("task", (5, 11))]
    rows_ = []
    for f in SP.files:
        z = np.load(_configured_file("nt_f_npz", NT=NT, f=f), allow_pickle=True)
        P, tt_, h_ = (SP[f], z["ttype"], z["hit"])
        # Join the previous trial end and current trial start for the black-box window.
        prev = np.r_[np.full((1, P.shape[1]), np.nan), P[:-1]]
        v = {"box": np.nanmean(np.c_[prev[:, 17:20], P[:, 0:3]], 1), "task": np.nanmean(P[:, 5:11], 1)}
        for t_ in ("b", "nb"):
            m = tt_ == t_
            if (h_[m] == 1).sum() >= 5 and (h_[m] == 0).sum() >= 5:
                rows_.append(
                    dict(
                        ses=f,
                        t=t_,
                        **{
                            k: np.nanmean(v[k][m & (h_ == 0)]) - np.nanmean(v[k][m & (h_ == 1)])
                            for k, _ in SEG
                        },
                    )
                )
    DS = pd.DataFrame(rows_)
    for j, (k, _) in enumerate(SEG):
        for d_, (t_, c) in zip((-0.19, 0.19), (("b", CUED_C), ("nb", UNCUED_C))):
            v = DS[DS.t == t_][k].dropna().values
            save_result(results, f"speed_{k}_{t_}", wilcoxon(v).pvalue)
        w_ = DS.pivot_table(index="ses", columns="t", values=k).dropna()
        p_ = save_result(results, f"speed_cue_difference_{k}", wilcoxon(w_["b"], w_["nb"]).pvalue)

    def compare_regions(cols, kinds):
        for j, r in enumerate(REGIONS):
            g = R[R.region == r]
            for k, (c, kind) in enumerate(zip(cols, kinds)):
                v = g[f"{c}_x"].dropna()
                save_result(results, f"{r}_{c}", wilcoxon(v).pvalue)

    def compare_predictors():
        tests = [
            ("same_tz", "G\ntask"),
            ("same_bb", "G\nbox"),
            ("nbr_bb", "H\nbox"),
            ("res_bb", "H\nbox\nres."),
            ("res_tz", "H\ntask\nres."),
        ]
        pred = {"H$_1$": [1, 1, 1, 1, 1], "H$_2$": [1, 0, 0, 0, 0]}
        rows = list(pred) + REGIONS
        for i, name in enumerate(rows):
            if i < 2:
                continue
            g = R[R.region == name]
            sig = {}
            for j, (c, _) in enumerate(tests):
                v = g[f"{c}_x"].dropna()
                sig[c] = bool(v.mean() > 0 and save_result(results, f"{name}_{c}", wilcoxon(v).pvalue) < 0.05)

    compare_regions(["same_full", "same_tz", "same_bb"], ["full", "tz", "bb"])
    compare_regions(["nbr_tz", "nbr_bb", "res_tz", "res_bb"], ["tz", "bb", "tz", "bb"])
    compare_predictors()
    write_values("fig1_supp_neighbour_bars", results)


def fig1_supp_neighbour_test():
    """Comparisons from fig1_supp_neighbour_test.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    import os
    import numpy as np, pandas as pd
    from scipy.stats import wilcoxon, spearmanr
    from spatial_manifolds.anchoring.neighbours import NT, PS

    R = pd.read_csv(_configured_file("neighbour_test_csv", root=PS))
    BLOCK = 10

    def drift(h, rng, n=500):
        nb = len(h) // BLOCK
        if nb < 3:
            return np.nan
        sd = lambda y: y[: nb * BLOCK].reshape(nb, BLOCK).mean(1).std()
        return sd(h) - np.mean([sd(rng.permutation(h)) for _ in range(n)])

    rng = np.random.default_rng(0)
    rows_ = []
    for f in sorted((f for f in os.listdir(NT) if f.endswith(".npz"))):
        z = np.load(f"{NT}/{f}", allow_pickle=True)
        if "ttype" not in z.files:
            continue
        h_, t_ = (z["hit"].astype(float), z["ttype"])
        rows_.append(
            {
                f"{k}_{t}": v
                for t in ("b", "nb")
                for k, v in (("rate", h_[t_ == t].mean()), ("drift", drift(h_[t_ == t], rng)))
            }
        )
    DR = pd.DataFrame(rows_).dropna()
    for j, (k, yl, ttl) in enumerate(
        (("rate", "hit rate", "hit rate"), ("drift", "block SD over shuffle", "drift beyond chance"))
    ):
        a_, n_ = (DR[f"{k}_b"], DR[f"{k}_nb"])
        p_ = save_result(results, f"cued_uncued_{k}", wilcoxon(a_, n_).pvalue)
        if k == "drift":
            for xx, v in ((0, a_), (1, n_)):
                save_result(results, f"drift_{xx}", wilcoxon(v).pvalue)
    S1 = R.drop_duplicates(["mouse", "day"])
    labs = [
        ("beh_hit", "hit"),
        ("beh_speed", "speed"),
        ("beh_speed_pre", "speed\npre-zone"),
        ("beh_speed_rz", "speed\nin zone"),
    ]
    for k, (c, l) in enumerate(labs):
        v = S1[f"{c}_x"].dropna()
        save_result(results, f"behaviour_{c}", wilcoxon(v).pvalue)
    SES = pd.read_csv(_configured_file("neighbour_sessions_csv", root=PS))
    for j, r in enumerate(("MEC", "SUB", "VIS", "CB")):
        S_ = SES[SES.region == r]
        rho, p = save_result(results, f"persistence_{r}", spearmanr(S_.ac_full, S_.r_bb))
    write_values("fig1_supp_neighbour_test", results)


def fig1_supp_population_state():
    """Comparisons from fig1_supp_population_state.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    import os
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    from spatial_manifolds.anchoring.neighbours import MIN_CELLS, NT, PS, REGIONS, pc1_state

    def estimates(L):
        """The two per-trial estimates from a cells x trials label matrix."""
        L = L[~np.isnan(L).all(axis=1)]
        return {"frac": np.nanmean(L, axis=0), "pc1": pc1_state(L)}

    REAL = []
    for fn in sorted((x for x in os.listdir(NT) if x.startswith("M") and x.endswith(".npz"))):
        z = np.load(f"{NT}/{fn}", allow_pickle=True)
        for r in REGIONS:
            m = z["region"] == r
            if (~np.isnan(z["labels_full"][m]).all(axis=1)).sum() < MIN_CELLS[r]:
                continue
            EW = estimates(z["labels_full"][m])
            for k, v in (("whole", "full"), ("task", "tz"), ("box", "bb")):
                E = estimates(z[f"labels_{v}"][m])
                ok = np.isfinite(E["frac"]) & np.isfinite(E["pc1"])
                rec = dict(f=fn, region=r, k=k, r=np.corrcoef(E["frac"][ok], E["pc1"][ok])[0, 1])
                for m_ in ("frac", "pc1"):
                    ok = np.isfinite(E[m_]) & np.isfinite(EW[m_])
                    rec[f"whole_{m_}"] = np.corrcoef(E[m_][ok], EW[m_][ok])[0, 1]
                REAL.append(rec)
    REAL = pd.DataFrame(REAL)
    for j, r in enumerate(REGIONS):
        g = REAL[(REAL.k == "box") & (REAL.region == r)]
        d = g.whole_pc1 - g.whole_frac
        p = save_result(results, f"whole_track_{r}", wilcoxon(d).pvalue)
    A_ = {
        "frac": pd.read_csv(_configured_file("neighbour_test_frac_csv", root=PS)),
        "pc1": pd.read_csv(_configured_file("neighbour_test_csv", root=PS)),
    }
    TESTS = [("same_bb", "G box"), ("nbr_bb", "H box"), ("res_bb", "H box res.")]
    for j, r in enumerate(REGIONS):
        for i, (c, lab) in enumerate(TESTS):
            for jm, m in enumerate(("frac", "pc1")):
                v = A_[m][A_[m].region == r][f"{c}_x"].dropna()
                p = save_result(results, f"{r}_{c}_{m}", wilcoxon(v).pvalue)
    write_values("fig1_supp_population_state", results)


def fig1_supp_regions():
    """Comparisons from fig1_supp_regions.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np, pandas as pd
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score

    PS = str(_paths.DATA_ROOT) + _configured_file("population_state_2")
    REGIONS = ["MEC", "VIS", "SUB", "CB"]
    MIN_PER_CELL, MIN_PER_TYPE = (10, 20)
    N_Q, MIN_MATCHED = (10, 20)
    D = pd.read_csv(_configured_file("nonmec_population_state_csv", root=PS))

    def match(sub, state, rng, n_q=N_Q):
        """Indices of a speed-matched subset of `sub`, equal counts per decile."""
        q = np.quantile(sub.speed, np.linspace(0, 1, n_q + 1))
        q[0] -= 1
        q[-1] += 1
        keep = []
        for lo, hi in zip(q[:-1], q[1:]):
            m = (sub.speed >= lo) & (sub.speed < hi)
            ia, iN = (np.where(m & state)[0], np.where(m & ~state)[0])
            k = min(len(ia), len(iN))
            if k:
                keep += list(rng.choice(ia, k, replace=False))
                keep += list(rng.choice(iN, k, replace=False))
        return np.array(sorted(keep), dtype=int)

    rows = []
    for (mo, dy), d in D.groupby(["mouse", "day"]):
        rng = np.random.default_rng(abs(hash((mo, dy))) % 2**32)
        for r in REGIONS:
            if d[f"frac_{r}"].isna().all():
                continue
            rec, ok, matched = (dict(mouse=mo, day=dy, region=r), True, True)
            for tt, nm in (("b", "cued"), ("nb", "uncued")):
                sub = d[(d.ttype == tt) & d[f"frac_{r}"].notna() & d.speed.notna()].reset_index(drop=True)
                st = (sub[f"frac_{r}"] > 0.5).values
                if len(sub) < MIN_PER_TYPE or st.sum() < MIN_PER_CELL or (~st).sum() < MIN_PER_CELL:
                    ok = False
                    break
                rec[f"auc_{nm}"] = roc_auc_score(sub.hit, sub[f"frac_{r}"])
                rec[f"hit_{nm}_a"] = sub.hit[st].mean()
                rec[f"hit_{nm}_n"] = sub.hit[~st].mean()
                rec[f"dspd_{nm}"] = sub.speed[st].mean() - sub.speed[~st].mean()
                rec[f"n_{nm}"] = len(sub)
                k = match(sub, st, rng)
                ms, mst = (sub.iloc[k], st[k])
                if len(k) < MIN_MATCHED or mst.sum() < 5 or (~mst).sum() < 5 or (ms.hit.nunique() < 2):
                    matched = False
                    continue
                rec[f"m_auc_{nm}"] = roc_auc_score(ms.hit, ms[f"frac_{r}"])
                rec[f"m_hit_{nm}_a"] = ms.hit[mst].mean()
                rec[f"m_hit_{nm}_n"] = ms.hit[~mst].mean()
                rec[f"m_dspd_{nm}"] = ms.speed[mst].mean() - ms.speed[~mst].mean()
                rec[f"m_n_{nm}"] = len(k)
            if not ok:
                continue
            rec["adi"] = rec["auc_uncued"] - rec["auc_cued"]
            rec["matched"] = matched
            if matched:
                rec["m_adi"] = rec["m_auc_uncued"] - rec["m_auc_cued"]
            else:
                rec = {k: v for k, v in rec.items() if not k.startswith("m_")}
            rows.append(rec)
    B = pd.DataFrame(rows)
    BM = B[B.matched]
    B.to_csv(_configured_file("region_behaviour_csv", root=PS), index=False)
    for r in REGIONS:
        for tag, b, pre in (("all trials", B[B.region == r], ""), ("matched", BM[BM.region == r], "m_")):
            for nm in ("cued", "uncued"):
                ha, hn = (b[f"{pre}hit_{nm}_a"], b[f"{pre}hit_{nm}_n"])
                save_result(results, f"hit_{r}_{pre}_{nm}", wilcoxon(ha, hn).pvalue)

    def test_hits(B, pre):
        DX = (-0.66, -0.3, 0.3, 0.66)
        for j, r in enumerate(REGIONS):
            b = B[B.region == r]
            for nm, (xa, xn) in (("cued", DX[:2]), ("uncued", DX[2:])):
                p = save_result(
                    results,
                    f"hit_{r}_{pre}_{nm}",
                    wilcoxon(b[f"{pre}hit_{nm}_a"], b[f"{pre}hit_{nm}_n"]).pvalue,
                )

    def test_adi(B, col):
        for j, r in enumerate(REGIONS):
            v = B[B.region == r][col]
            p = save_result(results, f"adi_{r}_{col}", wilcoxon(v).pvalue)

    test_hits(B, "")
    test_adi(B, "adi")
    test_hits(BM, "m_")
    test_adi(BM, "m_adi")
    write_values("fig1_supp_regions", results)


def fig1_supp_nonmec():
    """Comparisons from fig1_supp_nonmec.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np, pandas as pd
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score
    from spatial_manifolds.data import session as _g

    clip_trials = _g.clip_trials
    PS = str(_paths.DATA_ROOT) + _configured_file("population_state_2")
    SRC = str(_paths.NWB_ROOT) + "/"
    MIN_CELLS, MIN_TRIALS = (15, 30)
    MIN_N, AUC_MIN = (10, 25)
    MIN_CELLS_CB = 10
    REGIONS = ["MEC", "VIS", "SUB", "CB"]
    RCOL = {"MEC": "#7b4173", "VIS": "#3f9b4f", "SUB": "#c0723a", "CB": "#4c72b0"}
    CEREB = ("SIM", "CUL", "CENT", "AN", "PRM", "COPY", "PFL", "FL", "DEC", "FOTU", "PYR", "UVU", "NOD", "CB")

    def fam(r):
        r = str(r)
        if r.startswith("ENTm"):
            return "MEC"
        if r.startswith("VIS"):
            return "VIS"
        if r.startswith(("PRE", "POST", "PAR", "SUB")):
            return "SUB"
        if r.startswith(CEREB):
            return "CB"
        return None

    D = pd.read_csv(_configured_file("nonmec_population_state_csv", root=PS))
    rows = []
    for (mo, dy), d in D.groupby(["mouse", "day"]):
        for r in REGIONS:
            f = d[f"frac_{r}"]
            if f.isna().all():
                continue
            rec = dict(mouse=mo, day=dy, region=r, n_cells=int(d[f"n_{r}"].iloc[0]))
            ok = True
            anch = f > 0.5
            for tt, nm in (("b", "cued"), ("nb", "uncued")):
                for st, sn in ((True, "a"), (False, "n")):
                    m = (d.ttype == tt) & (anch == st) & f.notna()
                    if m.sum() < MIN_N:
                        ok = False
                    rec[f"hit_{nm}_{sn}"] = d.hit[m].mean() if m.sum() >= MIN_N else np.nan
            for tt, nm in (("b", "cued"), ("nb", "uncued")):
                m = (d.ttype == tt) & f.notna()
                y, x = (d.hit[m].values, f[m].values)
                v = np.isfinite(x) & np.isfinite(y)
                rec[f"auc_{nm}"] = (
                    roc_auc_score(y[v], x[v]) if v.sum() >= AUC_MIN and 0 < y[v].mean() < 1 else np.nan
                )
            if ok:
                rec["adi"] = rec["auc_uncued"] - rec["auc_cued"]
                rows.append(rec)
    B = pd.DataFrame(rows)
    for r in REGIONS:
        b = B[B.region == r]
        if len(b) < 3:
            continue
        save_result(results, f"adi_{r}", wilcoxon(b.adi).pvalue)
    for j, r in enumerate(REGIONS):
        b = B[B.region == r].dropna(subset=["hit_cued_a", "hit_cued_n", "hit_uncued_a", "hit_uncued_n"])
        if len(b) < 3:
            continue
        for x0, x1, va, vn in (
            (0, 0.8, b.hit_cued_a, b.hit_cued_n),
            (2.1, 2.9, b.hit_uncued_a, b.hit_uncued_n),
        ):
            p = save_result(results, f"hit_rate_{r}_{x0}", wilcoxon(va, vn).pvalue)
    for j, r in enumerate(REGIONS):
        b = B[B.region == r]
        if len(b) < 3:
            continue
        p = save_result(results, f"adi_{r}", wilcoxon(b.adi).pvalue)
    NUL = pd.read_csv(_configured_file("pc1_by_region_csv", root=PS)).merge(
        pd.read_csv(_configured_file("unit_table_csv", root=PS))[["mouse", "day", "cluster_id", "identity"]],
        on=["mouse", "day", "cluster_id"],
        how="left",
    )
    NUL["excess"] = NUL.r - NUL.r_null
    NUL["macro"] = NUL.brain_region.map(fam)
    NUL = NUL.dropna(subset=["macro", "excess"])
    NUL["sess"] = NUL.mouse.astype(str) + "D" + NUL.day.astype(str)
    NGRP = [
        ("grid\n(MEC)", (NUL.macro == "MEC") & (NUL.identity == "grid"), "#c04744"),
        ("int\n(MEC)", (NUL.macro == "MEC") & (NUL.identity == "putative interneuron"), "#d95f02"),
        (
            "other\n(MEC)",
            (NUL.macro == "MEC") & ~NUL.identity.isin(["grid", "putative interneuron"]),
            "#888888",
        ),
        ("SUB/\nPARA", NUL.macro == "SUB", RCOL["SUB"]),
        ("VIS", NUL.macro == "VIS", RCOL["VIS"]),
        ("CB", NUL.macro == "CB", RCOL["CB"]),
    ]
    for j, (nm, m, col) in enumerate(NGRP):
        d = NUL[m]
        per = d.groupby("sess").excess.mean().dropna()
        if not len(per):
            continue
        pw = save_result(results, f"excess_{nm}", wilcoxon(per).pvalue) if len(per) >= 6 else np.nan
    write_values("fig1_supp_nonmec", results)


def regional_dimensionality():
    """Comparisons from regional_dimensionality.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    import pandas as pd
    import numpy as np
    from scipy.stats import wilcoxon
    from behaviour.region_state_dimensionality import OUT_CSV, MATCH_N, N_COMP

    D = pd.read_csv(OUT_CSV)
    M = D[D.n == MATCH_N]
    for c in range(1, N_COMP + 1):
        d = M[M.comp == c]
        p = wilcoxon(d.excess.dropna()).pvalue if d.excess.notna().sum() > 5 else np.nan
        save_result(results, f"component_{c}", p)
    write_values("regional_dimensionality", results)


def fig1_supp_classifier():
    """Comparisons from fig1_supp_classifier.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    from scipy.stats import spearmanr

    SIMDIR = str(_paths.DATA_ROOT) + _configured_file("classifier_sim")
    CLF_CACHE = _configured_file("classifier_validation_cache_npz", root=SIMDIR)
    TRACK_CM, BS_CM = (200.0, 2.0)
    X = np.arange(BS_CM / 2, TRACK_CM, BS_CM)
    N_BINS = len(X)
    SPACING = np.array([42.0, 59.0, 83.0, 116.0])
    N_UNITS = 500
    DWELL = BS_CM / 30.0
    JITTER_CM = 2.5
    _r = np.random.default_rng(7)
    MODULE = _r.integers(0, len(SPACING), N_UNITS)
    PERIOD = SPACING[MODULE] * _r.uniform(1.0, 1.4, N_UNITS)
    PHASE0 = _r.uniform(0, 1, N_UNITS) * PERIOD
    PEAK = np.exp(_r.normal(np.log(10.0), 0.5, N_UNITS))
    FIELD_AMP = np.exp(_r.normal(0, 0.35, (N_UNITS, 12)))
    _c = np.load(CLF_CACHE)
    LAB = _c["lab"]
    TRUTH = np.r_[np.ones(35), np.zeros(30), np.ones(35)].astype(int)
    OK = ~np.isnan(LAB).any(axis=1)
    ACC = np.full(LAB.shape[0], np.nan)
    ACC[OK] = (LAB[OK] == TRUTH[None, :]).mean(axis=1)
    save_result(results, "period_accuracy", spearmanr(PERIOD[OK], ACC[OK]))
    write_values("fig1_supp_classifier", results)


def graphical_abstract():
    """Comparisons from graphical_abstract.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score

    E = pd.read_csv(_configured_file("eye_anchoring_eye_anchoring_trials_csv_2", root=_paths.DATA_ROOT))
    E = E.drop(columns=["pc1"], errors="ignore").merge(
        pd.read_csv(_configured_file("population_state_trial_table_csv", root=_paths.DATA_ROOT))[
            ["mouse", "day", "trial", "pc1"]
        ],
        on=["mouse", "day", "trial"],
        how="left",
    )
    E = E.dropna(subset=["pc1", "perf", "ttype"])
    E["hit"] = (E.perf == "hit").astype(float)
    E["anch"] = E.pc1 > 0
    _rows = []
    for _k, _g in E.groupby(["mouse", "day"]):
        try:
            _a = [roc_auc_score(_g[_g.ttype == t].hit, _g[_g.ttype == t].pc1) for t in ("nb", "b")]
        except ValueError:
            continue
        _rows.append(_a[0] - _a[1])
    _adi = np.array(_rows)
    save_result(results, "behaviour_adi", wilcoxon(_adi).pvalue)
    write_values("graphical_abstract", results)


def fig6_cross_region():
    """Comparisons from fig6_cross_region.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    GC_C, INT_C = ("#c04744", "#d95f02")
    RCOL = {"MEC": "#7b4173", "VIS": "#3f9b4f", "SUB": "#c0723a", "CB": "#4c72b0"}
    MIN_CELLS = 10
    REGIONS = ["MEC", "SUB", "VIS", "CB"]

    def fam(r):
        r = str(r)
        if r.startswith("ENTm"):
            return "MEC"
        if any((r.startswith(x) for x in ("PRE", "POST", "PAR", "SUB"))):
            return "SUB"
        if r.startswith("VIS"):
            return "VIS"
        if any(
            (
                k in r
                for k in (
                    "CENT",
                    "CUL",
                    "ARB",
                    "DEC",
                    "FOTU",
                    "PYR",
                    "SIM",
                    "AN",
                    "PRM",
                    "COPY",
                    "FL",
                    "NOD",
                    "UVU",
                )
            )
        ):
            return "CB"
        return "other"

    D = pd.read_csv(_configured_file("pc1_heldout_csv", root=PS))
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS))[["mouse", "day", "cluster_id", "identity"]]
    D = D.merge(U, on=["mouse", "day", "cluster_id"], how="left")
    D["macro"] = D.brain_region.map(fam)
    D["sess"] = D.mouse.astype(str) + "D" + D.day.astype(str)
    V = D.dropna(subset=["r"])
    MECg = (V.macro == "MEC") & (V.identity == "grid")
    MECo = (V.macro == "MEC") & ~V.identity.isin(["grid", "putative interneuron"])
    A = pd.read_csv(_configured_file("region_axis_coherence_csv", root=PS))
    A["pair"] = A.reg_i + "-" + A.reg_j
    REL = pd.concat(
        [
            A[["mouse", "day", "reg_i", "r_ii"]].rename(columns={"reg_i": "reg", "r_ii": "rel"}),
            A[["mouse", "day", "reg_j", "r_jj"]].rename(columns={"reg_j": "reg", "r_jj": "rel"}),
        ]
    )
    N = pd.read_csv(_configured_file("nonmec_population_state_csv", root=PS))
    for r in REGIONS:
        x = REL[REL.reg == r].groupby(["mouse", "day"]).rel.mean().dropna()
        if not len(x):
            continue
        p = save_result(results, f"reliability_{r}", wilcoxon(x).pvalue) if len(x) >= 6 else np.nan
    for pr in ["MEC-SUB", "MEC-VIS", "SUB-VIS"]:
        x = A[A.pair == pr].disatt.dropna()
        if len(x) < 4:
            continue
        p = save_result(results, f"agreement_{pr}", wilcoxon(x - 1).pvalue) if len(x) >= 6 else np.nan
    beh = []
    for (mo, dy), d in N.groupby(["mouse", "day"]):
        for r in REGIONS:
            f, nc = (d[f"frac_{r}"], d[f"n_{r}"])
            if f.isna().all() or nc.max() < MIN_CELLS:
                continue
            rec = dict(mouse=mo, day=dy, region=r)
            for tt, lab in (("b", "cued"), ("nb", "uncued")):
                s = d[(d.ttype == tt) & f.notna()]
                if len(s) >= 10 and 0 < s.hit.mean() < 1:
                    rec[f"auc_{lab}"] = roc_auc_score(s.hit, s[f"frac_{r}"])
            beh.append(rec)
    B = pd.DataFrame(beh)
    B["adi"] = B.auc_uncued - B.auc_cued
    prs = ["MEC-SUB", "MEC-VIS", "SUB-VIS"]
    for j, pr in enumerate(prs):
        x = A[A.pair == pr].disatt.dropna()
        if not len(x):
            continue
        if len(x) >= 6:
            p = save_result(results, f"agreement_{pr}", wilcoxon(x - 1).pvalue)
    vis_r = V[V.macro == "VIS"].groupby("sess").r.mean()
    items = []
    for nm, m, col in (("grid\nvs VIS", MECg, GC_C), ("other MEC\nvs VIS", MECo, "#9a9a9a")):
        a = V[m].groupby("sess").r.mean()
        jj = pd.concat([a.rename("a"), vis_r.rename("b")], axis=1).dropna()
        items.append((nm, jj.a - jj.b, col))
    mv = A[(A.reg_i == "MEC") & (A.reg_j == "VIS")][["r_ii", "r_jj"]].dropna()
    items.append(("MEC axis\nvs VIS axis", mv.r_ii - mv.r_jj, RCOL["MEC"]))
    for j, (nm, x, col) in enumerate(items):
        p = save_result(results, f"visual_contrast_{nm}", wilcoxon(x).pvalue)
    for j, r in enumerate(REGIONS):
        a = B[B.region == r].adi.dropna()
        if not len(a):
            continue
        if len(a) >= 6:
            p = save_result(results, f"adi_{r}", wilcoxon(a).pvalue)
    write_values("fig6_cross_region", results)


def adi_by_identity():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import pandas as pd
    from scipy.stats import wilcoxon

    results = {}
    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    R = pd.read_csv(_configured_file("adi_by_identity_csv", root=PS))
    ORDER = ["grid", "putative interneuron", "non-grid spatial", "non-spatial"]
    NSUB, NREP = (5, 60)
    from scipy.stats import wilcoxon

    print(f"{len(R)} sessions, {NSUB} cells per class, {NREP} draws")
    for k in ["all"] + ORDER:
        v = R[k].dropna()
        print(
            f"  {k:<22} n={len(v):3d}  ADI {v.mean():+.4f}  p = {save_result(results, f'adi_{k}', wilcoxon(v).pvalue):.3g}"
        )
    P = R.dropna(subset=ORDER)
    from statsmodels.stats.multitest import multipletests

    pp = [
        save_result(results, f"class_pair_{a}_{b}", wilcoxon(P[a], P[b]).pvalue)
        for a in ORDER
        for b in ORDER
        if a < b
    ]
    print(
        f"  paired on the {len(P)} sessions with all four classes: smallest p = {min(pp):.2f} uncorrected, {min(save_result(results, 'class_pairs_holm', multipletests(pp, method='holm')[1])):.2f} Holm over the {len(pp)} pairs"
    )
    write_values("adi_by_identity", results)


def population_size_confound():
    from spatial_manifolds.statistics.results import save_result, write_values
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import pandas as pd
    from scipy.stats import spearmanr, mannwhitneyu

    results = {}
    folder = str(_paths.WORK_ROOT) + _configured_file("all_sessions_rasters")
    from pathlib import Path

    validity_df = pd.read_csv(Path(folder) / _configured_file("session_validity_summary_csv"))
    r_cells, p_cells = save_result(results, "cells", spearmanr(validity_df["n_cells"], validity_df["z"]))
    r_trials, p_trials = save_result(results, "trials", spearmanr(validity_df["n_trials"], validity_df["z"]))
    print(f"corr(n_cells, z) = {r_cells:.2f} (p={p_cells:.3f})")
    print(f"corr(n_trials, z) = {r_trials:.2f} (p={p_trials:.3f})")
    sig = validity_df[validity_df["valid_p05"]]
    nonsig = validity_df[~validity_df["valid_p05"]]
    if len(nonsig) > 0:
        u, p_mw = save_result(
            results,
            "significant_cells",
            mannwhitneyu(sig["n_cells"], nonsig["n_cells"], alternative="two-sided"),
        )
        print(
            f"\nsignificant sessions: median n_cells={sig.n_cells.median():.0f}, n_trials={sig.n_trials.median():.0f}"
        )
        print(
            f"non-significant sessions: median n_cells={nonsig.n_cells.median():.0f}, n_trials={nonsig.n_trials.median():.0f}"
        )
        print(f"Mann-Whitney n_cells (significant vs not): p={p_mw:.3f}")
    write_values("population_size_confound", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        required=True,
        choices=[
            "adi_by_identity",
            "population_size_confound",
            "figure1_panels",
            "fig1_supp_neighbour_bars",
            "fig1_supp_neighbour_test",
            "fig1_supp_population_state",
            "fig1_supp_regions",
            "fig1_supp_nonmec",
            "regional_dimensionality",
            "fig1_supp_classifier",
            "graphical_abstract",
            "fig6_cross_region",
        ],
    )
    args = parser.parse_args()
    analyses = {
        "adi_by_identity": adi_by_identity,
        "population_size_confound": population_size_confound,
        "figure1_panels": figure1_panels,
        "fig1_supp_neighbour_bars": fig1_supp_neighbour_bars,
        "fig1_supp_neighbour_test": fig1_supp_neighbour_test,
        "fig1_supp_population_state": fig1_supp_population_state,
        "fig1_supp_regions": fig1_supp_regions,
        "fig1_supp_nonmec": fig1_supp_nonmec,
        "regional_dimensionality": regional_dimensionality,
        "fig1_supp_classifier": fig1_supp_classifier,
        "graphical_abstract": graphical_abstract,
        "fig6_cross_region": fig6_cross_region,
    }
    analyses[args.analysis]()
