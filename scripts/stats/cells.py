"""Statistical comparisons for cells figures; calculations retain their source definitions."""


def fig2_single_units():
    """Comparisons from fig2_single_units.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import os
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import mannwhitneyu, wilcoxon
    from statsmodels.stats.multitest import multipletests
    from spatial_manifolds.anchoring.classifier import load_session_labels

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    ORDER = ["grid", "non-grid spatial", "non-spatial", "putative interneuron"]
    NUL = pd.read_csv(_configured_file("pc1_by_region_csv", root=PS))[
        ["mouse", "day", "cluster_id", "r_null", "r_null_abs", "excess"]
    ]
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS)).merge(
        NUL, on=["mouse", "day", "cluster_id"], how="left"
    )
    # Restrict comparisons to population cells with measured state correlations.
    M = U[U.in_population & U.r.notna()].copy()
    M = M[M.identity.isin(ORDER)]

    def lmm_contrast(df, dv, a, b):
        """Compare two cell groups with mouse and nested-session random intercepts."""
        d = df[df.identity.isin([a, b])].dropna(subset=[dv]).copy()
        d["g"] = (d.identity == a).astype(int)
        d["sess"] = d.mouse.astype(str) + "D" + d.day.astype(str)
        try:
            m = smf.mixedlm(f"{dv} ~ g", d, groups=d["mouse"], vc_formula={"sess": "0 + C(sess)"}).fit(
                reml=True, method="lbfgs"
            )
            p = float(m.pvalues["g"])
            return (p if np.isfinite(p) else np.nan, float(m.params["g"]))
        except Exception:
            return (np.nan, np.nan)

    def holm(ps):
        ps = np.asarray(ps, float)
        out = np.full(len(ps), np.nan)
        ok = np.where(np.isfinite(ps))[0]
        run = 0.0
        for rank, idx in enumerate(ok[np.argsort(ps[ok])]):
            run = max(run, ps[idx] * (len(ok) - rank))
            out[idx] = min(run, 1.0)
        return out

    def lmm_vs0(df, dv):
        """Is `dv` different from zero, with mouse and session random effects?"""
        d = df.dropna(subset=[dv]).copy()
        d["sess"] = d.mouse.astype(str) + "D" + d.day.astype(str)
        # Try nested session effects first, then fall back to a mouse-only intercept.
        for kw in (dict(vc_formula={"sess": "0 + C(sess)"}), {}):
            try:
                m = smf.mixedlm(f"{dv} ~ 1", data=d, groups="mouse", **kw).fit(reml=True, method="lbfgs")
                p = float(m.pvalues["Intercept"])
                if np.isfinite(p):
                    return p
            except Exception:
                pass
        return wilcoxon(d.groupby("mouse")[dv].mean().values).pvalue

    Mb = M[M.identity.isin(ORDER)].copy()
    P0 = {k: save_result(results, f"excess_{k}", lmm_vs0(Mb[Mb.identity == k], "excess")) for k in ORDER}
    _pairs = [(a, b) for i_, a in enumerate(ORDER) for b in ORDER[i_ + 1 :]]
    _pv = save_result(
        results, "excess_pairs_holm", holm([lmm_contrast(Mb, "excess", a, b)[0] for a, b in _pairs])
    )
    IDENT = {(m, d, c): i for m, d, c, i in zip(U.mouse, U.day, U.cluster_id, U.identity)}
    AG = _configured_file("identity_agreement_csv", root=PS)
    if os.path.exists(AG):
        A2 = pd.read_csv(AG)
    else:
        _rng = np.random.default_rng(0)
        _rows = []
        for (mo, dy), _ in U[U.in_population & U.sess_switches].groupby(["mouse", "day"]):
            z = load_session_labels(int(mo), int(dy))
            L2, ids2 = (z["labels"], z["cluster_id"].astype(int))
            keep = np.isfinite(z["pc1_load"]) & (np.nanstd(L2, axis=1) > 0)
            V = np.nan_to_num(L2[keep])
            if len(V) < 8:
                continue
            lab = np.array([IDENT.get((mo, dy, int(c))) for c in ids2[keep]])
            Cm = np.corrcoef(V)
            Nm = np.mean(
                [
                    np.corrcoef(np.array([np.roll(v, int(_rng.integers(5, V.shape[1] - 5))) for v in V]))
                    for _ in range(20)
                ],
                axis=0,
            )
            for a in ORDER:
                for b in ORDER:
                    ia, ib = (np.where(lab == a)[0], np.where(lab == b)[0])
                    if len(ia) < 2 or len(ib) < 2:
                        continue
                    m_ = np.ix_(ia, ib)
                    co, cn = (Cm[m_].copy(), Nm[m_].copy())
                    if a == b:
                        iu = ~np.eye(len(ia), dtype=bool)
                        co, cn = (co[iu], cn[iu])
                    _rows.append(
                        dict(mouse=mo, day=dy, a=a, b=b, excess=float(np.nanmean(co) - np.nanmean(cn)))
                    )
        A2 = pd.DataFrame(_rows)
        A2.to_csv(AG, index=False)
    _gi = A2[(A2.a == "grid") & (A2.b == "putative interneuron")].excess
    save_result(results, "grid_interneuron_agreement", wilcoxon(_gi).pvalue)
    P = U[U.in_population & U.identity.isin(ORDER) & U.sess_switches].copy()
    P["lockstate"] = np.where(P.label_sd != 0, "varies", np.where(P.cell_frac_anch == 1, "always", "never"))
    SP = P.dropna(subset=["speed_r", "speed_p"]).copy()
    SP["cls"] = np.where(SP.putative_int, "interneuron", "principal")
    STATES = ["always", "varies", "never"]
    xs, cols, labs, stats, where = ([], [], [], {}, {})
    for cls in ("interneuron", "principal"):
        vals = []
        for st in STATES:
            g = SP[(SP.cls == cls) & (SP.lockstate == st)].speed_r
            if len(g) < 5:
                continue
            med = g.median()
            se = g.std() / np.sqrt(len(g))
            vals.append((st, g, med, se))
        stats[cls] = {st: g for st, g, _, _ in vals}
    for cls in ("interneuron", "principal"):
        a, v = (stats[cls].get("always"), stats[cls].get("varies"))
        if a is None or v is None:
            continue
        pv = save_result(results, f"firing_rate_{cls}", mannwhitneyu(a, v).pvalue)
    _a = stats["interneuron"]["always"]
    _v = stats["interneuron"]["varies"]
    _p = save_result(results, "locked_pupil_correlation", mannwhitneyu(_a, _v).pvalue)
    from scipy.stats import binomtest, fisher_exact

    _sw = U[U.sess_switches & U.brain_region.astype(str).str.startswith("ENTm")]
    _sw = _sw.dropna(subset=["speed_p"])
    _lk = _sw[_sw.label_sd == 0]
    _cnt = {}
    for _lab, _m in (
        ("speed-\nmodulated", _sw.speed_p < 0.05),
        ("not speed-\nmodulated", _sw.speed_p >= 0.05),
    ):
        _on = int(((_lk.cell_frac_anch == 1) & _m.reindex(_lk.index, fill_value=False)).sum())
        _off = int(((_lk.cell_frac_anch == 0) & _m.reindex(_lk.index, fill_value=False)).sum())
        _cnt[_lab] = (_on, _off)
    for _i, (_lab, (_on, _off)) in enumerate(_cnt.items()):
        _p = save_result(results, f"locked_balance_{_lab}", binomtest(_on, _on + _off, 0.5).pvalue)
    _a, _b = (_cnt["speed-\nmodulated"], _cnt["not speed-\nmodulated"])
    _orr, _pf = save_result(results, "locked_structure_odds", fisher_exact([[_a[0], _a[1]], [_b[0], _b[1]]]))
    _TI = pd.read_csv(_configured_file("of_theta_index_csv", root=PS))
    _TI = _TI[_TI.of == "OF1"][["mouse", "day", "cluster_id", "theta_index"]]
    _MT = M.merge(_TI, on=["mouse", "day", "cluster_id"], how="left")
    _MT = _MT[_MT.theta_index.notna() & _MT.excess.notna()].copy()
    _MT["sess"] = _MT.mouse.astype(str) + "D" + _MT.day.astype(str)
    _b1 = save_result(
        results,
        "theta_unadjusted",
        smf.mixedlm("excess ~ theta_index", _MT, groups=_MT["mouse"], vc_formula={"sess": "0 + C(sess)"}).fit(
            reml=True, method="lbfgs"
        ),
    )
    _b2 = save_result(
        results,
        "theta_identity_adjusted",
        smf.mixedlm(
            "excess ~ theta_index + C(identity)", _MT, groups=_MT["mouse"], vc_formula={"sess": "0 + C(sess)"}
        ).fit(reml=True, method="lbfgs"),
    )
    for _k, _g in _MT.groupby("identity"):
        if len(_g) < 150:
            continue
        _m = save_result(
            results,
            f"theta_{_k}",
            smf.mixedlm(
                "excess ~ theta_index", _g, groups=_g["mouse"], vc_formula={"sess": "0 + C(sess)"}
            ).fit(reml=True, method="lbfgs"),
        )
    _A = pd.read_csv(_configured_file("adi_by_identity_csv", root=PS))
    _AO = ORDER
    _ps = []
    for _i, _k in enumerate(_AO):
        _v = _A[_k].dropna()
        _ps.append(save_result(results, f"adi_{_k}", wilcoxon(_v).pvalue))
    _ps = save_result(results, "adi_holm", multipletests(_ps, method="holm")[1])
    save_result(results, "locked_MEC_balance", binomtest(_a[0], sum(_a), 0.5).pvalue)
    save_result(results, "locked_VIS_balance", binomtest(_b[0], sum(_b), 0.5).pvalue)
    write_values("fig2_single_units", results)


def fig2_supp_nonanchored():
    """Comparisons from fig2_supp_nonanchored.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import glob
    import os
    import pandas as pd
    from scipy.stats import wilcoxon

    def merged_or_shards(stem):
        """The single-run output when present, else its worker shards (rebuild_paper
        runs every step unsharded, so old shards beside it are stale)."""
        if os.path.exists(stem + ".csv"):
            return [stem + ".csv"]
        return sorted(glob.glob(stem + _configured_file("w_csv")))

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    ORDER = ["grid", "non-grid spatial", "non-spatial", "putative interneuron"]
    D = pd.concat(
        [pd.read_csv(f) for f in merged_or_shards(_configured_file("trial_map_stats", root=PS))],
        ignore_index=True,
    )
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS))
    M = D.merge(
        U[["mouse", "day", "cluster_id", "identity", "in_population"]], on=["mouse", "day", "cluster_id"]
    ).query("in_population")
    M = M[M.identity.isin(ORDER)].dropna(subset=["r0_anch", "r0_non"])
    save_result(results, "zero_offset_p", wilcoxon(M.r0_anch, M.r0_non).pvalue)
    save_result(results, "zero_offset_p", wilcoxon(M.r0_anch, M.r0_non).pvalue)
    write_values("fig2_supp_nonanchored", results)


def fig2_supp_rate():
    """Comparisons from fig2_supp_rate.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import glob
    import os
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    from statsmodels.stats.multitest import multipletests

    def merged_or_shards(stem):
        """The single-run output when present, else its worker shards (rebuild_paper
        runs every step unsharded, so old shards beside it are stale)."""
        if os.path.exists(stem + ".csv"):
            return [stem + ".csv"]
        return sorted(glob.glob(stem + _configured_file("w_csv")))

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    ORDER = ["grid", "non-grid spatial", "non-spatial", "putative interneuron"]
    D = pd.concat(
        [pd.read_csv(f) for f in merged_or_shards(_configured_file("trial_map_stats", root=PS))],
        ignore_index=True,
    )
    R = pd.concat(
        [pd.read_csv(f) for f in merged_or_shards(_configured_file("trial_rate_speed", root=PS))],
        ignore_index=True,
    )
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS))
    M = (
        D.merge(R, on=["mouse", "day", "cluster_id"])
        .merge(
            U[["mouse", "day", "cluster_id", "identity", "in_population"]], on=["mouse", "day", "cluster_id"]
        )
        .query("in_population")
    )
    M = M[M.identity.isin(ORDER)].reset_index(drop=True)
    lg = lambda a, b: np.log2((a + 0.1) / (b + 0.1))
    MIN_CELLS_CLASS = 5
    MEAS = [
        ("rate_pop_anch", "rate_pop_non", "spatially av.\n(unmatched)"),
        ("rate_a", "rate_n", "time av.\n(unmatched)"),
        ("rate_a_sm", "rate_n_sm", "time av.\nSPEED-MATCHED"),
    ]
    STAT = {}
    for a, b, nm in MEAS:
        d = M.dropna(subset=[a, b])
        STAT[nm] = (
            lg(d[a], d[b]).mean(),
            save_result(results, f"gain_{nm}", wilcoxon(d[a], d[b]).pvalue),
            len(d),
        )
    for j, (a, b, nm) in enumerate(
        (("rate_a", "rate_n", "unmatched"), ("rate_a_sm", "rate_n_sm", "speed-matched"))
    ):
        d = M.dropna(subset=[a, b]).copy()
        d["v"] = lg(d[a], d[b])
        SS = d.groupby(["mouse", "day", "identity"]).agg(v=("v", "mean"), n=("v", "size")).reset_index()
        SS = SS[SS.n >= MIN_CELLS_CLASS]
        pv = []
        for k in ORDER:
            q = SS[SS.identity == k]
            pv.append(
                save_result(results, f"identity_{nm}_{k}", wilcoxon(q.v).pvalue) if len(q) > 5 else np.nan
            )
        pv = save_result(results, f"identity_holm_{nm}", multipletests(pv, method="holm")[1])
    write_values("fig2_supp_rate", results)


def fig1_supp_of_decomp():
    """Comparisons from fig1_supp_of_decomp.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    import numpy as np
    from scipy.stats import wilcoxon
    from spatial_manifolds.encoding.open_field import OUT

    Z = np.load(_configured_file("of_xgb_examples_npz", root=OUT))
    models, L, visited = (list(Z["models"]), Z["walk_llh"], set(Z["walk_visited"]))
    path = ["P", "PH", "PHS"]
    for a, b in zip(path[:-1], path[1:]):
        la, lb = (L[models.index(a)], L[models.index(b)])
        p = save_result(results, f"model_{a}_{b}", wilcoxon(lb, la, alternative="greater").pvalue)
    for a, b in zip(path[:-1], path[1:]):
        save_result(
            results,
            f"model_{a}_{b}",
            wilcoxon(L[models.index(b)], L[models.index(a)], alternative="greater").pvalue,
        )
    write_values("fig1_supp_of_decomp", results)


def fig2_supp_vis_anchored():
    """Comparisons from fig2_supp_vis_anchored.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import os
    import numpy as np
    import pandas as pd
    import pynapple as nap
    from scipy.stats import kstest, wilcoxon
    from spatial_manifolds.anchoring.classifier import load_session_labels, smooth_nanaware

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    CACHE = _configured_file("vis_anchored_maps_npz", root=PS)
    SIGMA = 2.0
    from spatial_manifolds.data.session import NBIN, RZ, TL, clip_trials, vr_paths

    def target_cells():
        u = pd.read_csv(_configured_file("unit_table_csv", root=PS))
        reg = pd.read_csv(_configured_file("pc1_by_region_csv", root=PS))[
            ["mouse", "day", "cluster_id", "brain_region"]
        ]
        d = u.merge(reg, on=["mouse", "day", "cluster_id"], how="left", suffixes=("", "_r"))
        d["br"] = d.brain_region_r.fillna(d.brain_region).astype(str)
        lock = d[d.sess_switches & (d.label_sd == 0) & (d.cell_frac_anch == 1)].copy()
        lock["spd"] = lock.speed_p < 0.05
        return (lock[lock.br.str.startswith("VIS")].copy(), lock[lock.br.str.startswith("ENTm")].copy())

    def build_cache():
        vis, ent = target_cells()
        tt = pd.read_csv(_configured_file("trial_table_csv", root=PS))
        want = pd.concat([vis.assign(grp="VIS"), ent.assign(grp="ENT")])
        rows = []
        for (mo, dy), g in want.groupby(["mouse", "day"]):
            z = load_session_labels(int(mo), int(dy))
            if z is None:
                continue
            bp, cp = vr_paths(int(mo), int(dy))
            if not (os.path.exists(bp) and os.path.exists(cp)):
                continue
            beh = nap.load_file(bp)
            clusters = nap.load_file(cp)
            trials_all = beh["trials"].as_dataframe()
            _, orig = clip_trials(trials_all, clusters)
            keep = np.isin(trials_all.number.values.astype(int), orig)
            ids = [int(c) for c in z["cluster_id"]]
            have = [
                int(c)
                for c in g.cluster_id
                if int(c) in set((int(x) for x in clusters.index)) and int(c) in ids
            ]
            if not have:
                continue
            tn, trav = (beh["trial_number"], beh["travel"])
            dt = trav - (float(np.asarray(tn.values)[0]) - 1) * TL
            moving = beh["S"].threshold(3.0, method="above").time_support
            n_all = len(trials_all)
            tc = nap.compute_1d_tuning_curves(
                clusters[have], dt, nb_bins=n_all * NBIN, minmax=[0, n_all * TL], ep=moving
            )
            trial_no = np.asarray(z["trial"]).astype(int)
            cue = dict(
                zip(
                    tt[(tt.mouse == mo) & (tt.day == dy)].trial.astype(int),
                    tt[(tt.mouse == mo) & (tt.day == dy)].ttype,
                )
            )
            ct = np.array([cue.get(int(t), "?") for t in trial_no])
            frac = np.asarray(z["frac_anch"], float)
            for c in have:
                M = np.asarray(tc[c]).reshape(n_all, NBIN)[keep]
                S = np.array([smooth_nanaware(r, sigma=SIGMA) for r in M])
                _row = g[g.cluster_id == c].iloc[0]
                rows.append(
                    dict(
                        mouse=mo,
                        day=dy,
                        cluster_id=c,
                        grp=_row.grp,
                        spd=bool(_row.spd),
                        maps=S.astype(np.float32),
                        cue=ct,
                        pop=frac > 0.5,
                    )
                )
            print(f"  M{mo}D{dy}: {len(have)} cells", flush=True)
        np.savez_compressed(CACHE, rows=np.array(rows, dtype=object), allow_pickle=True)
        print(f"cached {len(rows)} cells")
        return rows

    SPD_CACHE = _configured_file("speed_profile_npz", root=PS)

    def speed_profile(sessions, nb):
        """Mean running speed by track position, used to assess position-speed confounding."""
        if os.path.exists(SPD_CACHE):
            z_ = np.load(SPD_CACHE)
            if len(z_["profile"]) == nb:
                return z_["profile"]
        acc = []
        for mo, dy in sessions:
            bp, _ = vr_paths(int(mo), int(dy))
            if not os.path.exists(bp):
                continue
            beh = nap.load_file(bp)
            S_ = beh["S"]
            trav = beh["travel"]
            t_ = np.asarray(S_.index)
            v_ = np.asarray(S_.values)
            pos = np.interp(t_, np.asarray(trav.index), np.asarray(trav.values)) % TL
            ok = v_ >= 3.0
            num, _ = np.histogram(pos[ok], bins=nb, range=(0, TL), weights=v_[ok])
            den, _ = np.histogram(pos[ok], bins=nb, range=(0, TL))
            with np.errstate(invalid="ignore"):
                acc.append(num / np.where(den == 0, np.nan, den))
        prof = np.nanmean(np.array(acc), axis=0)
        np.savez_compressed(SPD_CACHE, profile=prof, n_sessions=len(acc))
        print(f"  cached the speed profile over {len(acc)} sessions")
        return prof

    def load_rows():
        if os.path.exists(CACHE):
            return list(np.load(CACHE, allow_pickle=True)["rows"])
        return build_cache()

    rows = load_rows()
    _sp = pd.read_csv(_configured_file("unit_table_csv", root=PS))[["mouse", "day", "cluster_id", "speed_p"]]
    _spd = {(int(a), int(b), int(c)): d for a, b, c, d in _sp.itertuples(index=False)}
    for r in rows:
        r["speed_p"] = _spd.get((int(r["mouse"]), int(r["day"]), int(r["cluster_id"])), np.nan)
    rows = [r for r in rows if np.isfinite(r["speed_p"])]
    V = [r for r in rows if r["grp"] == "VIS"]
    E_ = [r for r in rows if r["grp"] == "ENT"]
    nb = V[0]["maps"].shape[1]
    x = (np.arange(nb) + 0.5) * (TL / nb)

    def profile(r):
        p = np.nanmean(r["maps"], axis=0)
        return (p - np.nanmin(p)) / (np.nanmax(p) - np.nanmin(p) + 1e-12)

    PV = np.array([profile(r) for r in V])
    PE = np.array([profile(r) for r in E_])
    _pz = np.load(_configured_file("eye_anchoring_eye_position_profiles_gated_npz_2", root=_paths.DATA_ROOT))
    _pup = np.nanmean(np.concatenate([_pz["anch"], _pz["non"]]), axis=0)
    _px = (np.arange(len(_pup)) + 0.5) * (TL / len(_pup))
    _pup_i = np.interp(x, _px, _pup)

    def _corr(a, b):
        a = a - np.nanmean(a)
        b = b - np.nanmean(b)
        d = np.sqrt(np.nansum(a**2) * np.nansum(b**2))
        return np.nan if d == 0 else float(np.nansum(a * b) / d)

    _rv = np.array([_corr(p_, _pup_i) for p_ in PV])
    _rm = np.array([_corr(p_, _pup_i) for p_ in PE])

    def cue_split(rs):
        a, b = ([], [])
        for r in rs:
            for tag, acc in (("b", a), ("nb", b)):
                m = r["cue"] == tag
                if m.sum() >= 5:
                    pr = np.nanmean(r["maps"][m], axis=0)
                    acc.append((pr - np.nanmean(pr)) / (np.nanstd(pr) + 1e-12))
        return (np.array(a), np.array(b))

    rzm = (x >= RZ[0]) & (x <= RZ[1])
    for _tag, _rows_ in (("all visual", V), ("no speed tuning", [r for r in V if r["speed_p"] >= 0.05])):
        CA, CB = cue_split(_rows_)
        n = min(len(CA), len(CB))
        w = save_result(
            results, f"reward_zone_{_tag}", wilcoxon(CA[:n][:, rzm].mean(1), CB[:n][:, rzm].mean(1))
        )
    for _nm, _P in (("VIS", PV), ("ENT", PE)):
        _pk = x[np.argmax(_P, axis=1)]
        save_result(results, f"peak_uniformity_{_nm}", kstest(_pk / TL, "uniform"))
    for _nm, _r in (("VIS", _rv), ("MEC", _rm)):
        _f = _r[np.isfinite(_r)]
        save_result(results, f"peak_reward_fraction_{_nm}", wilcoxon(_f).pvalue)
    _SPD = speed_profile(sorted({(r["mouse"], r["day"]) for r in V + E_}), len(x))
    N_SUR = 500

    def _z(v):
        v = np.asarray(v, float)
        return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)

    _rng = np.random.default_rng(0)

    def _surrogate(v):
        F_ = np.fft.rfft(np.asarray(v, float) - np.mean(v))
        ph = _rng.uniform(0, 2 * np.pi, len(F_))
        ph[0] = 0.0
        return _z(np.fft.irfft(np.abs(F_) * np.exp(1j * ph), n=len(v)))

    _GL = [
        ("VIS-", [r for r in V if r["speed_p"] >= 0.05], "VIS\nno speed", "#3f9b4f"),
        ("VIS+", [r for r in V if r["speed_p"] < 0.05], "VIS\nspeed-mod", "#8fcf96"),
        ("ENT-", [r for r in E_ if r["speed_p"] >= 0.05], "ENT\nno speed", "#7b4173"),
        ("ENT+", [r for r in E_ if r["speed_p"] < 0.05], "ENT\nspeed-mod", "#bb8bb0"),
    ]
    _PROF = {}
    for _gn, _rows_, _, _ in _GL:
        _PROF[_gn] = np.array(
            [
                _z(np.nanmean(r["maps"], 0) - np.nanmean(np.nanmean(r["maps"], 0)))
                for r in _rows_
                if np.isfinite(np.nanmean(r["maps"], 0)).all()
            ]
        )

    def _medr(Pm, col):
        return float(np.median(Pm @ _z(col) / Pm.shape[1]))

    _REG = [("running speed", _SPD, "#4a7fb5"), ("luminance (pupil)", _pup_i, "#b8860b")]
    _ST = {}
    for _rn_, _reg, _ in _REG:
        for _gn, _, _, _ in _GL:
            obs = _medr(_PROF[_gn], _reg)
            nul = np.array([_medr(_PROF[_gn], _surrogate(_reg)) for _ in range(N_SUR)])
            pv = (np.sum(np.abs(nul) >= abs(obs)) + 1) / (N_SUR + 1)
            _ST[_rn_, _gn] = save_result(
                results, f"surrogate_{_rn_}_{_gn}", (obs, np.percentile(nul, [2.5, 50, 97.5]), pv)
            )
    write_values("fig2_supp_vis_anchored", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        required=True,
        choices=[
            "fig2_single_units",
            "fig2_supp_nonanchored",
            "fig2_supp_rate",
            "fig1_supp_of_decomp",
            "fig2_supp_vis_anchored",
        ],
    )
    args = parser.parse_args()
    analyses = {
        "fig2_single_units": fig2_single_units,
        "fig2_supp_nonanchored": fig2_supp_nonanchored,
        "fig2_supp_rate": fig2_supp_rate,
        "fig1_supp_of_decomp": fig1_supp_of_decomp,
        "fig2_supp_vis_anchored": fig2_supp_vis_anchored,
    }
    analyses[args.analysis]()
