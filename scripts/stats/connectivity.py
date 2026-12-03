"""Statistical comparisons for connectivity figures; calculations retain their source definitions."""


def fig4_monosynaptic():
    """Comparisons from fig4_monosynaptic.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import glob
    import os
    import numpy as np
    import pandas as pd
    from scipy.stats import mannwhitneyu
    from spatial_manifolds.anchoring.classifier import load_session_labels

    MS = _configured_file("monosyn_2", root=_paths.DATA_ROOT)
    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    DIST_TOL, N_CTRL = (40.0, 20)
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS))
    C = pd.concat(
        [pd.read_csv(f) for f in glob.glob(_configured_file("ms_connections2_w_csv", MS=MS))],
        ignore_index=True,
    )
    K = pd.concat(
        [pd.read_csv(f) for f in glob.glob(_configured_file("ms_cells2_w_csv", MS=MS))], ignore_index=True
    )
    ID = {(m, d, c): i for m, d, c, i in zip(U.mouse, U.day, U.cluster_id, U.identity)}
    C["ip"] = [ID.get((m, d, c)) for m, d, c in zip(C.mouse, C.day, C.pre)]
    C["iq"] = [ID.get((m, d, c)) for m, d, c in zip(C.mouse, C.day, C.post)]
    K["identity"] = [ID.get((m, d, c)) for m, d, c in zip(K.mouse, K.day, K.cluster_id)]
    Ki = K.dropna(subset=["identity"])

    def shuffle_enrichment(kind, a, b, n_shuf=2000, seed=0):
        """Compare a->b counts with within-session identity shuffles.
        Keep cells, edges and probe geometry fixed."""
        rng = np.random.default_rng(seed)
        cc = C[C.kind == kind]
        obs, null = (0, np.zeros(n_shuf))
        for (mo, dy), g in Ki.groupby(["mouse", "day"]):
            ids = g.cluster_id.astype(int).values
            # Exclude constant state sequences before computing pairwise correlations.
            lab = g.identity.values
            e = cc[(cc.mouse == mo) & (cc.day == dy)]
            e = e[e.pre.isin(ids) & e.post.isin(ids)]
            if not len(e):
                continue
            pos = {c: i for i, c in enumerate(ids)}
            pi = np.array([pos[int(x)] for x in e.pre])
            qi = np.array([pos[int(x)] for x in e.post])
            obs += int(((lab[pi] == a) & (lab[qi] == b)).sum())
            for s in range(n_shuf):
                sl = rng.permutation(lab)
                null[s] += ((sl[pi] == a) & (sl[qi] == b)).sum()
        p = (1 + (null >= obs).sum()) / (n_shuf + 1)
        return (obs, float(null.mean()), obs / max(null.mean(), 1e-09), p)

    for _k, _a, _b in (("exc", "grid", "grid"), ("inh", "putative interneuron", "grid")):
        _o, _e, _r, _p = save_result(results, f"enrichment_{_k}_{_a}_{_b}", shuffle_enrichment(_k, _a, _b))
    PAIRS = _configured_file("ms_pairs_by_identity_csv", MS=MS)
    if os.path.exists(PAIRS):
        P = pd.read_csv(PAIRS)
    else:
        GI = {"grid", "putative interneuron"}
        rows = []
        for (mo, dy), cells in K.groupby(["mouse", "day"]):
            z = load_session_labels(int(mo), int(dy))
            if z is None:
                continue
            L, ids = (z["labels"], z["cluster_id"].astype(int))
            lab = {int(c): L[i] for i, c in enumerate(ids) if np.nanstd(L[i]) > 0}
            pos = {int(r.cluster_id): (r.px, r.py) for _, r in cells.iterrows()}
            use = [c for c in cells.cluster_id.astype(int) if c in lab]
            if len(use) < 8:
                continue
            cc = C[(C.mouse == mo) & (C.day == dy)]
            conn = {frozenset((int(r.pre), int(r.post))) for _, r in cc.iterrows()}
            for i in range(len(use)):
                for j in range(i + 1, len(use)):
                    a, b = (use[i], use[j])
                    ia, ib = (ID.get((mo, dy, a)), ID.get((mo, dy, b)))
                    if ia is None or ib is None:
                        continue
                    x, y = (lab[a], lab[b])
                    m = np.isfinite(x) & np.isfinite(y)
                    if m.sum() < 20 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
                        continue
                    p_, q_ = (pos.get(a), pos.get(b))
                    rows.append(
                        dict(
                            mouse=mo,
                            day=dy,
                            pair="grid+int"
                            if {ia, ib} == GI
                            else "grid+grid"
                            if ia == ib == "grid"
                            else "int+int"
                            if ia == ib == "putative interneuron"
                            else "other",
                            conn=frozenset((a, b)) in conn,
                            r=float(np.corrcoef(x[m], y[m])[0, 1]),
                            d=float(np.hypot(p_[0] - q_[0], p_[1] - q_[1])) if p_ and q_ else np.nan,
                        )
                    )
        P = pd.DataFrame(rows).dropna(subset=["r", "d"])
        P.to_csv(PAIRS, index=False)
    PAIR_ORDER = ["grid+grid", "grid+int", "int+int", "other"]
    for k in PAIR_ORDER:
        q = P[P.pair == k]
        a = q[q.conn]
        pool = q[~q.conn]
        ctl = []
        for _, r in a.iterrows():
            cand = pool[(pool.mouse == r.mouse) & (pool.day == r.day) & ((pool.d - r.d).abs() <= DIST_TOL)]
            if len(cand):
                ctl.append(cand.sample(min(N_CTRL, len(cand)), random_state=0).r.values)
        ctl = np.concatenate(ctl) if ctl else np.array([])
        p_ = (
            save_result(results, f"pair_correlation_{k}", mannwhitneyu(a.r, ctl).pvalue)
            if len(a) >= 10 and len(ctl) > 10
            else np.nan
        )
    write_values("fig4_monosynaptic", results)


def fig5_supp_subnetwork():
    """Comparisons from fig5_supp_subnetwork.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import glob
    import os
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr, wilcoxon
    from spatial_manifolds.anchoring.classifier import load_session_labels

    MS, PS = (
        _configured_file("monosyn_2", root=_paths.DATA_ROOT),
        _configured_file("population_state", root=_paths.DATA_ROOT),
    )
    GI = ("grid", "putative interneuron")
    ICOL = {"grid": "#c04744", "putative interneuron": "#d95f02"}
    N_NULL = 1000
    DIST_TOL = 25
    N_ANG = 16

    def tables():
        U = pd.read_csv(_configured_file("unit_table_csv", root=PS))
        ID = {(m, d, c): i for m, d, c, i in zip(U.mouse, U.day, U.cluster_id, U.identity)}
        CN = pd.concat(
            [pd.read_csv(f) for f in sorted(glob.glob(_configured_file("ms_connections2_w_csv", MS=MS)))]
        )
        K = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(_configured_file("ms_cells2_w_csv", MS=MS)))])
        R = pd.read_csv(_configured_file("pc1_by_region_csv", root=PS))
        R = R[R.is_mec]
        return (ID, CN, K, R)

    def cell_table(ID, CN, K, R):
        rows = []
        for (mo, dy), k in K.groupby(["mouse", "day"]):
            p = R[(R.mouse == mo) & (R.day == dy)].set_index("cluster_id")
            ids = [int(c) for c in k.cluster_id if int(c) in p.index and ID.get((mo, dy, int(c))) in GI]
            if not ids:
                continue
            cc = CN[(CN.mouse == mo) & (CN.day == dy)]
            cc = cc[cc.pre.isin(ids) & cc.post.isin(ids)]
            part = {c: set() for c in ids}
            for a, b in zip(cc.pre.astype(int), cc.post.astype(int)):
                part[a].add(b)
                part[b].add(a)
            kk = k.set_index("cluster_id")
            for c in ids:
                rows.append(
                    dict(
                        mouse=mo,
                        day=dy,
                        cell=c,
                        ident=ID[mo, dy, c],
                        deg=len(part[c]),
                        member=len(part[c]) > 0,
                        n_spikes=kk.n_spikes.get(c),
                        px=kk.px.get(c),
                        py=kk.py.get(c),
                        excess=p.excess.get(c),
                    )
                )
        D = pd.DataFrame(rows)
        D["sess"] = D.mouse.astype(str) + "_" + D.day.astype(str)
        D["lns"] = np.log(D.n_spikes)
        return D

    def direction_table(CN, K):
        """Each MEC-MEC connection's dorsal offset and its expected chance of pointing dorsal."""
        C = pd.read_csv(_configured_file("cell_classifications_v2_csv_3", root=_paths.DATA_ROOT))
        reg = {(m, d, c): str(r) for m, d, c, r in zip(C.mouse, C.day, C.cluster_id, C.brain_region)}
        rows = []
        for (mo, dy), cc in CN.groupby(["mouse", "day"]):
            k = K[(K.mouse == mo) & (K.day == dy)].set_index("cluster_id")
            for a, b, kind in zip(cc.pre.astype(int), cc.post.astype(int), cc.kind):
                if not (
                    reg.get((mo, dy, a), "").startswith("ENTm")
                    and reg.get((mo, dy, b), "").startswith("ENTm")
                ):
                    continue
                x0, y0, x1, y1 = k.px[a], k.py[a], k.px[b], k.py[b]
                dist = np.hypot(x1 - x0, y1 - y0)
                if y1 == y0:
                    continue
                r = np.hypot(k.px - x0, k.py - y0)
                cand = (np.abs(r - dist) < DIST_TOL) & (k.index != a) & (k.py != y0)
                # the same candidates' angles from the presynaptic cell, as a distribution over bins
                ang = np.arctan2(k.py[cand] - y0, k.px[cand] - x0) % (2 * np.pi)
                h = np.histogram(ang, N_ANG, (0, 2 * np.pi))[0] / max(cand.sum(), 1)
                rows.append(
                    dict(
                        mouse=mo,
                        day=dy,
                        pre=a,
                        post=b,
                        kind=kind,
                        dx_um=x1 - x0,
                        dy_um=y1 - y0,
                        dist=dist,
                        up=float(y1 > y0),
                        expected=(k.py[cand] > y0).mean(),
                        **{f"a{i}": v for i, v in enumerate(h)},
                    )
                )
        return pd.DataFrame(rows).dropna(subset=["expected"])

    def coherence(D, seed=0):
        """Mean pairwise label correlation of the wired cells against matched sets."""
        rng = np.random.default_rng(seed)
        coh = lambda L: np.nanmean(np.corrcoef(L)[np.triu_indices(len(L), 1)])
        out = []
        for (mo, dy), g in D.groupby(["mouse", "day"]):
            z = load_session_labels(int(mo), int(dy))
            if z is None:
                continue
            lab = {int(c): z["labels"][i] for i, c in enumerate(z["cluster_id"])}
            g = g[[c in lab and np.isfinite(lab[c]).all() and (np.std(lab[c]) > 0) for c in g.cell]].copy()
            if g.member.sum() < 4 or (~g.member).sum() < 2:
                continue
            g["q"] = g.groupby("ident").lns.transform(
                lambda x: pd.qcut(x.rank(method="first"), min(3, len(x)), labels=False)
            )
            mem = g[g.member]
            obs = coh(np.array([lab[c] for c in mem.cell]))
            null = []
            for _ in range(N_NULL):
                pick = []
                for _, r in mem.iterrows():
                    pool = g[(g.ident == r.ident) & (g.q == r.q) & ~g.cell.isin(pick)]
                    if not len(pool):
                        pool = g[(g.ident == r.ident) & ~g.cell.isin(pick)]
                    pick.append(int(pool.cell.values[rng.integers(len(pool))]))
                null.append(coh(np.array([lab[c] for c in pick])))
            null = np.array(null)
            out.append(
                dict(
                    mouse=mo,
                    day=dy,
                    n_wired=len(mem),
                    n_cells=len(g),
                    obs=obs,
                    null=null.mean(),
                    null_sd=null.std(),
                    pct=float((null < obs).mean()),
                )
            )
        return pd.DataFrame(out)

    def main():
        ID, CN, K, R = tables()
        cpath, hpath = (
            _configured_file("ms_subnetwork_cells_csv", MS=MS),
            _configured_file("ms_subnetwork_coherence_csv", MS=MS),
        )
        D = cell_table(ID, CN, K, R)
        D.to_csv(cpath, index=False)
        O = pd.read_csv(hpath) if os.path.exists(hpath) else coherence(D)
        O.to_csv(hpath, index=False)
        d = D.dropna(subset=["excess"])
        dpath = _configured_file("ms_connection_direction_csv", MS=MS)
        direction_table(CN, K).to_csv(dpath, index=False)
        V = pd.read_csv(dpath)
        P = pd.read_csv(_configured_file("ms_pairs_by_identity_csv", MS=MS))
        S = P.groupby(["mouse", "day", "pair"]).r.mean().unstack()
        keys = [
            ("grid+grid", ICOL["grid"]),
            ("grid+int", "#7a5aa8"),
            ("int+int", ICOL["putative interneuron"]),
        ]
        for i, (kk, col) in enumerate(keys):
            q = (S[kk] - S.other).dropna()
            p = save_result(results, f"subnetwork_{kk}", wilcoxon(q).pvalue)
        for i, idn in enumerate(GI):
            q = d[d.ident == idn]
            m = save_result(results, f"membership_{idn}", smf.ols("excess ~ member + lns + C(sess)", q).fit())
        d = d.copy()
        d["res_e"] = save_result(
            results, "following_residuals", smf.ols("excess ~ lns + C(sess) + C(ident)", d).fit().resid
        )
        d["ldeg"] = np.log1p(d.deg)
        d["res_d"] = save_result(
            results, "degree_residuals", smf.ols("ldeg ~ lns + C(sess) + C(ident)", d).fit().resid
        )
        rho, p = save_result(results, "partial_correlation", spearmanr(d.res_d, d.res_e))
        m = save_result(results, "degree_model", smf.ols("excess ~ ldeg + lns + C(sess) + C(ident)", d).fit())
        p = save_result(results, "coherence_above_null", wilcoxon(O.obs - O.null).pvalue)
        for j, kind in enumerate(("inh", "exc")):
            q = V[V.kind == kind]
            S = q.assign(e=q.up - q.expected).groupby(["mouse", "day"]).agg(e=("e", "mean"), n=("e", "size"))
            S = S[S.n >= 10]
            p = save_result(results, f"lag_change_{kind}", wilcoxon(S.e).pvalue)

    main()
    write_values("fig5_supp_subnetwork", results)


def fig5_supp_narrow_continuum():
    """Comparisons from fig5_supp_narrow_continuum.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import glob
    import os
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy.stats import gaussian_kde, mannwhitneyu
    from spatial_manifolds.anchoring.classifier import load_session_labels

    MS = _configured_file("monosyn_2", root=_paths.DATA_ROOT)
    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    NAR_C, BRD_C = ("#d95f02", "0.45")
    POST = ["grid", "non-grid spatial", "non-spatial", "narrow"]
    EDGES = np.array([0.3, 1.5, 3, 5, 7.5, 10.3, 15, 22, 35, 200])
    MIN_BIN = 15
    DIST_TOL, N_CTRL = (40.0, 20)
    SMOOTH = "cr(lr, df=4)"
    RD_BW = 0.2
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS))
    CUT = float(U.rate_threshold_hz.dropna().iloc[0])
    U["nar"] = U.narrow.astype(bool)
    U["cls5"] = np.where(U.nar, "narrow", U.identity)
    C = pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob(_configured_file("ms_connections2_w_csv", MS=MS)))],
        ignore_index=True,
    )
    K = pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob(_configured_file("ms_cells2_w_csv", MS=MS)))],
        ignore_index=True,
    )
    K = K.merge(
        U[["mouse", "day", "cluster_id", "nar", "cls5", "firing_rate"]],
        on=["mouse", "day", "cluster_id"],
        how="inner",
    )
    K = K[K.firing_rate > 0].copy()
    K["sess"] = K.mouse.astype(str) + "_" + K.day.astype(str)
    K["lr"] = np.log10(K.firing_rate)
    K["above"] = (K.firing_rate >= CUT).astype(int)
    cnt = K.groupby(["sess", "cls5"]).size().unstack(fill_value=0)
    for c in POST:
        K[f"np_{c}"] = [cnt.loc[s, c] - (k == c) if c in cnt else 0 for s, k in zip(K.sess, K.cls5)]
    K["n_part"] = K[[f"np_{c}" for c in POST]].sum(1)
    K = K[K.n_part > 0]
    key = list(zip(K.mouse, K.day, K.cluster_id))
    CLS = dict(zip(key, K.cls5))
    C = C[[(m, d, p) in CLS and (m, d, q) in CLS for m, d, p, q in zip(C.mouse, C.day, C.pre, C.post)]]
    C["cpost"] = [CLS[m, d, q] for m, d, q in zip(C.mouse, C.day, C.post)]
    for kind in ("inh", "exc"):
        o = C[C.kind == kind].groupby(["mouse", "day", "pre"]).size()
        i = C[C.kind == kind].groupby(["mouse", "day", "post"]).size()
        K[f"{kind}_out"] = [o.get(k, 0) for k in key]
        K[f"{kind}_in"] = [i.get(k, 0) for k in key]
        for c in POST:
            oc = C[(C.kind == kind) & (C.cpost == c)].groupby(["mouse", "day", "pre"]).size()
            K[f"{kind}_to_{c}"] = [oc.get(k, 0) for k in key]
    K["bin"] = np.digitize(K.firing_rate, EDGES) - 1
    N, B = (K[K.nar], K[~K.nar])

    def binned(D, f):
        """f(group) -> (value, lo, hi) per rate bin with at least MIN_BIN cells."""
        out = []
        for b, g in D.groupby("bin"):
            if len(g) >= MIN_BIN and 0 <= b < len(EDGES) - 1:
                out.append((10 ** g.lr.mean(), *f(g), len(g)))
        return np.array(out)

    def frac_ci(g, col):
        k, n = ((g[col] > 0).sum(), len(g))
        p = k / n
        z = 1.96
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return (100 * p, 100 * (c - h), 100 * (c + h))

    def pct_ratio(num, den):
        """Pooled % of pairs, with a cell bootstrap interval."""

        def f(g):
            rng = np.random.default_rng(0)
            x, y = (g[num].values, g[den].values)
            bs = [
                x[i].sum() / max(y[i].sum(), 1) for i in (rng.integers(0, len(x), len(x)) for _ in range(500))
            ]
            return (100 * x.sum() / max(y.sum(), 1), *100 * np.percentile(bs, [2.5, 97.5]))

        return f

    def step_test(D, y, offset="n_part"):
        """Poisson, offset log partners: the straight-line slope on log rate, and
        the step at the cut over a smooth function of log rate."""
        d = D.assign(off=np.log(D[offset]))
        cl = dict(cov_type="cluster", cov_kwds={"groups": d.sess.astype("category").cat.codes})
        m1 = smf.glm(f'Q("{y}") ~ lr', d, family=sm.families.Poisson(), offset=d.off).fit(**cl)
        w = near(d)
        m2 = smf.glm(f'Q("{y}") ~ dl * above', w, family=sm.families.Poisson(), offset=w.off).fit(
            cov_type="cluster", cov_kwds={"groups": w.sess.astype("category").cat.codes}
        )
        return (
            m1.params["lr"],
            m1.pvalues["lr"],
            np.exp(m2.params["above"]),
            m2.pvalues["above"],
            np.exp(m2.conf_int().loc["above"]).values,
            len(w),
        )

    def near(D):
        """The cells within RD_BW of the cut, with log rate centred on it."""
        lc = np.log10(CUT)
        return D[(D.lr - lc).abs() < RD_BW].assign(dl=lambda d: d.lr - lc)

    def silverman(x, n_boot=500, seed=0):
        """Silverman's test of unimodality: the smallest KDE bandwidth giving one
        mode, and how often smoothed bootstrap samples need a larger one."""
        grid = np.linspace(x.min() - 0.5, x.max() + 0.5, 800)
        sd = x.std(ddof=1)

        def modes(h, v):
            y = gaussian_kde(v, bw_method=h / v.std(ddof=1))(grid)
            return int(((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])).sum())

        lo, hi = (0.001, 1.0)
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if modes(mid, x) > 1 else (lo, mid)
        rng = np.random.default_rng(seed)
        k = 0
        for _ in range(n_boot):
            v = rng.choice(x, len(x))
            v = v.mean() + (v - v.mean() + hi * rng.standard_normal(len(x))) / np.sqrt(1 + hi**2 / sd**2)
            k += modes(hi, v) > 1
        return (hi, (k + 1) / (n_boot + 1))

    def matched_ratio(y, offset="n_part", lo=1.5, hi=CUT):
        """Narrow over broad at matched rate below the cut: Poisson with log rate."""
        d = K[(K.firing_rate >= lo) & (K.firing_rate < hi)]
        d = d.assign(off=np.log(d[offset]), narrow=d.nar.astype(int))
        m = smf.glm(f"{y} ~ lr + narrow", d, family=sm.families.Poisson(), offset=d.off).fit(
            cov_type="cluster", cov_kwds={"groups": d.sess.astype("category").cat.codes}
        )
        return (np.exp(m.params["narrow"]), np.exp(m.conf_int().loc["narrow"]).values, m.pvalues["narrow"])

    def intervals(f, letter):
        for D, col, nm in ((B, BRD_C, "broad"), (N, NAR_C, "narrow")):
            a = save_result(results, f"interval_{letter}_{nm}", binned(D, f))

    lrn = np.log10(U[U.nar & (U.firing_rate > 0)].firing_rate.values)
    h_crit, p_uni = save_result(results, "narrow_rate_unimodality", silverman(lrn))
    sN = save_result(results, "inhibitory_step", step_test(N, "inh_out"))
    rB = save_result(results, "inhibitory_ratio", matched_ratio("inh_out"))
    intervals(lambda g: frac_ci(g, "inh_out"), "B")
    intervals(pct_ratio("inh_out", "n_part"), "C")
    for c in POST:
        a = save_result(results, f"target_interval_{c}", binned(N, pct_ratio(f"inh_to_{c}", f"np_{c}")))
    a = save_result(results, "broad_inhibitory_interval", binned(B, pct_ratio("inh_out", "n_part")))
    for c in POST:
        s = save_result(
            results,
            f"inhibitory_target_{c}",
            step_test(N.assign(npc=N[f"np_{c}"]).query("npc > 0"), f"inh_to_{c}", "npc"),
        )
    sE = save_result(results, "excitatory_step", step_test(N, "exc_out"))
    rE = save_result(results, "excitatory_ratio", matched_ratio("exc_out"))
    intervals(pct_ratio("exc_out", "n_part"), "E")
    sF = save_result(results, "input_step", step_test(N, "exc_in"))
    rF = save_result(results, "input_ratio", matched_ratio("exc_in"))
    intervals(pct_ratio("exc_in", "n_part"), "F")
    BINW = 100 / 101
    L = C[C.kind == "inh"].copy()
    RT = dict(zip(key, K.firing_rate))
    NR = dict(zip(key, K.nar))
    L["rate"] = [RT[m, d, p] for m, d, p in zip(L.mouse, L.day, L.pre)]
    L["nar"] = [NR[m, d, p] for m, d, p in zip(L.mouse, L.day, L.pre)]
    L["lat"] = (L.lag_ms / BINW).round()
    L["lr"] = np.log10(L.rate)
    L["bin"] = np.digitize(L.rate, EDGES) - 1
    Ln = L[L.nar].assign(
        sess=lambda d: d.mouse.astype(str) + "_" + d.day.astype(str),
        above=lambda d: (d.rate >= CUT).astype(int),
    )
    _cl = dict(cov_type="cluster", cov_kwds={"groups": Ln.sess.astype("category").cat.codes})
    mL1 = save_result(results, "latency_rate", smf.ols("lat ~ lr", Ln).fit(**_cl))
    _w = near(Ln)
    mL = save_result(
        results,
        "latency_step",
        smf.ols("lat ~ dl * above", _w).fit(
            cov_type="cluster", cov_kwds={"groups": _w.sess.astype("category").cat.codes}
        ),
    )
    R = pd.read_csv(_configured_file("pc1_by_region_csv", root=PS))
    R = (
        R[R.is_mec]
        .dropna(subset=["excess"])
        .merge(
            U[["mouse", "day", "cluster_id", "nar", "firing_rate", "identity"]],
            on=["mouse", "day", "cluster_id"],
        )
    )
    R = R[R.firing_rate > 0].copy()
    R["lr"] = np.log10(R.firing_rate)
    R["bin"] = np.digitize(R.firing_rate, EDGES) - 1
    R["above"] = (R.firing_rate >= CUT).astype(int)
    R["sess"] = R.mouse.astype(str) + "_" + R.day.astype(str)
    Rn = R[R.nar]
    mH1 = save_result(
        results,
        "narrow_following_rate",
        smf.mixedlm("excess ~ lr", Rn, groups=Rn["mouse"], vc_formula={"sess": "0 + sess"}).fit(reml=True),
    )
    _w = near(Rn)
    mH = save_result(
        results,
        "narrow_following_step",
        smf.mixedlm("excess ~ dl * above", _w, groups=_w["mouse"], vc_formula={"sess": "0 + sess"}).fit(
            reml=True
        ),
    )
    Ra = R.assign(narrow=R.nar.astype(int))
    mH3 = save_result(
        results,
        "following_smooth_rate",
        smf.mixedlm(
            f"excess ~ {SMOOTH} + narrow", Ra, groups=Ra["mouse"], vc_formula={"sess": "0 + sess"}
        ).fit(reml=True),
    )
    mH0 = save_result(
        results,
        "following_unadjusted",
        smf.mixedlm("excess ~ narrow", Ra, groups=Ra["mouse"], vc_formula={"sess": "0 + sess"}).fit(
            reml=True
        ),
    )
    Rm = R[(R.firing_rate >= 1.5) & (R.firing_rate < CUT)].assign(narrow=lambda d: d.nar.astype(int))
    mH2 = save_result(
        results,
        "following_matched_rate",
        smf.mixedlm("excess ~ lr + narrow", Rm, groups=Rm["mouse"], vc_formula={"sess": "0 + sess"}).fit(
            reml=True
        ),
    )
    PAIRS = _configured_file("ms_pairs_by_cell_csv", MS=MS)
    if os.path.exists(PAIRS):
        P = pd.read_csv(PAIRS)
    else:
        rows = []
        for (mo, dy), cells in K.groupby(["mouse", "day"]):
            z = load_session_labels(int(mo), int(dy))
            if z is None:
                continue
            Lb, ids = (z["labels"], z["cluster_id"].astype(int))
            lab = {int(c): Lb[i] for i, c in enumerate(ids) if np.nanstd(Lb[i]) > 0}
            pos = {int(r.cluster_id): (r.px, r.py) for _, r in cells.iterrows()}
            use = [c for c in cells.cluster_id.astype(int) if c in lab]
            if len(use) < 8:
                continue
            cc = C[(C.mouse == mo) & (C.day == dy)]
            conn = {frozenset((int(a), int(b))) for a, b in zip(cc.pre, cc.post)}
            for i in range(len(use)):
                for j in range(i + 1, len(use)):
                    a, b = (use[i], use[j])
                    x, y = (lab[a], lab[b])
                    m = np.isfinite(x) & np.isfinite(y)
                    if m.sum() < 20 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
                        continue
                    pa, pb = (pos[a], pos[b])
                    rows.append(
                        (
                            mo,
                            dy,
                            a,
                            b,
                            frozenset((a, b)) in conn,
                            float(np.corrcoef(x[m], y[m])[0, 1]),
                            float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])),
                        )
                    )
        P = pd.DataFrame(rows, columns=["mouse", "day", "a", "b", "conn", "r", "d"]).dropna()
        P.to_csv(PAIRS, index=False)
    P["ca"] = [CLS.get((m, d, c)) for m, d, c in zip(P.mouse, P.day, P.a)]
    P["cb"] = [CLS.get((m, d, c)) for m, d, c in zip(P.mouse, P.day, P.b)]
    P = P.dropna(subset=["ca", "cb"])
    P = P[(P.ca == "narrow") | (P.cb == "narrow")].copy()
    ra = np.array([RT.get((m, d, c), np.nan) for m, d, c in zip(P.mouse, P.day, P.a)])
    rb = np.array([RT.get((m, d, c), np.nan) for m, d, c in zip(P.mouse, P.day, P.b)])
    P["nrate"] = np.where(
        (P.ca == "narrow") & (P.cb == "narrow"), np.sqrt(ra * rb), np.where(P.ca == "narrow", ra, rb)
    )
    P["partner"] = np.where(P.ca == "narrow", P.cb, P.ca)
    terc = np.nanpercentile(N.firing_rate, [100 / 3, 200 / 3])
    P["t"] = np.digitize(P.nrate, terc)
    for t in range(3):
        q = P[P.t == t]
        a, pool = (q[q.conn], q[~q.conn])
        ctl = []
        for _, r in a.iterrows():
            cand = pool[
                (pool.mouse == r.mouse)
                & (pool.day == r.day)
                & (pool.partner == r.partner)
                & ((pool.d - r.d).abs() <= DIST_TOL)
            ]
            if len(cand):
                ctl.append(cand.sample(min(N_CTRL, len(cand)), random_state=0).r.values)
        ctl = np.concatenate(ctl) if ctl else np.array([])
        p_ = save_result(results, f"pair_correlation_{t}", mannwhitneyu(a.r, ctl).pvalue)
    write_values("fig5_supp_narrow_continuum", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        required=True,
        choices=["fig4_monosynaptic", "fig5_supp_subnetwork", "fig5_supp_narrow_continuum"],
    )
    args = parser.parse_args()
    analyses = {
        "fig4_monosynaptic": fig4_monosynaptic,
        "fig5_supp_subnetwork": fig5_supp_subnetwork,
        "fig5_supp_narrow_continuum": fig5_supp_narrow_continuum,
    }
    analyses[args.analysis]()
