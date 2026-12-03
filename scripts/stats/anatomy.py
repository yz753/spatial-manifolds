"""Statistical comparisons for anatomy figures; calculations retain their source definitions."""


def fig3_anatomy():
    """Comparisons from fig3_anatomy.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import math
    import re
    import numpy as np
    import pandas as pd
    from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
    from tifffile import imread

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    BG = str(_paths.ATLAS_ROOT)
    DC_PATH = str(_paths.DATA_ROOT) + _configured_file("device_contact_id_annotations_csv")
    COL_GC, COL_NGS, COL_OTHER = ("#c04744", "#3171ae", "#888888")
    MIN_SPAN_UM = 200.0
    annotations_set = imread(_configured_file("bg_annotation_tiff", BG=BG))
    structure_set = pd.read_csv(_configured_file("bg_structures_csv", BG=BG))
    id_to_acr = dict(zip(structure_set["id"], structure_set["acronym"]))

    def stereo_to_ccf(SC, angle=-0.0873):
        SC = np.asarray(SC, float)
        stretch = SC / np.array([1.0, 0.9434, 1.0])
        rotate = np.array(
            [
                stretch[0] * math.cos(angle) - stretch[1] * math.sin(angle),
                stretch[0] * math.sin(angle) + stretch[1] * math.cos(angle),
                stretch[2],
            ]
        )
        return rotate + np.array([5400.0, 440.0, 5700.0])

    def _dc_to_ccf(d):
        return np.array([stereo_to_ccf(r) for r in d[["coord_SCs_z", "coord_SCs_y", "coord_SCs_x"]].values])

    _RE = {
        1: re.compile("^(CA[1-4]?|DG)(-|$)"),
        2: re.compile("^(PRE|PAR)\\d*$"),
        3: re.compile("^ENTm[123]"),
        4: re.compile("^ENTm[456]"),
        5: re.compile("^VIS"),
    }

    def region_class(acr):
        """0 other, 1 hippocampus, 2 pre/para, 3 MEC sup, 4 MEC deep, 5 visual."""
        for k, rx in _RE.items():
            if rx.match(str(acr)):
                return k
        return 0

    def _ids_to_numeric(aid_flat):
        numeric = np.zeros(len(aid_flat), dtype=int)
        for sid in np.unique(aid_flat):
            if sid == 0:
                continue
            acr = id_to_acr.get(sid, "root")
            for k, rx in _RE.items():
                if rx.match(acr):
                    numeric[aid_flat == sid] = k
                    break
        return numeric

    _dc_all = pd.read_csv(DC_PATH)
    _dc_all = _dc_all[_dc_all["mouse"] != 22]

    def get_mouse_contacts(mouse=None):
        d = _dc_all if mouse is None else _dc_all[_dc_all["mouse"] == mouse]
        return _dc_to_ccf(d)

    def fit_best_slice(fit_pts, extent_pts=None):
        """Fit AP-DV tilt to device contacts, not jittered cell locations; keep ML fixed."""
        if extent_pts is None:
            extent_pts = fit_pts
        centroid = fit_pts.mean(axis=0)
        ay_c = fit_pts[:, [0, 1]] - fit_pts[:, [0, 1]].mean(axis=0)
        _, _, Vt = np.linalg.svd(ay_c, full_matrices=False)
        major = Vt[0] if Vt[0][1] >= 0 else -Vt[0]
        minor = Vt[1] if Vt[1][0] >= 0 else -Vt[1]
        basis2 = np.array([major[0], major[1], 0.0])

        def project(pts):
            return (5700.0 - pts[..., 2], (pts - centroid) @ basis2)

        def reconstruct(u, v):
            p = np.empty(np.broadcast(np.asarray(u), np.asarray(v)).shape + (3,))
            p[..., 0] = centroid[0] + v * basis2[0]
            p[..., 1] = centroid[1] + v * basis2[1]
            p[..., 2] = 5700.0 - u
            return p

        u_e, v_e = project(extent_pts)
        pu, pv = ((u_e.max() - u_e.min()) * 0.08, (v_e.max() - v_e.min()) * 0.08)
        return dict(
            u_lim=(u_e.min() - pu, u_e.max() + pu),
            v_lim=(v_e.min() - pv, v_e.max() + pv),
            tilt_deg=np.degrees(np.arctan2(minor[1], minor[0])),
            project=project,
            reconstruct=reconstruct,
        )

    def sample_region_grid(fit, step=10):
        u_vals = np.arange(*fit["u_lim"], step)
        v_vals = np.arange(*fit["v_lim"], step)
        V, U = np.meshgrid(v_vals, u_vals, indexing="ij")
        g = fit["reconstruct"](U, V)
        idx = [np.round(g[..., k] / 10).astype(int) for k in range(3)]
        sh = annotations_set.shape
        ok = np.ones(idx[0].shape, bool)
        for k in range(3):
            ok &= (idx[k] >= 0) & (idx[k] < sh[k])
        aid = np.zeros(idx[0].shape, int)
        aid[ok] = annotations_set[idx[0][ok], idx[1][ok], idx[2][ok]]
        return (u_vals, v_vals, _ids_to_numeric(aid.ravel()).reshape(idx[0].shape))

    C = pd.read_csv(_configured_file("cell_classifications_v2_csv_3", root=_paths.DATA_ROOT))
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS))[
        ["mouse", "day", "cluster_id", "r", "identity"]
    ]
    D = C.merge(U, on=["mouse", "day", "cluster_id"], how="left")
    mec = D[D.brain_region.astype(str).str.startswith("ENTm")].copy()
    mec["ml"] = mec.coord_SCs_x.abs()
    mec["dv"] = mec.coord_SCs_y
    mec["depth"] = mec.coord_probe_y
    mec["layer"] = mec.brain_region.str.extract("ENTm(\\d)")[0]
    mec["sup"] = mec.layer.isin(["1", "2", "3"])
    sp = mec[mec.cell_class_of1.isin(["GC", "NGS"])].copy()
    sp["gc"] = (sp.cell_class_of1 == "GC").astype(float)

    def multi_shank(df, axis):
        span = df.groupby(["mouse", "day"])[axis].agg(lambda v: v.max() - v.min())
        return set(span[span >= MIN_SPAN_UM].index)

    def within_session(df, axis, yvar, restrict=True):
        sel = multi_shank(df, axis) if restrict else None
        ws = []
        for (mo, dy), g in df.dropna(subset=[yvar]).groupby(["mouse", "day"]):
            if sel is not None and (mo, dy) not in sel:
                continue
            if len(g) < 20 or g[axis].nunique() < 2 or g[yvar].nunique() < 2:
                continue
            r = spearmanr(g[axis], g[yvar])[0]
            if np.isfinite(r):
                ws.append(r)
        ws = np.array(ws)
        p = wilcoxon(ws).pvalue if len(ws) >= 6 else np.nan
        return (ws, p)

    from spatial_manifolds.anchoring.classifier import load_session_labels

    _rr_all = pd.read_csv(_configured_file("pc1_by_region_csv", root=PS))

    def example_correlations(mo, dy):
        z = load_session_labels(mo, dy)
        ids = [int(c) for c in z["cluster_id"]]
        cs = (
            C[(C.mouse == mo) & (C.day == dy)]
            .dropna(subset=["coord_SCs_x"])
            .assign(ml=lambda d: d.coord_SCs_x.abs())
            .set_index("cluster_id")
        )
        _all_nan = np.isnan(z["labels"]).all(axis=1)
        keep = sorted(
            [(i, c) for i, c in enumerate(ids) if c in cs.index and (not _all_nan[i])],
            key=lambda t: (cs.ml[t[1]], cs.coord_SCs_y[t[1]]),
        )
        cid = [c for _, c in keep]
        mls = np.array([cs.ml[c] for c in cid])
        rcls = np.array([region_class(cs.brain_region[c]) for c in cid])
        rr = _rr_all.query("mouse == @mo and day == @dy").set_index("cluster_id")
        rv = np.array([rr.r.get(c, np.nan) for c in cid])
        ok = np.isfinite(rv)
        rho = save_result(results, f"example_all_M{mo}D{dy}", spearmanr(mls[ok], rv[ok]))
        mec_ = ok & np.isin(rcls, (3, 4))
        rho_m = save_result(results, f"example_MEC_M{mo}D{dy}", spearmanr(mls[mec_], rv[mec_]))

    def test_grid_axis(axis):
        ws, p = save_result(results, f"grid_fraction_{axis}", within_session(sp, axis, "gc"))

    IDENT = [
        ("grid", "grid", COL_GC),
        ("non-grid spatial", "non-grid spatial", COL_NGS),
        ("non-spatial", "non-spatial", "#888888"),
        ("putative interneuron", "interneuron", "#d95f02"),
    ]

    def mixed_ml(df, y):
        """Estimate within-session ML slope per 100 um, adjusting for session mean ML.
        Use mouse random intercepts/slopes and nested session intercepts; binary y
        is a linear probability model. Return slope, p, counts and fit details."""
        import statsmodels.formula.api as smf

        d = df.dropna(subset=["ml", y]).copy()
        d["sess"] = d.mouse.astype(str) + "_" + d.day.astype(str)
        sm = d.groupby("sess").ml.transform("mean")
        # Separate within-session location from between-session probe placement.
        d["ml_w"], d["ml_b"] = ((d.ml - sm) / 100, (sm - sm.mean()) / 100)
        m = smf.mixedlm(
            f"{y} ~ ml_w + ml_b", d, groups=d["mouse"], re_formula="1 + ml_w", vc_formula={"sess": "0 + sess"}
        ).fit(reml=True, method="lbfgs")
        assert m.converged, f"mixed_ml({y}) did not converge"
        return (m.params["ml_w"], m.pvalues["ml_w"], d.mouse.nunique(), d.sess.nunique(), (m, sm.mean()))

    def test_composition():
        q0 = mec.dropna(subset=["identity"]).copy()
        q0["_sh"] = (q0.ml / 50).round() * 50
        sel = multi_shank(q0, "ml")
        for k, (idn, nm, col) in enumerate(IDENT):
            q0["y"] = (q0.identity == idn).astype(float)
            ws = []
            for kk, g in q0.groupby(["mouse", "day"]):
                if kk in sel and len(g) >= 20 and (g.y.nunique() > 1):
                    ws.append(spearmanr(g.ml, g.y)[0])
            ws = np.array(ws)
            p = save_result(results, f"composition_rank_{idn}", wilcoxon(ws).pvalue)
            b_, pm_, nmo, nse, fit_ = save_result(results, f"composition_mixed_{idn}", mixed_ml(q0, "y"))

    def test_layer():
        rows = []
        for (mo, dy), g in sp.groupby(["mouse", "day"]):
            a, b = (g[g.sup], g[~g.sup])
            if len(a) >= 10 and len(b) >= 10:
                rows.append((a.gc.mean(), b.gc.mean()))
        R = np.array(rows)
        pl = save_result(results, "superficial_deep", wilcoxon(R[:, 0] - R[:, 1]).pvalue)

    foll = mec.dropna(subset=["r"])
    N_ML_SESS = len(save_result(results, "following_ml", within_session(foll, "ml", "r"))[0])
    _EX = pd.read_csv(_configured_file("pc1_by_region_csv", root=PS))[
        ["mouse", "day", "cluster_id", "excess"]
    ]
    follx = foll.merge(_EX, on=["mouse", "day", "cluster_id"], how="left")

    def test_ml():
        _rp = save_result(
            results,
            "pooled_following_ml",
            spearmanr(follx.dropna(subset=["excess"]).ml, follx.dropna(subset=["excess"]).excess),
        )
        _ws, _p = save_result(results, "excess_ml", within_session(follx, "ml", "excess"))
        _b, _pm, _nmo, _nse, _fit = save_result(results, "excess_ml_mixed", mixed_ml(follx, "excess"))

    def test_border():
        from scipy.spatial import cKDTree

        CB = C.merge(_EX, on=["mouse", "day", "cluster_id"], how="left").dropna(
            subset=["coord_SCs_x", "coord_SCs_y", "coord_SCs_z"]
        )
        CB = CB[CB.brain_region.astype(str).str.match("^(ENTm|PAR|PRE)")].copy()
        CB["dist"] = np.nan
        for _mo, _g in CB.groupby("mouse"):
            try:
                _pts = np.array(
                    [stereo_to_ccf(r_) for r_ in _g[["coord_SCs_z", "coord_SCs_y", "coord_SCs_x"]].values]
                )
                _fit = fit_best_slice(get_mouse_contacts(_mo), extent_pts=_pts)
                _uv, _vv, _grid = sample_region_grid(_fit)
            except Exception as _e:
                raise
            _uv, _vv = (np.asarray(_uv), np.asarray(_vv))
            assert _grid.shape == (len(_vv), len(_uv)), (_grid.shape, len(_vv), len(_uv))
            _par, _mc = (_grid == 2, np.isin(_grid, (3, 4)))
            _nb = np.zeros_like(_par)
            _nb[1:, :] |= _mc[:-1, :]
            _nb[:-1, :] |= _mc[1:, :]
            _nb[:, 1:] |= _mc[:, :-1]
            _nb[:, :-1] |= _mc[:, 1:]
            _bi, _bj = np.where(_par & _nb)
            if len(_bi) < 20:
                continue
            _tree = cKDTree(np.c_[_uv[_bj], _vv[_bi]])
            _pu, _pv = _fit["project"](_pts)
            _d, _ = _tree.query(np.c_[_pu, _pv])
            _sg = np.where(_g.brain_region.astype(str).str.startswith("ENTm"), 1.0, -1.0)
            CB.loc[_g.index, "dist"] = _sg * _d
        CBv = CB.dropna(subset=["dist", "excess"])
        _m = CBv[CBv.dist >= 0]
        _rb = save_result(results, "border_pooled", spearmanr(_m.dist, _m.excess))
        _wb, _pb = save_result(
            results, "border_within_session", within_session(_m.assign(ml=_m.dist), "ml", "excess")
        )
        _near = CBv[CBv.dist.abs() <= 250]
        _pn = save_result(
            results,
            "border_neighbours",
            mannwhitneyu(_near[_near.dist < 0].excess, _near[_near.dist >= 0].excess).pvalue,
        )

    def test_axes():
        SUMM = [("M–L", "ml"), ("D–V", "dv")]
        for i, (nm, axis) in enumerate(SUMM):
            ws, p = save_result(results, f"following_{axis}", within_session(foll, axis, "r"))

    CTL = pd.read_csv(_configured_file("fig4_controls_cells_csv", root=PS))
    CM = CTL[CTL.mec]

    def _ws(df, y, min_cells=20):
        out = {}
        for k, g in df.dropna(subset=["ml", y]).groupby(["mouse", "day"]):
            if len(g) >= min_cells and g.ml.nunique() > 1 and (g[y].nunique() > 1):
                out[k] = spearmanr(g.ml, g[y])[0]
        return pd.Series(out)

    def test_lso():
        a_, b_ = (_ws(CM, "r"), _ws(CM, "r_lso"))
        k_ = a_.index.intersection(b_.index)
        for i, v in enumerate((a_[k_], b_[k_])):
            pv_ = save_result(results, f"leave_shank_out_{i}", wilcoxon(v).pvalue)

    for _mo, _dy in ((25, 25), (26, 19)):
        example_correlations(_mo, _dy)
    _axD = test_composition()
    test_ml()
    for _mo, _dy in ((28, 25), (29, 25)):
        example_correlations(_mo, _dy)
    test_grid_axis("dv")
    test_layer()
    test_border()
    test_axes()
    test_lso()
    write_values("fig3_anatomy", results)


def fig3_supp_laminar():
    """Comparisons from fig3_supp_laminar.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr, wilcoxon

    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    DC = str(_paths.DATA_ROOT) + _configured_file("device_contact_id_annotations_csv")
    MIN_SPAN_UM = 200.0
    GC_C, FOL_C = ("#c04744", "#2b6cb0")

    def within_session(df, xv, yv, restrict=True):
        """Per-session Spearman, on sessions that actually span the axis."""
        out = []
        for _, g in df.dropna(subset=[xv, yv]).groupby(["mouse", "day"]):
            if restrict and g[xv].max() - g[xv].min() < MIN_SPAN_UM:
                continue
            if len(g) < 20 or g[xv].nunique() < 2 or g[yv].nunique() < 2:
                continue
            r = spearmanr(g[xv], g[yv])[0]
            if np.isfinite(r):
                out.append(r)
        out = np.array(out)
        return (out, wilcoxon(out).pvalue if len(out) >= 6 else np.nan)

    con = pd.read_csv(DC)
    con = con[con.brain_region.astype(str).str.startswith("ENTm")].copy()
    con["sup"] = con.brain_region.str.extract("ENTm(\\d)")[0].isin(["1", "2", "3"])
    con["ml"] = con.coord_SCs_x.abs()
    C = pd.read_csv(_configured_file("cell_classifications_v2_csv_3", root=_paths.DATA_ROOT))
    C = C[C.brain_region.astype(str).str.startswith("ENTm")].copy()
    C["sup"] = C.brain_region.str.extract("ENTm(\\d)")[0].isin(["1", "2", "3"])
    C["ml"] = C.coord_SCs_x.abs()
    C["supf"] = C.sup.astype(float)
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS))[
        ["mouse", "day", "cluster_id", "r", "in_population"]
    ]
    C = C.merge(U, on=["mouse", "day", "cluster_id"], how="left")
    SP = C[C.cell_class_of1.isin(["GC", "NGS"])].copy()
    SP["gc"] = (SP.cell_class_of1 == "GC").astype(float)
    FO = C[C.in_population.fillna(False) & C.r.notna()].copy()
    rho, pv = save_result(results, "pooled_contacts", spearmanr(con.ml, con.sup.astype(float)))
    ws = save_result(
        results,
        "contact_correlations",
        np.array(
            [
                spearmanr(g.ml, g.sup.astype(float))[0]
                for _, g in con.groupby("mouse")
                if g.ml.nunique() > 1 and g.sup.nunique() > 1
            ]
        ),
    )
    ws = ws[np.isfinite(ws)]
    save_result(results, "contact_wilcoxon", wilcoxon(ws).pvalue)
    w, pw = save_result(results, "superficial_gradient", within_session(C, "ml", "supf"))
    for k, (df, yv, nm, col, letter) in enumerate(
        ((SP, "gc", "grid identity", GC_C, "C"), (FO, "r", "following", FOL_C, "D"))
    ):
        strata = [("all\nlayers", df), ("superficial", df[df.sup]), ("deep", df[~df.sup])]
        for i, (lab, s) in enumerate(strata):
            w, pw = save_result(results, f"stratum_{yv}_{lab}", within_session(s, "ml", yv))
            if not len(w):
                continue
    write_values("fig3_supp_laminar", results)


def fig2_supp_anatomy():
    """Comparisons from fig2_supp_anatomy.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr, wilcoxon

    MIN_SPAN_UM = 200.0
    PS = _configured_file("population_state", root=_paths.DATA_ROOT)
    ORDER = ["grid", "non-grid spatial", "non-spatial", "putative interneuron"]
    U = pd.read_csv(_configured_file("unit_table_csv", root=PS))
    C = pd.read_csv(_configured_file("cell_classifications_v2_csv_3", root=_paths.DATA_ROOT))[
        ["mouse", "day", "cluster_id", "coord_SCs_x", "coord_SCs_y"]
    ]
    M = U[U.in_population & U.r.notna() & U.identity.isin(ORDER)].merge(
        C, on=["mouse", "day", "cluster_id"], how="left"
    )
    AXES = [
        ("ml_um", "medial–lateral (µm)"),
        ("coord_SCs_y", "dorsal–ventral (µm)"),
        ("coord_probe_y", "probe depth (µm)"),
    ]
    M["ml_um"] = M.coord_SCs_x.abs()
    M = M.dropna(subset=[a for a, _ in AXES]).reset_index(drop=True)
    M["sess"] = M.mouse.astype(str) + "D" + M.day.astype(str)
    for a, _ in AXES:
        M[f"z_{a}"] = M.groupby("mouse")[a].transform(
            lambda v: (v - v.mean()) / (v.std(ddof=1) if v.std(ddof=1) else np.nan)
        )
    M = M.dropna(subset=[f"z_{a}" for a, _ in AXES]).reset_index(drop=True)

    def fit(dv, terms, C=C):
        # Retain the original formula namespace, including its fallback behaviour.
        """Pass groups by column name so missing-value removal keeps rows aligned."""
        try:
            return smf.mixedlm(
                f"{dv} ~ {terms}", data=M, groups="mouse", vc_formula={"sess": "0 + C(sess)"}
            ).fit(reml=False, method="lbfgs")
        except Exception:
            try:
                return smf.mixedlm(f"{dv} ~ {terms}", data=M, groups="mouse").fit(reml=False, method="lbfgs")
            except Exception:
                return None

    for a, lab in AXES:
        m1 = save_result(results, f"axis_{a}", fit("r", f"z_{a}"))
        m2 = save_result(results, f"identity_adjusted_{a}", fit("r", f"z_{a} + C(identity)"))
    for k, (a, lab) in enumerate(AXES):
        ws = (
            M.groupby("sess")
            .apply(
                lambda d: (
                    spearmanr(d[a], d.r)[0]
                    if d[a].max() - d[a].min() >= MIN_SPAN_UM and len(d) >= 20 and (d[a].nunique() >= 2)
                    else np.nan
                )
            )
            .dropna()
        )
        pw = save_result(results, f"within_session_{a}", wilcoxon(ws).pvalue) if len(ws) >= 6 else np.nan
    write_values("fig2_supp_anatomy", results)


def fig7_supp_vis_examples():
    """Comparisons from fig7_supp_vis_examples.py."""
    from spatial_manifolds.statistics.results import save_result, write_values

    results = {}
    from spatial_manifolds.common.config import file_path as _configured_file
    import os
    import numpy as np
    import pandas as pd
    from spatial_manifolds.curation import anatomy_slice as ANA
    import fig2_supp_vis_anchored as F
    from spatial_manifolds.anchoring.classifier import load_session_labels, major_transitions

    REG = pd.read_csv(_configured_file("f_ps_pc1_by_region_csv", F_PS=F.PS))
    MIN_AXIS = 10
    BORDER_CSV = _configured_file("f_ps_s15_border_agreement_csv", F_PS=F.PS)
    SESS_CSV = _configured_file("f_ps_s15_border_sessions_csv", F_PS=F.PS)
    MIN_CELLS = 8
    MIN_HALF = 5
    MAX_SPAN = 100.0
    N_SHIFT = 100
    BORDER_AXIS_EXCLUDE_UM = 0.0
    WIN = 15
    N_TRIG_NULL = 200
    SH_SESS = _configured_file("f_ps_s15_shared_sessions_csv", F_PS=F.PS)
    SH_CELL = _configured_file("f_ps_s15_shared_cells_csv", F_PS=F.PS)
    SH_TRIG = _configured_file("f_ps_s15_shared_triggered_npz", F_PS=F.PS)

    def _z(v):
        return (v - np.nanmean(v)) / np.nanstd(v)

    def _region_axis(L, frac):
        """PC1 of a structure's varying cells, signed to the anchored fraction."""
        v = np.nanstd(L, axis=1) > 0
        Mc = np.nan_to_num(L[v] - np.nanmean(L[v], axis=1, keepdims=True))
        pc = np.linalg.svd(Mc, full_matrices=False)[2][0]
        return -pc if np.corrcoef(pc, np.nan_to_num(frac))[0, 1] < 0 else pc

    def _shift_r(x, y, guard=5):
        """r(x, y) and r for every circular shift of x by >= guard trials (FFT)."""
        x = (x - x.mean()) / (x.std() + 1e-12)
        y = (y - y.mean()) / (y.std() + 1e-12)
        n = len(x)
        c = np.real(np.fft.ifft(np.conj(np.fft.fft(x)) * np.fft.fft(y))) / n
        sh = np.r_[guard : n - guard + 1]
        return (float(c[0]), c[sh])

    def _switches(pc):
        """Switch trials and direction (+1 into anchored) of a PC1."""
        t = major_transitions(pc)
        d = [np.sign(np.mean(pc[k : k + 3])) or 1.0 for k in t]
        return (np.array(t, int), np.array(d))

    def _split_half(L, frac, rng, n=100):
        """Spearman-Brown reliability of a structure's PC1 from random half splits."""
        rs = []
        for _ in range(n):
            p = rng.permutation(len(L))
            h = len(L) // 2
            rs.append(abs(np.corrcoef(_region_axis(L[p[:h]], frac), _region_axis(L[p[h:]], frac))[0, 1]))
        r = float(np.mean(rs))
        return 2 * r / (1 + r)

    def shared_state(exclude=False):
        """Per session (F, and the traces behind E) and per cell (G)."""
        sfx = f"_ex{int(EXCLUDE_UM)}" if exclude else ""
        f_s, f_c, f_t = (
            SH_SESS.replace(".csv", sfx + ".csv"),
            SH_CELL.replace(".csv", sfx + ".csv"),
            SH_TRIG.replace(".npz", sfx + ".npz"),
        )
        if all((os.path.exists(f) for f in (f_s, f_c, f_t))):
            return (pd.read_csv(f_s), pd.read_csv(f_c), dict(np.load(f_t)))
        near = near_border() if exclude else set()
        srows, crows, trig = ([], [], {})
        for (mo, dy), g in REG.groupby(["mouse", "day"]):
            z = load_session_labels(int(mo), int(dy))
            if z is None:
                continue
            ids = np.array([int(c) for c in z["cluster_id"]])
            lab = np.asarray(z["labels"], float)
            frac = np.asarray(z["frac_anch"], float)
            g = g.set_index("cluster_id")
            struct = np.array(
                [
                    ""
                    if (int(mo), int(dy), int(c)) in near
                    else "MEC"
                    if str(g.brain_region.get(c, "")).startswith("ENTm")
                    else "VIS"
                    if str(g.brain_region.get(c, "")).startswith("VIS")
                    else ""
                    for c in ids
                ]
            )
            ok = ~np.isnan(lab).all(axis=1)
            var = ok & (np.nanstd(lab, axis=1) > 0)
            if min(((var & (struct == k)).sum() for k in ("MEC", "VIS"))) < MIN_AXIS:
                continue
            rng = np.random.default_rng(int(mo) * 100 + int(dy))
            ax_ = {k: _region_axis(lab[ok & (struct == k)], frac) for k in ("MEC", "VIS")}
            fr = {k: np.nanmean(lab[var & (struct == k)], axis=0) for k in ("MEC", "VIS")}
            n_tr = lab.shape[1]
            for trg in ("MEC", "VIS"):
                t, d = _switches(ax_[trg])
                t_ok = (t >= WIN) & (t <= n_tr - WIN)
                t, d = (t[t_ok], d[t_ok])
                if not len(t):
                    continue
                lags = np.arange(-WIN, WIN)
                for k in ("MEC", "VIS"):
                    X = np.array(
                        [dd * (fr[k][tt + lags] - fr[k][tt - 5 : tt].mean()) for tt, dd in zip(t, d)]
                    )
                    trig.setdefault(f"{trg}>{k}", []).append(X.mean(0))
                    N = []
                    for s_ in rng.integers(WIN, n_tr - WIN, N_TRIG_NULL):
                        f_ = np.roll(fr[k], s_)
                        N.append(
                            np.mean(
                                [dd * (f_[tt + lags] - f_[tt - 5 : tt].mean()) for tt, dd in zip(t, d)],
                                axis=0,
                            )
                        )
                    trig.setdefault(f"{trg}>{k}_null", []).append(np.array(N))
                trig.setdefault(f"{trg}_n", []).append(len(t))
            r_mv, null = _shift_r(ax_["MEC"], ax_["VIS"], guard=10)
            relM = _split_half(lab[ok & (struct == "MEC")], frac, rng)
            relV = _split_half(lab[ok & (struct == "VIS")], frac, rng)
            srows.append(
                dict(
                    mouse=int(mo),
                    day=int(dy),
                    n_trials=n_tr,
                    n_mec=int((var & (struct == "MEC")).sum()),
                    n_vis=int((var & (struct == "VIS")).sum()),
                    r_mv=r_mv,
                    null95=float(np.percentile(np.abs(null), 95)),
                    p_mv=float((np.sum(np.abs(null) >= abs(r_mv)) + 1) / (len(null) + 1)),
                    rel_mec=relM,
                    rel_vis=relV,
                    ceiling=float(np.sqrt(max(relM, 0) * max(relV, 0))),
                )
            )
            for i in np.flatnonzero(ok & np.isin(struct, ["MEC", "VIS"])):
                own = struct[i]
                row = dict(
                    mouse=int(mo), day=int(dy), cluster_id=int(ids[i]), structure=own, locked=bool(not var[i])
                )
                if var[i]:
                    for k in ("MEC", "VIS"):
                        if k == own:
                            m_ = ok & (struct == k)
                            m_[i] = False
                            pc = _region_axis(lab[m_], frac)
                        else:
                            pc = ax_[k]
                        r, nl = _shift_r(np.nan_to_num(lab[i]), pc)
                        row[f"r_{k}"] = r
                        row[f"cat_{k}"] = (
                            "follows"
                            if r > np.percentile(nl, 95)
                            else "opposes"
                            if r < np.percentile(nl, 5)
                            else "neither"
                        )
                crows.append(row)
            print(f"  M{mo}D{dy}: r {r_mv:+.2f}, ceiling {srows[-1]['ceiling']:.2f}", flush=True)
        S, C = (pd.DataFrame(srows), pd.DataFrame(crows))
        T = {}
        for k, v in trig.items():
            T[k] = np.array(v) if not k.endswith("_null") else np.stack(v)
        for X, f in ((S, f_s), (C, f_c)):
            X.to_csv(f + ".partial", index=False)
            os.replace(f + ".partial", f)
        np.savez(f_t + ".partial.npz", **T)
        os.replace(f_t + ".partial.npz", f_t)
        return (S, C, T)

    def _excess(x, pc, rng):
        r = float(np.corrcoef(x, pc)[0, 1])
        null = np.abs([np.corrcoef(np.roll(x, s_), pc)[0, 1] for s_ in rng.integers(5, len(x) - 5, N_SHIFT)])
        return (r, abs(r) - float(np.nanmean(null)))

    def _xcorr_lag(a, b, max_lag=10):
        """Lag (trials) of the peak cross-correlation; positive = b lags a."""
        best, lag = (-np.inf, 0)
        for l in range(-max_lag, max_lag + 1):
            x, y = (a[: len(a) - l], b[l:]) if l >= 0 else (a[-l:], b[: len(b) + l])
            c = np.corrcoef(x, y)[0, 1]
            if c > best:
                best, lag = (c, l)
        return lag

    def single_shank_sessions():
        """Select ML spans below MAX_SPAN, allowing within-shank position variation."""
        c = F.CELLXYZ.assign(ml=F.CELLXYZ.coord_SCs_x.abs())
        span = c.groupby(["mouse", "day"]).ml.agg(lambda v: v.max() - v.min())
        return set(span[span < MAX_SPAN].index)

    def border_agreement():
        """Measure cross-region and leave-one-out own-region agreement on single shanks.
        Compare session PC1s, including visual cells split by median distance to MEC."""
        if os.path.exists(BORDER_CSV) and os.path.exists(SESS_CSV):
            return (pd.read_csv(BORDER_CSV), pd.read_csv(SESS_CSV))
        from scipy.spatial import cKDTree

        ann, id2 = ANA._atlas()
        want = {
            k: {i for i, a in id2.items() if str(a).startswith(p)}
            for k, p in (("MEC", "ENTm"), ("VIS", "VIS"))
        }
        cx = F.CELLXYZ.set_index(["mouse", "day", "cluster_id"])
        single = single_shank_sessions()
        rows, srows = ([], [])
        for (mo, dy), g in REG.groupby(["mouse", "day"]):
            if (mo, dy) not in single:
                continue
            z = load_session_labels(int(mo), int(dy))
            if z is None:
                continue
            ids = np.array([int(c) for c in z["cluster_id"]])
            lab = np.asarray(z["labels"], float)
            frac = np.asarray(z["frac_anch"], float)
            g = g.set_index("cluster_id")
            struct = np.array(
                [
                    "MEC"
                    if str(g.brain_region.get(c, "")).startswith("ENTm")
                    else "VIS"
                    if str(g.brain_region.get(c, "")).startswith("VIS")
                    else ""
                    for c in ids
                ]
            )
            ok = ~np.isnan(lab).all(axis=1)
            var = ok & (np.nanstd(lab, axis=1) > 0)
            if min(((var & (struct == k)).sum() for k in ("MEC", "VIS"))) < MIN_AXIS:
                continue
            axes = {k: _region_axis(lab[ok & (struct == k)], frac) for k in ("MEC", "VIS")}
            key = [(int(mo), int(dy), int(c)) for c in ids]
            have = np.array([k in cx.index for k in key])
            P = np.full((len(ids), 3), np.nan)
            P[have] = ANA.to_ccf(
                cx.loc[[k for k, h in zip(key, have) if h]].reset_index(),
                ("coord_SCs_z", "coord_SCs_y", "coord_SCs_x"),
            )
            lo = np.maximum((np.nanmin(P, 0) / 10).astype(int) - 150, 0)
            hi = np.minimum((np.nanmax(P, 0) / 10).astype(int) + 150, ann.shape)
            cube = np.asarray(ann[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]])
            trees = {}
            for k in ("MEC", "VIS"):
                vox = np.argwhere(np.isin(cube, list(want[k])))
                trees[k] = cKDTree((vox + lo) * 10.0) if len(vox) else None
            if trees["MEC"] is None or trees["VIS"] is None:
                continue
            dcell = np.full(len(ids), np.nan)
            for k, other_ in (("MEC", "VIS"), ("VIS", "MEC")):
                mk = have & (struct == k)
                if mk.any():
                    dcell[mk] = trees[other_].query(P[mk])[0]
            axis_ok = ok & (np.nan_to_num(dcell, nan=np.inf) >= BORDER_AXIS_EXCLUDE_UM)
            if min(((axis_ok & var & (struct == k)).sum() for k in ("MEC", "VIS"))) < MIN_AXIS:
                continue
            axes = {k: _region_axis(lab[axis_ok & (struct == k)], frac) for k in ("MEC", "VIS")}
            rng = np.random.default_rng(int(mo) * 100 + int(dy))
            for i in np.flatnonzero(var & have & np.isin(struct, ["MEC", "VIS"])):
                own = struct[i]
                other = "VIS" if own == "MEC" else "MEC"
                x = np.nan_to_num(lab[i])
                r, ex = _excess(x, axes[other], rng)
                mine = axis_ok & (struct == own)
                mine[i] = False
                r_own, ex_own = _excess(x, _region_axis(lab[mine], frac), rng)
                rows.append(
                    dict(
                        mouse=int(mo),
                        day=int(dy),
                        cluster_id=int(ids[i]),
                        structure=own,
                        other=other,
                        dist=float(trees[other].query(P[i])[0]),
                        r=r,
                        excess=ex,
                        r_own=r_own,
                        excess_own=ex_own,
                    )
                )
            m, v = (axes["MEC"], axes["VIS"])
            r_mv = float(np.corrcoef(m, v)[0, 1])
            null = np.array(
                [np.corrcoef(m, np.roll(v, s_))[0, 1] for s_ in rng.integers(10, len(v) - 10, 1000)]
            )
            same = float(np.mean(np.sign(_z(m)) == np.sign(_z(v))))
            iv = np.flatnonzero(var & have & (struct == "VIS"))
            dv = np.array([trees["MEC"].query(P[i])[0] for i in iv])
            near, far = (iv[dv <= np.median(dv)], iv[dv > np.median(dv)])
            r_near = r_far = np.nan
            if len(near) >= MIN_HALF and len(far) >= MIN_HALF:
                r_near = float(np.corrcoef(m, _region_axis(lab[near], frac))[0, 1])
                r_far = float(np.corrcoef(m, _region_axis(lab[far], frac))[0, 1])
            srows.append(
                dict(
                    mouse=int(mo),
                    day=int(dy),
                    n_trials=len(m),
                    n_mec=int((var & (struct == "MEC")).sum()),
                    n_vis=int((var & (struct == "VIS")).sum()),
                    r_mv=r_mv,
                    null95=float(np.percentile(np.abs(null), 95)),
                    p_mv=float((np.sum(np.abs(null) >= abs(r_mv)) + 1) / (len(null) + 1)),
                    sign_agree=same,
                    lag=_xcorr_lag(_z(m), _z(v)),
                    d_split=float(np.median(dv)),
                    d_near=float(np.median(dv[dv <= np.median(dv)])),
                    d_far=float(np.median(dv[dv > np.median(dv)])),
                    r_near=r_near,
                    r_far=r_far,
                )
            )
            print(f"  M{mo}D{dy}: r(MEC,VIS) {r_mv:+.2f}, near {r_near:+.2f}, far {r_far:+.2f}", flush=True)
        D, S = (pd.DataFrame(rows), pd.DataFrame(srows))
        for X, f in ((D, BORDER_CSV), (S, SESS_CSV)):
            X.to_csv(f + ".partial", index=False)
            os.replace(f + ".partial", f)
        return (D, S)

    def border_stats(d, y="excess"):
        from scipy.stats import spearmanr, wilcoxon
        import statsmodels.formula.api as smf

        d = d.rename(columns={y: "_y"})
        ws = [
            spearmanr(g.dist, g._y)[0]
            for _, g in d.groupby(["mouse", "day"])
            if len(g) >= MIN_CELLS and g.dist.nunique() > 2
        ]
        ws = np.array([w for w in ws if np.isfinite(w)])
        dd = d.assign(sess=d.mouse.astype(str) + "_" + d.day.astype(str), dist_mm=d.dist / 1000)
        fit = smf.mixedlm("_y ~ dist_mm", dd, groups=dd["sess"]).fit(method="lbfgs")
        return dict(
            n_cells=len(d),
            n_sess=d.groupby(["mouse", "day"]).ngroups,
            rho_pooled=spearmanr(d.dist, d._y)[0],
            n_ws=len(ws),
            rho_ws=float(np.median(ws)),
            p_ws=float(wilcoxon(ws).pvalue),
            neg_ws=int((ws < 0).sum()),
            b=float(fit.params["dist_mm"]),
            p_lmm=float(fit.pvalues["dist_mm"]),
        )

    EXTENT_CSV = _configured_file("f_ps_s15_extent_csv", F_PS=F.PS)
    CELL_DIST_CSV = _configured_file("f_ps_s15_cell_dist_csv", F_PS=F.PS)
    EXCLUDE_UM = 100.0

    def session_extent():
        """Return each side's 90th-percentile 3D atlas distance to the VIS-MEC border."""
        if os.path.exists(EXTENT_CSV) and os.path.exists(CELL_DIST_CSV):
            return pd.read_csv(EXTENT_CSV).set_index(["mouse", "day"])
        from scipy.spatial import cKDTree

        ann, id2 = ANA._atlas()
        want = {
            k: {i for i, a in id2.items() if str(a).startswith(p)}
            for k, p in (("MEC", "ENTm"), ("VIS", "VIS"))
        }
        rows, cdist = ([], [])
        for (mo, dy), g in F.CELLXYZ[F.CELLXYZ.macro.isin(["MEC", "VIS"])].groupby(["mouse", "day"]):
            if set(g.macro) != {"MEC", "VIS"}:
                continue
            P = ANA.to_ccf(g, ("coord_SCs_z", "coord_SCs_y", "coord_SCs_x"))
            lo = np.maximum((P.min(0) / 10).astype(int) - 150, 0)
            hi = np.minimum((P.max(0) / 10).astype(int) + 150, ann.shape)
            cube = np.asarray(ann[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]])
            r = dict(mouse=int(mo), day=int(dy))
            for st, other in (("VIS", "MEC"), ("MEC", "VIS")):
                vox = np.argwhere(np.isin(cube, list(want[other])))
                m = (g.macro == st).values
                if not len(vox):
                    r[f"p90_{st}"] = np.nan
                    continue
                d = cKDTree((vox + lo) * 10.0).query(P[m])[0]
                r[f"p90_{st}"] = float(np.percentile(d, 90))
                r[f"n_{st}"] = int(m.sum())
                cdist.append(
                    pd.DataFrame(
                        dict(
                            mouse=int(mo),
                            day=int(dy),
                            cluster_id=g.cluster_id.values[m].astype(int),
                            structure=st,
                            dist=d,
                        )
                    )
                )
            rows.append(r)
        E = pd.DataFrame(rows)
        E["extent"] = E[["p90_VIS", "p90_MEC"]].min(1)
        E.to_csv(EXTENT_CSV, index=False)
        pd.concat(cdist, ignore_index=True).to_csv(CELL_DIST_CSV, index=False)
        return E.set_index(["mouse", "day"])

    def near_border():
        """(mouse, day, cluster_id) of cells within EXCLUDE_UM of the other structure."""
        session_extent()
        c = pd.read_csv(CELL_DIST_CSV)
        c = c[c.dist < EXCLUDE_UM]
        return set(zip(c.mouse.astype(int), c.day.astype(int), c.cluster_id.astype(int)))

    from scipy.stats import wilcoxon

    SS, CC, TT = shared_state(exclude=True)
    assert TT["MEC>VIS"].shape[0] == len(SS)
    D, _ = border_agreement()
    _ma = np.where(D.structure == "MEC", D.excess_own, D.excess)
    _va = np.where(D.structure == "VIS", D.excess_own, D.excess)
    _sess = D.mouse.astype(str) + "_" + D.day.astype(str)
    groups = [("VIS", "VIS", _va), ("VIS", "MEC", _ma), ("MEC", "MEC", _ma), ("MEC", "VIS", _va)]
    _pp = {}
    for (st, ax1, v1), (_, ax2, v2) in ((groups[0], groups[1]), (groups[2], groups[3])):
        m_ = (D.structure == st).values
        sm = pd.DataFrame(dict(s=_sess[m_], a=v1[m_], b=v2[m_])).groupby("s").median()
        _pp[st] = save_result(results, f"border_extent_{st}", wilcoxon(sm.a, sm.b).pvalue)
    for side, other, xa, ha in (("VIS", "MEC", 0.02, "left"), ("MEC", "VIS", 0.98, "right")):
        d_ = D[D.structure == side]
        for k, (y_, axis_) in enumerate((("excess_own", side), ("excess", other))):
            S_ = save_result(results, f"border_{side}_{y_}", border_stats(d_, y_))
    write_values("fig7_supp_vis_examples", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        required=True,
        choices=["fig3_anatomy", "fig3_supp_laminar", "fig2_supp_anatomy", "fig7_supp_vis_examples"],
    )
    args = parser.parse_args()
    analyses = {
        "fig3_anatomy": fig3_anatomy,
        "fig3_supp_laminar": fig3_supp_laminar,
        "fig2_supp_anatomy": fig2_supp_anatomy,
        "fig7_supp_vis_examples": fig7_supp_vis_examples,
    }
    analyses[args.analysis]()
