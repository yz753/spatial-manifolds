"""Reusable lfp speed_summary methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

ROOT = str(_paths.DATA_ROOT)
N_BOOT = 2000
GROUP_ORDER = ["speed interneurons", "speed principal", "non-speed interneurons", "non-speed principal"]


def load():
    C = pd.read_csv(_configured_file('lfp_speed_state_glm_cells_csv', root=ROOT))
    U = pd.read_csv(_configured_file('population_state_unit_table_csv', root=ROOT))
    U = U.rename(columns={"cluster_id": "cluster"})[
        ["mouse", "day", "cluster", "identity", "speed_r", "speed_p"]
    ]
    D = C.merge(U, on=["mouse", "day", "cluster"], how="inner")
    sp = (D.speed_p < 0.05) & (D.speed_r > 0)
    it = D.identity == "putative interneuron"
    D["group"] = np.select([sp & it, sp & ~it, ~sp & it, ~sp & ~it], GROUP_ORDER, default="")
    return D.replace([np.inf, -np.inf], np.nan).dropna(subset=["b_n", "b_int", "se_int"])


def per_session(D, col_n="b_n", col_i="b_int", col_se="se_int"):
    def agg(g):
        w = 1 / g[col_se].clip(lower=1e-4) ** 2
        return pd.Series(
            dict(b_n=np.average(g[col_n], weights=w), b_i=np.average(g[col_i], weights=w), n=len(g))
        )

    return D.groupby(["mouse", "day"]).apply(agg).reset_index()


def hboot(S, rng, n=N_BOOT):
    mice = S.mouse.unique()
    out = []
    for _ in range(n):
        parts = []
        for m in rng.choice(mice, len(mice), replace=True):
            g = S[S.mouse == m]
            parts.append(g.iloc[rng.integers(0, len(g), len(g))])
        B = pd.concat(parts)
        out.append(100 * B.b_i.mean() / B.b_n.mean())
    return np.percentile(out, [2.5, 97.5])
