"""Build the original paper classification tables from newly computed session scores.

Preserves the original cohort, OF1/OF2 union, regional variants and module settings.
VR ramp/HD annotations retain the original optional-input handling and are logged.
No v2 substitution or archived CSV import is performed.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from spatial_manifolds.common import paths
from spatial_manifolds.common.config import file_path
from spatial_manifolds.encoding.classification import classify_cells_both_sessions
from spatial_manifolds.grid.modules import HDBSCAN_grid_modules
from spatial_manifolds.curation.shanks import reconstruct_shank_id
from spatial_manifolds.curation.legacy_vr import cell_classification_vr

MOUSE_DAYS = {
    20: [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    21: [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    22: [33, 34, 35, 36, 37, 38, 39, 40, 41],
    25: [16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
    26: [11, 12, 13, 14, 15, 16, 17, 18, 19],
    27: [16, 17, 18, 19, 20, 21, 22, 23, 24, 26],
    28: [16, 17, 18, 19, 20, 21, 22, 23, 25],
    29: [16, 17, 18, 19, 20, 21, 22, 23, 25],
}

other_areas = [
    "LING",
    "CUL2_3",
    "CUL4, 5",
    "DEC",
    "FOTU",
    "PYR",
    "UVU",
    "NOD",
    "SIM",
    "ANcr1",
    "ANcr2",
    "FL",
    "PFL",
    "COPY",
    "DN",
    "IP",
    "FN",
    "arb",
    "mcp",
    "scp",
    "icp",
    "VCO",
    "LAV",
    "MV",
    "SPIV",
    "SUV",
    "root",
    "MY",
    "P",
    "CB",
]


def check_session_inputs(mouse, day):
    """Distinguish an absent OF2 recording from absent analysis inputs for a present session."""
    anatomy = paths.configured("cluster_anatomy")
    if not anatomy.is_file():
        raise FileNotFoundError(anatomy)
    for session in ("VR", "OF1", "OF2"):
        folder = Path(
            file_path(
                "encoding_session_folder",
                source_path=str(paths.NWB_ROOT) + "/",
                mouse=mouse,
                day=day,
                session=session,
            )
        )
        if session == "OF2" and not folder.exists():
            continue
        for key in ("encoding_of_clusters", "encoding_of_behaviour"):
            recording = folder / file_path(key, mouse=mouse, day=day, session=session)
            if not recording.is_file():
                raise FileNotFoundError(recording)
        if session == "VR":
            continue
        groups = [
            ("encoding_shifted_grid_score_manual_smooth", "encoding_shifted_grid_score"),
            ("encoding_shifted_spatial_information_manual_smooth", "encoding_shifted_spatial_information"),
            ("encoding_shifted_speed_correlation",),
            ("encoding_shifted_hd_information", "encoding_shifted_hd_mean_vector_length"),
            ("encoding_theta_index",),
        ]
        for alternatives in groups:
            candidates = [folder / file_path(key) for key in alternatives]
            if not any(p.is_file() for p in candidates):
                raise FileNotFoundError("Missing original score input: " + " or ".join(map(str, candidates)))


def build_session(mouse, day, use_brain_regions, source_path):
    print(f"Processing M{mouse} D{day:02}...")

    if use_brain_regions:
        gcs, ngs, all_cells = classify_cells_both_sessions(
            mouse,
            day,
            percentile_threshold=95,
            source_path=source_path,
            verbose=False,
        )
    else:
        gcs, ngs, all_cells = classify_cells_both_sessions(
            mouse,
            day,
            percentile_threshold=95,
            source_path=source_path,
            verbose=False,
            disqualifying_regions=other_areas,
        )

    # Compare explicit cluster IDs; row indices can differ between selections.
    def _get_ids(df):
        """Get cluster_ids whether stored as index or column."""
        if "cluster_id" in df.columns:
            return set(df["cluster_id"].values)
        return set(df.index.values)

    gc_ids = _get_ids(gcs)
    ngs_ids = _get_ids(ngs)

    if "cluster_id" in all_cells.columns:
        _excl_mask = ~all_cells["cluster_id"].isin(gc_ids) & ~all_cells["cluster_id"].isin(ngs_ids)
    else:
        _excl_mask = ~all_cells.index.isin(gc_ids) & ~all_cells.index.isin(ngs_ids)
    others = all_cells[_excl_mask].copy()

    gcs = gcs.copy()
    ngs = ngs.copy()

    gcs["cell_type"] = "GC"
    ngs["cell_type"] = "NG"
    others["cell_type"] = "Other"

    # --- HDBSCAN grid modules ---
    gcs["grid_module"] = pd.NA
    ngs["grid_module"] = pd.NA
    others["grid_module"] = pd.NA

    try:
        g_m_ids, g_m_cluster_ids, _ = HDBSCAN_grid_modules(
            gcs,
            all_cells,
            mouse,
            day,
            min_cluster_size=3,
            cluster_selection_epsilon=3,
            curate_with_vr=False,
            curate_with_brain_region=True,
            figpath="",
            verbose=False,
        )
        for module_idx, cluster_ids in enumerate(g_m_cluster_ids):
            mask = gcs["cluster_id"].isin(cluster_ids)
            gcs.loc[mask, "grid_module"] = module_idx
    except Exception as e:
        raise RuntimeError(f"HDBSCAN failed for M{mouse} D{day}") from e

    combined = pd.concat([gcs, ngs, others], ignore_index=True)

    # Per-session assertion: exactly 1 row per cluster_id
    n_dupes = combined.duplicated("cluster_id").sum()
    if n_dupes > 0:
        raise ValueError(f"M{mouse} D{day}: duplicate cluster IDs")
    else:
        print(
            f"  ✓ M{mouse} D{day}: {len(combined)} unique cells  "
            f"(GC={len(combined[combined.cell_type == 'GC'])}  "
            f"NG={len(combined[combined.cell_type == 'NG'])}  "
            f"Other={len(combined[combined.cell_type == 'Other'])})"
        )

    # --- VR classification ---
    combined["ramp_cell"] = False
    combined["speed_modulated"] = False
    combined["vr_outbound_sign"] = pd.NA
    combined["vr_homebound_sign"] = pd.NA
    combined["vr_spatial_information"] = pd.NA
    combined["vr_spatial_information_sig"] = pd.NA

    combined = reconstruct_shank_id(combined, mouse, colname="probe_x")

    try:
        ramp_cells, ramp_and_speed_cells, non_spatial_cells = cell_classification_vr(
            mouse,
            day,
            percentile_threshold=99,
            source_path=source_path,
        )

        if len(ramp_cells) > 0:
            ramp_idx = ramp_cells.set_index("cluster_id")
            speed_mod_lookup = ramp_idx["speed_modulated"]
            out_sign_lookup = ramp_idx["ramp_class"].str[0]
            home_sign_lookup = ramp_idx["ramp_class"].str[1]

            mask = combined["cluster_id"].isin(ramp_idx.index)
            combined.loc[mask, "ramp_cell"] = True
            combined.loc[mask, "speed_modulated"] = combined.loc[mask, "cluster_id"].map(speed_mod_lookup)
            combined.loc[mask, "vr_outbound_sign"] = combined.loc[mask, "cluster_id"].map(out_sign_lookup)
            combined.loc[mask, "vr_homebound_sign"] = combined.loc[mask, "cluster_id"].map(home_sign_lookup)

    except FileNotFoundError as e:
        print(f"  WARNING: VR classification failed for M{mouse} D{day}: {e}")

    # --- VR spatial information ---
    try:
        spatial_path = file_path("legacy_vr_information_path", root=source_path, mouse=mouse, day=day)
        spatial_table = pd.read_parquet(spatial_path).set_index("cluster_id")
        si_lookup = spatial_table["spatial_information"]
        sig_lookup = spatial_table["sig"]

        mask = combined["cluster_id"].isin(spatial_table.index)
        combined.loc[mask, "vr_spatial_information"] = combined.loc[mask, "cluster_id"].map(si_lookup)
        combined.loc[mask, "vr_spatial_information_sig"] = combined.loc[mask, "cluster_id"].map(sig_lookup)
    except FileNotFoundError as e:
        print(f"  WARNING: Spatial information failed for M{mouse} D{day}: {e}")

    # --- classified_by: set 'neither' for Other cells ─────────────────
    # GC and NGS already have classified_by from classify_cells_both_sessions
    if "classified_by" not in combined.columns:
        combined["classified_by"] = pd.NA
    combined.loc[combined["cell_type"] == "Other", "classified_by"] = "neither"

    # --- Head direction cell classification ─────────────────────────────
    # HD information has no expected optimal spatial shift, so we
    # always use travel=0 (no lag) for classification, comparing
    # hd_information(travel=0) > null_hd_information(travel=0).
    hd_passes = {}  # cluster_id → {'OF1': bool, 'OF2': bool}
    for session in ["OF1", "OF2"]:
        hd_path = file_path("legacy_hd_path", root=source_path, mouse=mouse, day=day, session=session)
        try:
            hd_df = pd.read_parquet(hd_path)
            hd_score = hd_df.set_index(["cluster_id", "travel"])["hd_information"]
            hd_null = hd_df.set_index(["cluster_id", "travel"])["null_hd_information"]
            for cid in combined["cluster_id"].astype(int).unique():
                try:
                    score = hd_score.loc[(cid, 0)]
                    null_val = hd_null.loc[(cid, 0)]
                    score_f = float(score)
                    # null may be a scalar OR an array of shuffle scores
                    if hasattr(null_val, "__len__"):
                        null_arr = np.array(null_val, dtype=float)
                        null_arr = null_arr[~np.isnan(null_arr)]
                        threshold = float(np.nanpercentile(null_arr, 95)) if len(null_arr) > 0 else np.nan
                    else:
                        threshold = float(null_val) if pd.notna(null_val) else np.nan
                    passes = pd.notna(score_f) and pd.notna(threshold) and score_f > threshold
                except KeyError:
                    passes = False
                if cid not in hd_passes:
                    hd_passes[cid] = {}
                hd_passes[cid][session] = passes
        except FileNotFoundError:
            pass
        except Exception as e:
            raise RuntimeError(f"Invalid HD information ({session}) for M{mouse} D{day}") from e

    def _hd_classified_by(cid):
        entry = hd_passes.get(int(cid), {})
        sig1 = entry.get("OF1", False)
        sig2 = entry.get("OF2", False)
        if sig1 and sig2:
            return "both"
        if sig1:
            return "OF1"
        if sig2:
            return "OF2"
        return "neither"

    combined["head_direction_cell"] = combined["cluster_id"].apply(
        lambda cid: _hd_classified_by(cid) != "neither"
    )
    combined["head_direction_classified_by"] = combined["cluster_id"].apply(_hd_classified_by)

    return combined


def main():
    source_path = str(paths.NWB_ROOT) + "/"
    # Preflight the full cohort before expensive work or publishing either table.
    for mouse, days in MOUSE_DAYS.items():
        for day in days:
            check_session_inputs(mouse, day)
    results = {}
    for use_brain_regions, key in (
        (True, "cell_classifications_csv_2"),
        (False, "cell_classifications_no_regions_csv"),
    ):
        frames = [
            build_session(mouse, day, use_brain_regions, source_path)
            for mouse, days in MOUSE_DAYS.items()
            for day in days
        ]
        table = pd.concat(frames, ignore_index=True)
        if table.duplicated(["mouse", "day", "cluster_id"]).any():
            raise ValueError("Duplicate cells in completed legacy table")
        if table.empty or not {"travel", "cell_type", "grid_module", "shank_id"} <= set(table):
            raise ValueError("Incomplete legacy classification table")
        results[key] = table
    for key, table in results.items():
        destination = Path(file_path(key, root=paths.DATA_ROOT))
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".csv.tmp")
        table.to_csv(temporary, index=False)
        os.replace(temporary, destination)
        print(f"{len(table)} cells -> {destination}")


if __name__ == "__main__":
    main()
