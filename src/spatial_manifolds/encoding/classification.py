"""Original OF1/OF2 cell selections for legacy paper tables and encoding assays."""

import os
import numpy as np
import pandas as pd
import pynapple as nap
from spatial_manifolds.common.paths import configured
from spatial_manifolds.common.config import file_path
from spatial_manifolds.encoding.tuning import compute_vr_tcs, time_bs
from scipy.stats import gaussian_kde

DEFAULT_SOURCE_PATH = str(configured("nwb")) + "/"
BRAIN_LOCATIONS_CSV = configured("cluster_anatomy")
disqualifying_brain_areas_for_grid_cells = [
    "dhc",
    "FL",
    "PFL",
    "SIM",
    "arb",
    "root",
    "mcp",
    "VIS",
    "RSPagl6a",
    "RSPd5",
    "RSPd6a",
    "VISl1",
    "VISl2/3",
    "VISp1",
    "VISp2/3",
    "VISp4",
    "VISp5",
    "VISp6a",
    "VISp6b",
    "VISpl1",
    "VISpl2/3",
    "VISpl4",
    "VISpl5",
    "VISpl6a",
    "VISpor5",
    "mcp",
    "root",
    "APr",
    "SUB",
    "POST",
    "CUL4, 5",
    "VCO",
    "VISl4",
    "VISl5",
    "VISl6a",
    "VISl6b",
    "VISp6b",
    "VISpl6b",
    "VISpor6a",
    "VISpor6b",
    "dhc",
    "ec",
    "fp",
    "or",
]


def classify_cells_both_sessions(
    mouse,
    day,
    percentile_threshold=95,
    source_path=None,
    verbose=False,
    disqualifying_regions=disqualifying_brain_areas_for_grid_cells,
    use_optimal_travel=True,
    get_extra_info=False,
):
    """
    Classify cells using both OF1 and OF2 sessions.
    For each session, we attempt to classify cells as grid cells (GCs) or non-grid spatial cells (NGS) using the specified percentile threshold.
    We then combine the classifications from both sessions to create a unified classification scheme:
    - GCs: any cell classified as a GC in either OF1 or OF2.
    - NGS: any cell classified as NGS in either OF1 or OF2, but not classified as GC in either session.
    The function returns three DataFrames:
    - gcs_comb: combined grid cells from both sessions.
    - ngs_comb: combined non-grid spatial cells from both sessions, excluding any cells classified as GCs.
    - all_1: the full classification DataFrame from OF1, which
    """

    try:
        gcs_1, ngs_1, _, _, _, all_1 = cell_classification_of1(
            mouse,
            day,
            percentile_threshold=percentile_threshold,
            source_path=source_path,
            verbose=verbose,
            session="OF1",
            disqualifying_brain_areas_for_grid_cells=disqualifying_regions,
            disqualifying_brain_areas_for_spatial_cells=disqualifying_regions,
            use_optimal_travel=use_optimal_travel,
            get_extra_info=get_extra_info,
        )
    except FileNotFoundError:
        gcs_1, ngs_1, all_1 = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        if verbose:
            print(f"  M{mouse} D{day}: OF1 files not found.")

    try:
        gcs_2, ngs_2, _, _, _, all_2 = cell_classification_of1(
            mouse,
            day,
            percentile_threshold=percentile_threshold,
            source_path=source_path,
            verbose=verbose,
            session="OF2",
            disqualifying_brain_areas_for_grid_cells=disqualifying_regions,
            disqualifying_brain_areas_for_spatial_cells=disqualifying_regions,
            use_optimal_travel=use_optimal_travel,
            get_extra_info=get_extra_info,
        )
    except FileNotFoundError:
        gcs_2, ngs_2, all_2 = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        if verbose:
            print(f"  M{mouse} D{day}: OF2 files not found.")

    # --- Explicit combined ID sets ---
    gc1_ids = set(gcs_1["cluster_id"]) if len(gcs_1) > 0 else set()
    gc2_ids = set(gcs_2["cluster_id"]) if len(gcs_2) > 0 else set()
    ngs1_ids = set(ngs_1["cluster_id"]) if len(ngs_1) > 0 else set()
    ngs2_ids = set(ngs_2["cluster_id"]) if len(ngs_2) > 0 else set()

    combined_gc_ids = gc1_ids | gc2_ids
    combined_ngs_ids = (ngs1_ids | ngs2_ids) - combined_gc_ids

    # --- Merge OF2 scores into all_1 before extracting combined dataframes ---
    # Cells classified by OF2 would otherwise carry their (potentially negative) OF1 scores.
    if len(all_1) > 0:
        all_1 = all_1.copy()
        all_1["grid_score_of1"] = all_1["grid_score"]
        all_1["spatial_information_score_of1"] = all_1["spatial_information_score"]
        all_1["field_spacing_of1"] = all_1.get("field_spacing", pd.NA)
        all_1["orientation_of1"] = all_1.get("orientation", pd.NA)

        if len(all_2) > 0:
            of2_cols = ["grid_score", "spatial_information_score"]
            of2_rename = {
                "grid_score": "grid_score_of2",
                "spatial_information_score": "spatial_information_score_of2",
            }
            if "field_spacing" in all_2.columns:
                of2_cols.append("field_spacing")
                of2_rename["field_spacing"] = "field_spacing_of2"
            if "orientation" in all_2.columns:
                of2_cols.append("orientation")
                of2_rename["orientation"] = "orientation_of2"
            of2_lookup = all_2.set_index("cluster_id")[of2_cols].rename(columns=of2_rename)
            all_1 = all_1.join(of2_lookup, on="cluster_id")
        else:
            all_1["grid_score_of2"] = pd.NA
            all_1["spatial_information_score_of2"] = pd.NA
            all_1["field_spacing_of2"] = pd.NA
            all_1["orientation_of2"] = pd.NA

        all_1["grid_score_best"] = all_1[["grid_score_of1", "grid_score_of2"]].max(axis=1)
        all_1["spatial_information_score_best"] = all_1[
            ["spatial_information_score_of1", "spatial_information_score_of2"]
        ].max(axis=1)

    # --- Combined scheme: select rows from all_1 and annotate classification session ---
    if len(all_1) > 0:
        gcs_comb = all_1[all_1["cluster_id"].isin(combined_gc_ids)].copy().reset_index(drop=True)
        ngs_comb = all_1[all_1["cluster_id"].isin(combined_ngs_ids)].copy().reset_index(drop=True)

        # 'classified_by': both/OF1/OF2 depending on which sessions qualify the cell
        gcs_comb["classified_by"] = gcs_comb["cluster_id"].apply(
            lambda cid: (
                "both" if (cid in gc1_ids and cid in gc2_ids) else ("OF1" if cid in gc1_ids else "OF2")
            )
        )
        ngs_comb["classified_by"] = ngs_comb["cluster_id"].apply(
            lambda cid: (
                "both" if (cid in ngs1_ids and cid in ngs2_ids) else ("OF1" if cid in ngs1_ids else "OF2")
            )
        )
    else:
        gcs_comb = pd.DataFrame()
        ngs_comb = pd.DataFrame()

    return gcs_comb, ngs_comb, all_1


def cell_classification_of1(
    mouse,
    day,
    percentile_threshold=95,
    source_path=None,
    disqualifying_brain_areas_for_grid_cells=disqualifying_brain_areas_for_grid_cells,
    disqualifying_brain_areas_for_spatial_cells=disqualifying_brain_areas_for_grid_cells,
    use_optimal_travel=True,
    get_extra_info=False,
    verbose=True,
    session="OF1",
):
    if source_path is None:
        source_path = DEFAULT_SOURCE_PATH
    _, _, _, _, _, clusters_VR = compute_vr_tcs(mouse, day, source_path=source_path)
    last_ephys_time_bin = clusters_VR[clusters_VR.index[0]].count(bin_size=time_bs, time_units="ms").index[-1]

    brain_locations = pd.read_csv(BRAIN_LOCATIONS_CSV)
    of1_folder = file_path(
        "encoding_session_folder", source_path=source_path, mouse=mouse, day=day, session=session
    )
    shifted_grid_path = of1_folder + file_path("encoding_shifted_grid_score")
    shifted_grid_path = of1_folder + file_path("encoding_shifted_grid_score_manual_smooth")

    spatial_path = of1_folder + file_path("encoding_shifted_spatial_information")
    spatial_path = of1_folder + file_path("encoding_shifted_spatial_information_manual_smooth")

    speed_path = of1_folder + file_path("encoding_shifted_speed_correlation")
    theta_path = of1_folder + file_path("encoding_theta_index")

    head_direction_path = of1_folder + file_path("encoding_shifted_hd_information")

    clusters_OF1 = nap.load_file(
        of1_folder + file_path("encoding_of_clusters", mouse=mouse, day=day, session=session)
    )
    beh_OF1 = nap.load_file(
        of1_folder + file_path("encoding_of_behaviour", mouse=mouse, day=day, session=session)
    )

    if os.path.exists(shifted_grid_path):
        shifted_grid_scores_of1 = pd.read_parquet(shifted_grid_path)
    else:
        shifted_grid_scores_of1 = pd.read_parquet(of1_folder + file_path("encoding_shifted_grid_score"))

    if os.path.exists(spatial_path):
        spatial_information_score_of1 = pd.read_parquet(spatial_path)
    else:
        spatial_information_score_of1 = pd.read_parquet(
            of1_folder + file_path("encoding_shifted_spatial_information")
        )

    if os.path.exists(head_direction_path):
        head_direction_of1 = pd.read_parquet(head_direction_path)
    else:
        head_direction_of1 = pd.read_parquet(of1_folder + file_path("encoding_shifted_hd_mean_vector_length"))
        head_direction_of1["hd_information"] = head_direction_of1["mean_vector_length"]

    shifted_speed_score_of1 = pd.read_parquet(speed_path)
    theta_index_of1 = pd.read_parquet(theta_path)

    cluster_ids_values = shifted_grid_scores_of1.query("travel == 0").cluster_id

    non_grid_cells = pd.DataFrame(columns=shifted_grid_scores_of1.columns)
    grid_cells = pd.DataFrame(columns=shifted_grid_scores_of1.columns)
    non_spatial_cells = pd.DataFrame(columns=shifted_grid_scores_of1.columns)
    speed_cells = pd.DataFrame(columns=shifted_grid_scores_of1.columns)
    cells = pd.DataFrame(columns=shifted_grid_scores_of1.columns)

    # estimate optimal travel using spatial information of all retrohippocampal cells
    travel = np.arange(-50, 50, 2)
    travel_at_max = []
    for id in cluster_ids_values:
        id_scores = np.array(
            spatial_information_score_of1[spatial_information_score_of1.cluster_id == id].spatial_information
        )
        id_travels = np.array(
            spatial_information_score_of1[spatial_information_score_of1.cluster_id == id].travel
        )

        brain_region = brain_locations[
            (brain_locations["mouse"] == mouse)
            & (brain_locations["day"] == day)
            & (brain_locations["cluster_id"] == id)
        ]["brain_region"].iloc[0]
        if "ENT" in brain_region or "PAR" in brain_region or "PRE" in brain_region:
            travel_at_max.append(id_travels[np.nanargmax(id_scores)])

    if len(travel_at_max) > 3:
        kde = gaussian_kde(travel_at_max, bw_method=0.3)  # Adjust bw_method for smoothing
        x = np.linspace(-50, 50, 1000)
        kde_values = kde(x)
        optimal_travel = x[np.argmax(kde_values)]
        if verbose:
            print(
                f"optimal travel lag is {optimal_travel} cm based on kde of travel at max spatial information"
            )
        # don't allow optimal_travel to be less than -30
        if optimal_travel < -30:
            optimal_travel = 0
    else:
        optimal_travel = 0

    if use_optimal_travel:
        if verbose:
            print(f"using travel lag of {optimal_travel} cm")
    else:
        if verbose:
            print(f"using travel lag of 0 cm")
        optimal_travel = 0

    # now loop through the clusters and classify them
    for index in cluster_ids_values:
        brain_region = brain_locations[
            (brain_locations["mouse"] == mouse)
            & (brain_locations["day"] == day)
            & (brain_locations["cluster_id"] == index)
        ]["brain_region"].iloc[0]
        SC_x = brain_locations[
            (brain_locations["mouse"] == mouse)
            & (brain_locations["day"] == day)
            & (brain_locations["cluster_id"] == index)
        ]["coord_SCs_x"].iloc[0]
        SC_y = brain_locations[
            (brain_locations["mouse"] == mouse)
            & (brain_locations["day"] == day)
            & (brain_locations["cluster_id"] == index)
        ]["coord_SCs_y"].iloc[0]
        SC_z = brain_locations[
            (brain_locations["mouse"] == mouse)
            & (brain_locations["day"] == day)
            & (brain_locations["cluster_id"] == index)
        ]["coord_SCs_z"].iloc[0]
        probe_x = brain_locations[
            (brain_locations["mouse"] == mouse)
            & (brain_locations["day"] == day)
            & (brain_locations["cluster_id"] == index)
        ]["unit_location_x"].iloc[0]
        probe_y = brain_locations[
            (brain_locations["mouse"] == mouse)
            & (brain_locations["day"] == day)
            & (brain_locations["cluster_id"] == index)
        ]["unit_location_y"].iloc[0]
        theta_index = theta_index_of1[theta_index_of1.cluster_id == index]["theta_index"].iloc[0]

        if brain_region not in disqualifying_brain_areas_for_grid_cells:
            if verbose:
                print(f"brain region {brain_region} qualifies for spatial cells")

            cluster_spatial_information_of1 = spatial_information_score_of1[
                spatial_information_score_of1.cluster_id == index
            ]
            cluster_shifted_grid_scores_of1 = shifted_grid_scores_of1[
                shifted_grid_scores_of1.cluster_id == index
            ]
            cluster_speed_correlation_of1 = shifted_speed_score_of1[
                shifted_speed_score_of1.cluster_id == index
            ]
            cluster_optimal_lag = cluster_spatial_information_of1.travel.values[
                np.nanargmax(cluster_spatial_information_of1.spatial_information)
            ]
            cluster_optimal_lag_grid_score = cluster_shifted_grid_scores_of1.travel.values[
                np.nanargmax(cluster_shifted_grid_scores_of1.grid_score)
            ]

            grid_scores = np.array(
                cluster_shifted_grid_scores_of1[
                    cluster_shifted_grid_scores_of1.cluster_id == index
                ].grid_score
            ).tolist()
            id_scores = np.array(
                spatial_information_score_of1[
                    spatial_information_score_of1.cluster_id == index
                ].spatial_information
            ).tolist()
            hd_scores = np.array(
                head_direction_of1[head_direction_of1.cluster_id == index].hd_information
            ).tolist()
            speed_scores = np.array(
                shifted_speed_score_of1[shifted_speed_score_of1.cluster_id == index].speed_correlation
            ).tolist()
            id_travels = np.array(
                spatial_information_score_of1[spatial_information_score_of1.cluster_id == index].travel
            ).tolist()

            grid_shuffle_scores = np.array(
                cluster_shifted_grid_scores_of1[
                    cluster_shifted_grid_scores_of1.travel == 0
                ].null_grid_score.iloc[0]
            ).tolist()
            spatial_info_shuffle_scores = np.array(
                cluster_spatial_information_of1[
                    cluster_spatial_information_of1.travel == 0
                ].null_spatial_information.iloc[0]
            ).tolist()

            percentile99_grid_score_of1 = np.nanpercentile(grid_shuffle_scores, percentile_threshold)
            percentile99_spatial_information_of1 = np.nanpercentile(
                spatial_info_shuffle_scores, percentile_threshold
            )

            # percentile99_speed_information_of1_pos = np.nanpercentile(cluster_speed_correlation_of1[cluster_speed_correlation_of1.travel == 0].null_speed_correlation.iloc[0], percentile_threshold)
            # percentile99_speed_information_of1_neg = np.nanpercentile(cluster_speed_correlation_of1[cluster_speed_correlation_of1.travel == 0].null_speed_correlation.iloc[0], 100-percentile_threshold)

            max_grid_score_of1 = cluster_shifted_grid_scores_of1[
                cluster_shifted_grid_scores_of1["travel"] == np.round(optimal_travel)
            ]["grid_score"].iloc[0]
            zero_lag_grid_score_of1 = cluster_shifted_grid_scores_of1[
                cluster_shifted_grid_scores_of1["travel"] == 0
            ]["grid_score"].iloc[0]
            spatial_info = cluster_spatial_information_of1[
                cluster_spatial_information_of1["travel"] == np.round(optimal_travel)
            ]["spatial_information"].iloc[0]
            spatial_info_no_lag = cluster_spatial_information_of1[
                cluster_spatial_information_of1["travel"] == 0
            ]["spatial_information"].iloc[0]

            speed_correlation = cluster_speed_correlation_of1[cluster_speed_correlation_of1["travel"] == 0][
                "speed_correlation"
            ].iloc[0]
            head_direction_score = head_direction_of1[
                (head_direction_of1.cluster_id == index) & (head_direction_of1["travel"] == 0)
            ]["hd_information"].iloc[0]

            cell = cluster_shifted_grid_scores_of1[
                cluster_shifted_grid_scores_of1["travel"] == np.round(optimal_travel)
            ]

            if len(cell) == 0:
                if verbose:
                    print(f"cell is empty for cluster id {index}")
                    print(f"max_grid_score_of1 is {max_grid_score_of1}")

            cell = cell.reset_index(drop=True)  # reset index to avoid issues with concatenation
            cell["mouse"] = mouse
            cell["day"] = day
            cell["brain_region"] = brain_region
            cell["session_travel_lag"] = optimal_travel
            cell["optimal_travel_lag"] = cluster_optimal_lag
            cell["optimal_travel_lag_grid_score"] = cluster_optimal_lag_grid_score
            cell["session_travel_lag_grid_score"] = max_grid_score_of1
            cell["zero_lag_grid_score"] = zero_lag_grid_score_of1
            cell["spatial_information_score"] = spatial_info
            cell["spatial_information_score_no_lag"] = spatial_info_no_lag
            cell["SC_x"] = SC_x
            cell["SC_y"] = SC_y
            cell["SC_z"] = SC_z
            cell["probe_x"] = probe_x
            cell["probe_y"] = probe_y
            cell["theta_index"] = theta_index
            cell["head_direction_score"] = head_direction_score
            cell["speed_score"] = speed_correlation
            cell["firing_rate"] = clusters_VR.firing_rate[index]

            cell["firing_rate_OF1"] = clusters_OF1.rate[index]
            cell["firing_rate_VR"] = clusters_VR.rate[index]

            # print a warning if the firing rates are very different, by a factor of 10 at least
            if (cell["firing_rate_VR"].iloc[0] > 10 * cell["firing_rate_OF1"].iloc[0]) or (
                cell["firing_rate_OF1"].iloc[0] > 10 * cell["firing_rate_VR"].iloc[0]
            ):
                # print(f'warning: firing rates are very different for cluster id {index}, VR: {cell["firing_rate_VR"].iloc[0]}, OF1: {cell["firing_rate_OF1"].iloc[0]}')
                disgard = True
            else:
                # print(f'firing rates are similar for cluster id {index}, VR: {cell["firing_rate_VR"].iloc[0]}, OF1: {cell["firing_rate_OF1"].iloc[0]}')
                disgard = False

            if get_extra_info:
                cell["grid_travel_scores"] = None
                cell = cell.astype({"grid_travel_scores": "object"})

                cell["grid_shuffles_scores"] = None
                cell = cell.astype({"grid_shuffles_scores": "object"})

                cell["head_direction_travel_scores"] = None
                cell = cell.astype({"head_direction_travel_scores": "object"})

                cell["spatial_information_shuffles_scores"] = None
                cell = cell.astype({"spatial_information_shuffles_scores": "object"})

                cell["speed_travel_scores"] = None
                cell = cell.astype({"speed_travel_scores": "object"})

                cell["spatial_information_travel_scores"] = None
                cell = cell.astype({"spatial_information_travel_scores": "object"})

                cell["spatial_information_travel"] = None
                cell = cell.astype({"spatial_information_travel": "object"})

                cell.at[0, "grid_travel_scores"] = grid_scores
                cell.at[0, "grid_shuffles_scores"] = grid_shuffle_scores
                cell.at[0, "head_direction_travel_scores"] = hd_scores
                cell.at[0, "spatial_information_shuffles_scores"] = spatial_info_shuffle_scores
                cell.at[0, "spatial_information_travel_scores"] = id_scores
                cell.at[0, "speed_travel_scores"] = speed_scores
                cell.at[0, "spatial_information_travel"] = id_travels

            if (
                (max_grid_score_of1 > percentile99_grid_score_of1)
                and (spatial_info > percentile99_spatial_information_of1)
                and (not disgard)
            ):
                grid_cells = pd.concat([grid_cells, cell], ignore_index=True)
            elif (
                (spatial_info > percentile99_spatial_information_of1)
                and (brain_region not in disqualifying_brain_areas_for_spatial_cells)
                and (not disgard)
            ):
                non_grid_cells = pd.concat([non_grid_cells, cell], ignore_index=True)
            # elif (speed_correlation > percentile99_speed_information_of1_pos) or (speed_correlation < percentile99_speed_information_of1_neg):
            #    speed_cells = pd.concat([speed_cells, cell], ignore_index=True)
            elif not disgard:
                non_spatial_cells = pd.concat([non_spatial_cells, cell], ignore_index=True)

            if not disgard:
                cells = pd.concat([cells, cell], ignore_index=True)
        else:
            if verbose:
                print(f"brain region {brain_region} is disqualifying for spatial cells")

    all_cells = cells.copy()
    non_grid_and_non_spatial_cells = pd.concat([non_grid_cells, non_spatial_cells], ignore_index=True)

    if verbose:
        print(f"there are {len(non_grid_and_non_spatial_cells)} non_grid and non_spatial_cells")
        print(f"there are {len(grid_cells)} grid_cells")
        print(f"there are {len(non_grid_cells)} non grid spatial cells")
        print(f"there are {len(non_spatial_cells)} non spatial cells")
        print(f"there are {len(speed_cells)} speed cells")
        print(f"there are {len(all_cells)} cells")
        if len(non_grid_cells) > 0:
            print(
                f"for the non-grid spatial cells the unique locations are {np.unique(non_grid_cells.brain_region)}"
            )
        if len(grid_cells) > 0:
            print(f"for the grid cells the unique locations are {np.unique(grid_cells.brain_region)}")

    return (
        grid_cells,
        non_grid_cells,
        non_spatial_cells,
        speed_cells,
        non_grid_and_non_spatial_cells,
        all_cells,
    )
