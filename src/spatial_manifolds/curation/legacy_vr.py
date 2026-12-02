"""Original VR ramp and speed classification from per-session tuning tables."""

import numpy as np
import pandas as pd
from spatial_manifolds.common.config import file_path
from spatial_manifolds.common.paths import configured

DEFAULT_SOURCE_PATH = str(configured("nwb")) + "/"


def cell_classification_vr(mouse, day, percentile_threshold=99, source_path=None):
    if source_path is None:
        source_path = DEFAULT_SOURCE_PATH
    session = "VR"
    vr_folder = file_path(
        "encoding_session_folder", source_path=source_path, mouse=mouse, day=day, session=session
    )
    ramp_path = vr_folder + file_path("legacy_vr_ramps")
    speed_path = vr_folder + file_path("legacy_vr_speed")
    spatial_path = vr_folder + file_path("legacy_vr_information")

    ramp_table = pd.read_parquet(ramp_path)
    speed_table = pd.read_parquet(speed_path)
    spatial_table = pd.read_parquet(spatial_path)

    ramp_classes = [("+", "+"), ("+", "-"), ("+", "/"), ("-", "+"), ("-", "-"), ("-", "/")]

    ramp_cells = pd.DataFrame()
    for class_idx, ramp_class in enumerate(ramp_classes):
        subset_ids1 = ramp_table[
            (ramp_table["trials"] == "b+nb") & (ramp_table["outbound_sign"] == ramp_class[0])
        ]["cluster_id"].values
        subset_ids2 = ramp_table[
            (ramp_table["trials"] == "b+nb") & (ramp_table["homebound_sign"] == ramp_class[1])
        ]["cluster_id"].values
        subset_ids = np.intersect1d(subset_ids1, subset_ids2)

        tmp = pd.DataFrame()
        tmp["cluster_id"] = subset_ids
        tmp["ramp_class"] = np.repeat("".join(ramp_class), len(subset_ids))
        speed_mod = []
        for id in subset_ids:
            speed_mod.append(
                speed_table[
                    (speed_table["cluster_id"] == id)
                    & (speed_table["trials"] == "b+nb")
                    & (speed_table["context"] == "rz1")
                ]["sig"].iloc[0]
            )
        tmp["speed_modulated"] = speed_mod
        ramp_cells = pd.concat([ramp_cells, tmp])

    non_spatial_cells = spatial_table.query("sig == False")

    ramp_and_speed_cells = ramp_cells[ramp_cells["speed_modulated"] == True]

    if len(non_spatial_cells) < 1:
        non_spatial_cells = pd.DataFrame(columns=spatial_table.columns)
    if len(ramp_cells) < 1:
        ramp_cells = pd.DataFrame(columns=speed_table.columns)
    if len(non_spatial_cells) < 1:
        ramp_and_speed_cells = pd.DataFrame(columns=speed_table.columns)

    return ramp_cells, ramp_and_speed_cells, non_spatial_cells
