"""Original HDBSCAN grouping of grid spacing and orientation."""

import os
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from scipy.spatial import distance
from sklearn.preprocessing import StandardScaler
from spatial_manifolds.common.config import file_path
from spatial_manifolds.common.paths import configured

DEFAULT_SOURCE_PATH = str(configured("nwb")) + "/"


def HDBSCAN_grid_modules(
    gcs,
    all,
    mouse,
    day,
    figpath="",
    min_cluster_size=None,
    cluster_selection_epsilon=None,
    curate_with_vr=True,
    curate_with_brain_region=True,
    source_path=None,
    plot_curate=False,
    verbose=True,
    ax=None,
    show=False,
):
    import hdbscan

    if source_path is None:
        source_path = DEFAULT_SOURCE_PATH

    _min_cluster_size = min_cluster_size if min_cluster_size is not None else 3
    _epsilon = cluster_selection_epsilon if cluster_selection_epsilon is not None else 0.3

    if len(gcs) <= 1:
        return [], [], None

    gcs["field_spacing"] = pd.to_numeric(gcs["field_spacing"], errors="coerce")
    gcs["orientation"] = pd.to_numeric(gcs["orientation"], errors="coerce")
    gcs.dropna(subset=["field_spacing", "orientation"], inplace=True)

    # Extract and preprocess features
    X = gcs[["field_spacing", "orientation"]].copy()

    # Standard scale the 'field_spacing'
    scaler = StandardScaler()
    X["field_spacing_scaled"] = scaler.fit_transform(X[["field_spacing"]])

    # Cyclic encoding for 'orientation' (range 0 to 60)
    X["orientation_sin"] = np.sin(2 * np.pi * X["orientation"] / 60)
    X["orientation_cos"] = np.cos(2 * np.pi * X["orientation"] / 60)

    # Scale sine and cosine components to balance feature influence
    scale_factor = 1 / np.sqrt(2)
    X["orientation_sin_scaled"] = X["orientation_sin"] * scale_factor
    X["orientation_cos_scaled"] = X["orientation_cos"] * scale_factor

    # Prepare the feature matrix
    features = X[["field_spacing_scaled", "orientation_sin_scaled", "orientation_cos_scaled"]]
    original_features = X[["field_spacing", "orientation"]]

    # Perform HDBSCAN clustering
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=_min_cluster_size,
        min_samples=1,
        cluster_selection_epsilon=_epsilon,
        allow_single_cluster=False,
        metric="chebyshev",
    )
    module_labels = clusterer.fit_predict(features)

    # if theres only one label, attempt to make a cluster around 10 from the centroid
    if np.unique(module_labels).size == 1 and np.unique(module_labels)[0] == -1:
        if verbose:
            print("Only one cluster found, attempting to create a new cluster around centroid")
        centroid = original_features.median().values  # use median to avoid outliers
        distances = distance.cdist([centroid], original_features.values, metric="euclidean")[0]
        close_points = np.where(distances < 10)[0]
        if len(close_points) > _min_cluster_size:
            module_labels[close_points] = 0
            if verbose:
                print(
                    f"Created a new cluster with {len(close_points)} points close to centroid at distance < 10"
                )

    # merge labels if centroids are within 10 units (e.g., cm or degrees)
    centroids = original_features.groupby(module_labels).mean().values
    centroids = np.array(centroids)
    # Start with original labels
    merged_labels = module_labels.copy()
    for i, label_i in enumerate(np.unique(module_labels)):
        for j, label_j in enumerate(np.unique(module_labels)):
            if j <= i or label_i == -1 or label_j == -1:
                continue
            if distance.euclidean(centroids[i], centroids[j]) < 10:
                if verbose:
                    print(
                        f"Merging labels {label_i} and {label_j} with distance {distance.euclidean(centroids[i], centroids[j])}"
                    )
                merged_labels[merged_labels == label_j] = label_i
            else:
                if verbose:
                    print(
                        f"Not merging labels {label_i} and {label_j} with distance {distance.euclidean(centroids[i], centroids[j])}"
                    )
    module_labels = merged_labels.copy()

    X["cluster"] = module_labels

    if verbose:
        print(f"Found {len(np.unique(module_labels))} modules with HDBSCAN for mouse {mouse} day {day}")
        print(f"for each module , the number of points is: {np.unique(module_labels, return_counts=True)[1]}")

    # Plot the results — into a provided axis or a new figure
    if ax is None:
        fig = plt.figure(figsize=(4.2, 3))
        ax_plot = fig.gca()
        standalone = True
    else:
        fig = ax.get_figure()
        ax_plot = ax
        standalone = False

    sns.scatterplot(
        data=X,
        x="field_spacing",
        y="orientation",
        hue="cluster",
        palette="tab10",
        s=25,
        legend=False,
        linewidth=0,
        ax=ax_plot,
    )

    # Highlight unassigned points (label -1)
    ax_plot.scatter(
        np.array(X["field_spacing"])[module_labels == -1],
        np.array(X["orientation"])[module_labels == -1],
        s=21,
        color="black",
        label="Unassigned Points",
    )
    ax_plot.scatter(all["field_spacing"], all["orientation"], s=20, color="tab:grey", alpha=0.5, zorder=-1)

    ax_plot.set_ylim(0, 60)
    if standalone:
        ax_plot.set_xlabel("Grid spacing (cm)")
        ax_plot.set_ylabel(r"Grid orientation ($^\circ$)")
        ax_plot.set_title(f"M{mouse}D{day}  ε={_epsilon}")
        plt.tight_layout()
        if figpath:
            os.makedirs(figpath, exist_ok=True)
            fig.savefig(
                os.path.join(figpath, file_path("encoding_grid_modules_pdf", mouse=mouse, day=day)),
                dpi=200,
                bbox_inches="tight",
            )
        if show:
            plt.show()
        else:
            plt.close(fig)

    if np.unique(module_labels).size == 1 and np.unique(module_labels)[0] == -1:
        module_labels[:] = 0  # Assign all points to a single cluster if no clusters were found
        return [], [], fig

    # put cluster ids into modules then rearange from smallest spacing to larger
    grid_module_cluster_ids = []
    grid_module_ids = []
    avg_spacings = []
    for mi, module_label in enumerate(np.unique(module_labels[module_labels != -1])):
        grid_ids = np.array(gcs["cluster_id"])
        cells = gcs[np.isin(gcs["cluster_id"], grid_ids[module_labels == module_label])]
        avg_spacings.append(np.nanmean(cells.field_spacing.values))
        grid_module_cluster_ids.append(cells["cluster_id"].tolist())
        grid_module_ids.append(mi)
        if verbose:
            print(
                f"for module {mi}, there are {len(cells)} cells with average spacing {np.nanmean(cells.field_spacing.values)}"
            )
    grid_module_cluster_ids = [x for _, x in sorted(zip(avg_spacings, grid_module_cluster_ids))]
    grid_module_ids = [x for _, x in sorted(zip(avg_spacings, grid_module_ids))]

    return grid_module_ids, grid_module_cluster_ids, fig
