"""Rate-map helpers retained for the paper; algorithms copied unchanged from upstream."""
import numpy as np
import pynapple as nap

def wrap_list(obj):
    return obj if isinstance(obj, list | tuple) else [obj]

def compute_travel_projected(var_label, var_values, P, travel):
    n = len(P)

    # Compute cumulative distances based on dimensionality
    if P.ndim == 1:
        segment_lengths = np.abs(np.diff(P))
    else:
        deltas = np.diff(P, axis=0)
        segment_lengths = np.linalg.norm(deltas, axis=1)

    cum_distances = np.insert(np.cumsum(segment_lengths), 0, 0)

    projected_vals = []
    valid_times = []
    j = 0
    times = P.times()

    for i in range(n):
        target_distance = cum_distances[i] + travel

        # Advance j until we find the segment that contains the projected distance
        while j < n and cum_distances[j] < target_distance:
            j += 1

        if j >= n:
            break  # Stop if out of bounds

        d1 = cum_distances[j - 1]
        d2 = cum_distances[j]
        t = (target_distance - d1) / (d2 - d1)

        interp_val = var_values[j - 1] + t * (
            var_values[j] - var_values[j - 1]
        )

        projected_vals.append(interp_val)
        valid_times.append(times[i])

    projected_vals = np.array(projected_vals)
    valid_times = np.array(valid_times)

    return nap.TsdFrame(
        t=valid_times, d=projected_vals, columns=wrap_list(var_label)
    )

def _fill_nans_from_neighbors(rm):
    """
    For a 2D rate map rm:
      - If a NaN has any non-NaN neighbor in its 3x3 neighborhood,
        fill it with the nearest (Euclidean) non-NaN neighbor in that neighborhood.
      - If *all* neighbors in 3x3 are NaN, leave it as NaN.

    The neighbor search is done on a fixed reference copy of the map,
    and all fills are written into a separate output array, so that
    newly filled values are not used as neighbors for other NaNs
    in the same pass.
    """
    # Reference copy (never modified) and output copy (where we write fills)
    ref = np.array(rm, copy=True)
    out = np.array(rm, copy=True)

    nan_mask = np.isnan(ref)
    if not nan_mask.any():
        return out

    n_rows, n_cols = ref.shape

    # Loop over all NaN pixels using the original mask on the reference map
    for i, j in np.argwhere(nan_mask):
        # 3x3 neighborhood bounds
        r0 = max(0, i - 1)
        r1 = min(n_rows - 1, i + 1)
        c0 = max(0, j - 1)
        c1 = min(n_cols - 1, j + 1)

        neighborhood = ref[r0:r1+1, c0:c1+1]
        # Coordinates of non-NaN neighbors in the neighborhood (local indices)
        local_coords = np.argwhere(~np.isnan(neighborhood))

        # If there are no valid neighbors, leave this pixel as NaN
        if local_coords.size == 0:
            continue

        # Convert local neighbor coords to global image coords
        global_coords = local_coords + np.array([r0, c0])

        # Distances from (i, j) to each valid neighbor
        dists = np.sqrt(
            (global_coords[:, 0] - i) ** 2 +
            (global_coords[:, 1] - j) ** 2
        )
        nearest_idx = np.argmin(dists)
        vi, vj = global_coords[nearest_idx]

        # Fill NaN in the *output* array with the value of the nearest valid neighbor
        out[i, j] = ref[vi, vj]

    return out

from spatial_manifolds.common.utils import gaussian_filter_nan
