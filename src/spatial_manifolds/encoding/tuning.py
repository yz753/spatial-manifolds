"""Original tuning curves and cell-local LFP covariates for Eddie assays."""

import numpy as np
import pandas as pd
import pynapple as nap
from scipy import stats
from scipy.ndimage import gaussian_filter
from scipy.stats import zscore
from spatial_manifolds.common.paths import configured
from spatial_manifolds.common.config import file_path
from spatial_manifolds.curation.quality import curate_clusters
from spatial_manifolds.grid.detection import compute_travel_projected, _fill_nans_from_neighbors

DEFAULT_SOURCE_PATH = str(configured("nwb")) + "/"
BRAIN_LOCATIONS_CSV = configured("cluster_anatomy")
bs = 2
tl = vr_tl = 200
mcvr_tl = 230
time_bs = 10


def gaussian_filter_nan(X, sigma, mode="reflect"):
    V = X.copy()
    V[np.isnan(X)] = 0
    VV = gaussian_filter(V, sigma=sigma, mode=mode)

    W = 0 * X.copy() + 1
    W[np.isnan(X)] = 0
    WW = gaussian_filter(W, sigma=sigma, mode=mode)
    Y = VV / WW
    Y[np.isnan(X)] = np.nan
    return Y


def get_theta_trace(
    mouse,
    day,
    cluster_id,
    time_bs=10,
    resample_bs=10,
    session_type="VR",
    source_path=None,
    bs_t=None,
    channel=None,
):
    if source_path is None:
        source_path = DEFAULT_SOURCE_PATH
    if bs_t is None:
        bs_t = time_bs
    # Load behaviour and spike data for this session so we can determine
    # the ephys recording length and build the epoch interval.
    session_folder = file_path(
        "encoding_lfp_session_folder", source_path=source_path, mouse=mouse, day=day, session_type=session_type
    )
    beh_path = session_folder + file_path(
        "encoding_lfp_behaviour", mouse=mouse, day=day, session_type=session_type
    )
    spikes_path = session_folder + file_path(
        "encoding_lfp_clusters", mouse=mouse, day=day, session_type=session_type
    )
    beh = nap.load_file(beh_path)
    clusters = nap.load_file(spikes_path)
    clusters = curate_clusters(clusters)

    last_ephys_time_bin = clusters[clusters.index[0]].count(bin_size=bs_t, time_units="ms").index[-1]
    ep = nap.IntervalSet(start=0, end=last_ephys_time_bin, time_units="s")

    # Load the broadband LFP file for this session.
    # The file contains one trace per electrode channel across the whole probe.
    # Path: {source_path}/LFP/M{mouse}/D{day}/{session_type}/sub-M{mouse}_ses-D{day}_typ-{session_type}_lfp.npz
    theta = nap.load_file(
        file_path(
            "encoding_lfp", mouse=mouse, day=day, session_type=session_type, lfp_root=configured("lfp")
        )
    )

    # Look up which electrode channel is closest to this cell's recording site.
    # channel_id comes from the spike-sorting brain location table and identifies
    # the channel with the largest spike amplitude for this unit, which is used
    # as a proxy for the local LFP at that cell's location.
    channel_arrays = pd.read_csv(BRAIN_LOCATIONS_CSV)
    extrema_channel = channel_arrays[
        (channel_arrays["mouse"] == mouse)
        & (channel_arrays["day"] == day)
        & (channel_arrays["cluster_id"] == cluster_id)
    ]["channel_id"].values[0]

    # Allow overriding the channel if a specific electrode is preferred.
    if channel is not None:
        theta_trace = theta[channel]
    else:
        theta_trace = theta[extrema_channel]

    # Bin LFP at bs_t ms resolution, restricted to the ephys epoch.
    binned = theta_trace.bin_average(bin_size=bs_t, time_units="ms", ep=ep)

    # Optionally resample to a different bin size (e.g. load at 50 ms then
    # downsample to time_bs=10 ms) via linear interpolation.
    if resample_bs is not None and resample_bs != bs_t:
        binned_np = np.array(binned)
        if binned_np.size > 1:
            t_orig = np.arange(len(binned_np)) * (bs_t / 1000.0)
            t_new = np.arange(t_orig[0], t_orig[-1] + 1e-9, resample_bs / 1000.0)
            binned_np = np.interp(t_new, t_orig, binned_np)
        binned = binned_np
        bs_t = resample_bs

    return binned


def compute_vr_tcs(
    mouse, day, apply_zscore=True, apply_guassian_filter=True, source_path=None, bs_t=None, vr_type="VR"
):
    if source_path is None:
        source_path = DEFAULT_SOURCE_PATH
    if bs_t is None:
        bs_t = time_bs
    if vr_type == "MCVR":
        tl = mcvr_tl
    else:
        tl = vr_tl

    vr_folder = file_path(
        "encoding_vr_session_folder", source_path=source_path, mouse=mouse, day=day, vr_type=vr_type
    )
    spikes_path = vr_folder + file_path("encoding_vr_clusters", mouse=mouse, day=day, vr_type=vr_type)
    beh_path = vr_folder + file_path("encoding_vr_behaviour", mouse=mouse, day=day, vr_type=vr_type)
    beh = nap.load_file(beh_path)
    clusters = nap.load_file(spikes_path)
    # print(f'there are this many clusters before curation {len(clusters)}')
    clusters = curate_clusters(clusters)

    tns = beh["trial_number"]
    dt = beh["travel"] - ((tns[0] - 1) * tl)
    n_bins = int(int(((np.ceil(np.nanmax(dt)) // tl) + 1) * tl) / bs)
    max_bound = int(((np.ceil(np.nanmax(dt)) // tl) + 1) * tl)
    min_bound = 0
    dt_bins = np.arange(0, max_bound, bs)

    # trick to clip the tc to around the end of the ephys recording
    # take the cell with the highest firing rate, and find the last bin with a spike
    # then work backwards and clip at the end of the last appropriate trials
    tc = nap.compute_1d_tuning_curves(
        nap.TsGroup([clusters[clusters.index[np.nanargmax(clusters.firing_rate)]]]),
        dt,
        nb_bins=n_bins,
        minmax=[min_bound, max_bound],
        ep=beh["moving"],
    )[0]

    tc = gaussian_filter(np.nan_to_num(tc).astype(np.float64), sigma=2.5)
    last_ephys_bin = int(np.nonzero(tc)[0][-1] + (tl / bs) - np.nonzero(tc)[0][-1] % (tl / bs))
    last_ephys_time_bin = clusters[clusters.index[0]].count(bin_size=bs_t, time_units="ms").index[-1]
    # print(f'last_ephys_bin {last_ephys_bin}')
    # print(f'last_ephys_time_bin {last_ephys_time_bin}')

    # time binned variables for later
    ep = nap.IntervalSet(start=0, end=last_ephys_time_bin, time_units="s")
    speed_in_time = beh["S"].bin_average(bin_size=bs_t, time_units="ms", ep=ep)
    dt_in_time = beh["travel"].bin_average(bin_size=bs_t, time_units="ms", ep=ep) - ((tns[0] - 1) * tl)
    pos_in_time = dt_in_time % tl
    trial_number_in_time = (dt_in_time // tl) + tns[0]

    tcs = {}
    tcs_time = {}
    autocorrs = {}
    for cell in clusters.index:
        tc = nap.compute_1d_tuning_curves(
            nap.TsGroup([clusters[cell]]), dt, nb_bins=n_bins, minmax=[min_bound, max_bound], ep=beh["moving"]
        )[0]
        tc = np.array(tc)
        tc = np.nan_to_num(tc).astype(np.float64)
        if apply_guassian_filter:
            tc = gaussian_filter(tc, sigma=2.5)
        if apply_zscore:
            tc = zscore(tc)
        tc = tc[:last_ephys_bin]  # only want bins with ephys data in it
        tcs[cell] = tc

        tc_time = clusters[cell].count(bin_size=bs_t, time_units="ms", ep=ep)
        tc_time = np.array(tc_time)
        tc_time = np.nan_to_num(tc_time).astype(np.float64)
        if apply_guassian_filter:
            tc_time = gaussian_filter(tc_time, sigma=2.5)  #
        if apply_zscore:
            tc_time = zscore(tc_time)
        tcs_time[cell] = tc_time

        lags = np.arange(0, 200, 1)  # were looking at 10 timesteps back and 10 forward
        autocorr = []
        for lag in lags:
            if lag < 0:
                tc_offset = np.roll(tc, lag)
                tc_offset[lag:] = 0
            elif lag > 0:
                tc_offset = np.roll(tc, lag)
                tc_offset[:lag] = 0
            else:
                tc_offset = tc
            corr = stats.pearsonr(tc, tc_offset)[0]
            autocorr.append(corr)
        autocorr = np.array(autocorr)
        autocorrs[cell] = autocorr

    # drop beh trials from after last ephys bin
    beh_trials = beh["trials"]
    beh_trials = beh_trials[: int(last_ephys_bin / (tl / bs))]

    return tcs, tcs_time, autocorrs, last_ephys_bin, beh, clusters


def compute_of_tcs(
    mouse,
    day,
    apply_zscore=True,
    apply_guassian_filter=True,
    fill_nans_from_neighbors=True,
    source_path=None,
    bs_t=None,
    optimal_shift=0,
    session="OF1",
):
    if source_path is None:
        source_path = DEFAULT_SOURCE_PATH
    if bs_t is None:
        bs_t = time_bs

    of1_folder = file_path(
        "encoding_session_folder", source_path=source_path, mouse=mouse, day=day, session=session
    )
    shifted_grid_path = of1_folder + file_path("encoding_shifted_grid_score")
    spatial_path = of1_folder + file_path("encoding_shifted_spatial_information")
    spikes_path = of1_folder + file_path("encoding_of_clusters", mouse=mouse, day=day, session=session)
    beh_path = of1_folder + file_path("encoding_of_behaviour", mouse=mouse, day=day, session=session)
    shifted_grid_scores_of1 = pd.read_parquet(shifted_grid_path)
    spatial_information_score_of1 = pd.read_parquet(spatial_path)
    beh_OF = nap.load_file(beh_path)
    clusters_OF = nap.load_file(spikes_path)
    clusters_OF = curate_clusters(clusters_OF)

    # trick to clip the tc to around the end of the ephys recording
    last_ephys_time_bin = clusters_OF[clusters_OF.index[0]].count(bin_size=bs_t, time_units="ms").index[-1]
    ep = nap.IntervalSet(start=0, end=last_ephys_time_bin, time_units="s")

    tcs = {}
    tcs_time = {}
    for cell in clusters_OF.index:
        # plot for cluster on ax
        position = np.stack([beh_OF["P_x"], beh_OF["P_y"]], axis=1)
        beh_lag = compute_travel_projected(["P_x", "P_y"], position, position, optimal_shift)
        position_lagged = np.stack([beh_lag["P_x"], beh_lag["P_y"]], axis=1)

        tc = nap.compute_2d_tuning_curves(
            nap.TsGroup([clusters_OF[cell]]), position_lagged, nb_bins=(40, 40), ep=ep
        )[0][0]

        if fill_nans_from_neighbors:
            tc = _fill_nans_from_neighbors(tc)
        if apply_guassian_filter:
            tc = gaussian_filter_nan(tc, sigma=(2.5, 2.5))
        if apply_zscore:
            tc = zscore(tc)
        tcs[cell] = tc
        tc_time = clusters_OF[cell].count(bin_size=bs_t, time_units="ms", ep=ep)
        tc_time = np.array(tc_time)
        tc_time = np.nan_to_num(tc_time).astype(np.float64)
        if apply_guassian_filter:
            tc_time = gaussian_filter(tc_time, sigma=2.5)  #
        if apply_zscore:
            tc_time = zscore(tc_time)
        tcs_time[cell] = tc_time

    return tcs, tcs_time, beh_OF, clusters_OF, ep
