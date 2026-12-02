"""Original probe-column to shank assignment, including the M21 reversal."""


def reconstruct_shank_id(clusters_df, mouse, colname="unit_location_x"):
    # M21 was implanted in reverse: remap probe_x values so shank 0 is at the
    # left (low x) and shank 3 at the right (high x), matching all other mice.
    # The 8 unique probe_x values and their flipped counterparts:
    _M21_X_REMAP = {
        0.0: 782.0,
        32.0: 750.0,
        250.0: 532.0,
        282.0: 500.0,
        500.0: 282.0,
        532.0: 250.0,
        750.0: 32.0,
        782.0: 0.0,
    }

    if mouse == 21:
        unique_before = sorted(clusters_df[colname].dropna().unique())
        print(f"M21 unique {colname} values (before remap): {unique_before}")
        clusters_df = clusters_df.copy()
        clusters_df[colname] = clusters_df[colname].apply(lambda v: _M21_X_REMAP.get(float(v), v))
        unique_after = sorted(clusters_df[colname].dropna().unique())
        print(f"M21 unique {colname} values (after remap):  {unique_after}")

    shank_ids = []
    for index, cluster in clusters_df.iterrows():
        x_pos = cluster[colname]
        if x_pos <= 150:
            shank_id = 0
        elif x_pos <= 400:
            shank_id = 1
        elif x_pos <= 650:
            shank_id = 2
        else:
            shank_id = 3
        shank_ids.append(shank_id)
    clusters_df["shank_id"] = shank_ids
    return clusters_df
