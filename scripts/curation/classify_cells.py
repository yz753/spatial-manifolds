"""Compute v2 classification by session batches, then collect complete summaries."""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from spatial_manifolds.curation.classification import (
    available_sessions,
    session_files,
    compute_session,
    _null_paths,
    classify,
    SESSIONS,
    N_SHUFFLES,
    ANATOMY_COLS,
    CURATION_LABELS,
    MIN_SPIKES_CLASSIFY,
    OUT_CSV,
)


def sessions():
    return [
        (m, d, s)
        for m, d in available_sessions()
        for s in SESSIONS
        if all(os.path.isfile(p) for p in session_files(m, d, s))
    ]


def collect():
    frames = []
    for mouse, day, session in sessions():
        _, summary = _null_paths(mouse, day, session)
        if not Path(summary).is_file():
            raise FileNotFoundError(f"Missing classification worker output: {summary}")
        table = pd.read_parquet(summary)
        if table.empty or (table.n_shuffles < N_SHUFFLES).any():
            raise ValueError(f"Incomplete classification output: {summary}")
        frames.append(table)
    if not frames:
        raise ValueError("No session summaries to collect.")
    scores_long = pd.concat(frames, ignore_index=True)
    scores_long["cell_class"] = classify(scores_long)

    wide = scores_long.pivot_table(
        index=["mouse", "day", "cluster_id"],
        columns="session",
        values=[
            "cell_class",
            "grid_score",
            "spatial_information",
            "border_score",
            "hd_mean_vector_length",
            "peak_rate",
            "mean_rate",
        ],
        aggfunc="first",
    )
    wide.columns = [f"{a}_{b.lower()}" for a, b in wide.columns]
    wide = wide.reset_index()

    # Anatomy is a property of the cluster, not of the session, so it is joined on once
    # rather than pivoted into _of1/_of2 pairs. From the clusters .npz metadata shipped
    # with clark2025 -- no external brain-locations table needed.
    _anat_present = [c for c in ANATOMY_COLS if c in scores_long.columns]
    if _anat_present:
        anat = (
            scores_long.sort_values("session")
            .groupby(["mouse", "day", "cluster_id"])[_anat_present]
            .first()
            .reset_index()
        )
        wide = wide.merge(anat, on=["mouse", "day", "cluster_id"], how="left")
        _miss = int(wide["brain_region"].isna().sum()) if "brain_region" in wide else len(wide)
        print(f"anatomy joined for {len(wide) - _miss}/{len(wide)} cells")
    else:
        print("WARNING: no anatomy columns in the cache -- session summaries need rebuilding")

    # convenience summary across the two sessions
    c1 = wide.get("cell_class_of1")
    c2 = wide.get("cell_class_of2")
    wide["gc_in"] = np.select(
        [(c1 == "GC") & (c2 == "GC"), (c1 == "GC"), (c2 == "GC")], ["both", "OF1", "OF2"], default="neither"
    )

    _n_excl = int((scores_long.cell_class == "EXCL").sum())
    _n_low = int((scores_long.cell_class == "LOW").sum())
    print(
        f"excluded by curation (not {sorted(CURATION_LABELS)}): {_n_excl} cell-sessions "
        f"({100 * _n_excl / max(len(scores_long), 1):.1f}%)"
    )
    print(f"{len(wide)} cells with both-session columns")
    print(
        f"excluded by the {MIN_SPIKES_CLASSIFY}-spike floor: {_n_low} cell-sessions "
        f"({100 * _n_low / max(len(scores_long), 1):.1f}%)\n"
    )
    if c1 is not None and c2 is not None:
        print("OF1 x OF2 classification agreement:")
        print(pd.crosstab(c1, c2, dropna=False).to_string())
        print(f"\ngrid cells: {(wide.gc_in != 'neither').sum()} ({dict(wide.gc_in.value_counts())})")
    wide.to_csv(OUT_CSV + ".tmp", index=False)
    os.replace(OUT_CSV + ".tmp", OUT_CSV)
    print(f"\nwrote {OUT_CSV}")
    print(wide.head().to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", type=int)
    mode.add_argument("--merge", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.merge:
        collect()
        return
    if not 0 <= args.worker < args.workers:
        parser.error("Require 0 <= worker < workers.")
    selected = sessions()[args.worker :: args.workers]
    if not selected:
        raise ValueError("No recording sessions assigned to this worker.")
    for mouse, day, session in selected:
        result = compute_session(mouse, day, session)
        print(f"M{mouse} D{day} {session}: {len(result)} cells", flush=True)


if __name__ == "__main__":
    main()
