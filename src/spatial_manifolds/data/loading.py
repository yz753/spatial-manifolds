
from spatial_manifolds.common.config import file_path as _configured_file

import pynapple as nap
from pathlib import Path

from spatial_manifolds.curation.quality import curate_clusters

def load_session(args) -> tuple[nap.NWBFile, Path, nap.TsGroup]:
    session_path = (
        args.storage
        / f'M{args.mouse}'
        / f'D{args.day:0>2}'
        / args.session_type
    )
    session_file = (
        session_path
        / _configured_file('sub_args_mouse_day_args_day_0_2_ses_args_session_type_beh_nwb', args_mouse=args.mouse, args_day=args.day, args_session_type=args.session_type)
    )
    assert session_file.exists(), f'Could not find {session_file}.'
    if hasattr(args, 'sorter'):
        clusters_file = (
            session_path
            / _configured_file('s_mouse_day_args_day_0_2_ses_args_session_type_srt_args_sorter_clusters_npz', args_mouse=args.mouse, args_day=args.day, args_session_type=args.session_type, args_sorter=args.sorter)
        )
        if clusters_file.exists():
            return (
            nap.load_file(session_file, lazy_loading=False),
            session_path,
            curate_clusters(nap.load_file(clusters_file))
            )
        else:
            return (
            nap.load_file(session_file, lazy_loading=False),
            session_path,
            )
    else:
        return (
            nap.load_file(session_file, lazy_loading=False),
            session_path,
        )
