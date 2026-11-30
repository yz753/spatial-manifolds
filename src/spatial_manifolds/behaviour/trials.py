"""Trial identity and recording coverage contracts."""
import numpy as np

def clip_trials_to_window(trials, start, end):
    if not np.isfinite([start, end]).all() or end < start:
        raise ValueError('Invalid recording interval')
    if trials.number.duplicated().any():
        raise ValueError('Original trial identifiers must be unique')
    if (trials.end < trials.start).any():
        raise ValueError('Trial ends before its start')
    out = trials[(trials.start >= start) & (trials.end <= end)].copy().reset_index(drop=True)
    out['orig_number'] = out.number.astype(int)
    out['number'] = np.arange(1, len(out) + 1)
    return out, out.orig_number.to_numpy()

def align_original_trials(trials, original_ids):
    """Select and order source trials explicitly; never join renumbered IDs."""
    ids = np.asarray(original_ids, dtype=int)
    if len(np.unique(ids)) != len(ids) or trials.number.duplicated().any():
        raise ValueError('Duplicate trial identifiers')
    source = trials.set_index('number', drop=False)
    missing = set(ids) - set(source.index)
    if missing:
        raise ValueError(f'Unknown original trial identifiers: {sorted(missing)}')
    out = source.loc[ids].copy().reset_index(drop=True)
    out['orig_number'] = ids
    out['number'] = np.arange(1, len(out) + 1)
    return out
