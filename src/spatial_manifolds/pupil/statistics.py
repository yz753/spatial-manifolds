"""State-pure transition selection extracted from the original pupil analysis."""

import numpy as np


def transition_indices(state, into, window=4):
    """First trial of each new state whose flanking windows are state-pure."""
    state = np.asarray(state)
    if window < 1 or state.ndim != 1:
        raise ValueError("Require a one-dimensional state sequence and a positive window")
    out = []
    for i in range(window, len(state) - window + 1):
        if state[i] != into or state[i - 1] == into:
            continue
        if (state[i - window : i] == into).any() or (state[i : i + window] != into).any():
            continue
        out.append(i)
    return out
