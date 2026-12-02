"""Reusable attractor phase_alignment methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import numpy as np

PS = _configured_file('population_state', root=_paths.DATA_ROOT)
NPB, TL = 40, 200.0


def bump(R, phi):
    return np.stack([np.angle(np.exp(1j * phi[j]) @ R) for j in range(2)])


def time_phases(R, psi):
    return np.stack([np.angle(R @ np.exp(1j * psi[j])) for j in range(2)])


def agree(x, y, a, n):
    c = np.cos(x - y).mean(0)
    return c[a].mean() if a.any() else np.nan, c[n].mean() if n.any() else np.nan


def pos_pred(R_tr, pb_tr, st_tr, pb_te, st_te):
    """Each cell's mean rate per 5 cm bin and state (training), at test bins."""
    out = np.zeros((R_tr.shape[0], len(pb_te)))
    for s in (True, False):
        M = np.zeros((R_tr.shape[0], NPB))
        for b in range(NPB):
            m = (pb_tr == b) & (st_tr == s)
            M[:, b] = R_tr[:, m].mean(1) if m.any() else 0.0
        k = st_te == s
        out[:, k] = M[:, pb_te[k]]
    return out


def psi_from_pos(psi_tr, pb_tr, st_tr, pb_te, st_te):
    """The module's circular-mean phase per 5 cm bin and state (training)."""
    out = np.zeros((2, len(pb_te)))
    for s in (True, False):
        for b in range(NPB):
            m = (pb_tr == b) & (st_tr == s)
            k = (pb_te == b) & (st_te == s)
            if k.any():
                out[:, k] = np.angle(np.exp(1j * psi_tr[:, m]).mean(1))[:, None] if m.any() else 0.0
    return out
