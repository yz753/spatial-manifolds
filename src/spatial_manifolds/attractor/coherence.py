"""Reusable attractor coherence methods; study execution lives in scripts/."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import numpy as np
from scipy.ndimage import gaussian_filter  # noqa: E402
from spatial_manifolds.manifold.toroidal import spectral_analysis  # noqa: E402

PS = _configured_file('population_state', root=_paths.DATA_ROOT)
from spatial_manifolds.data.session import NBIN, TL, clip_trials, vr_paths
import pynapple as nap

TIME_BS = 100  # ms, the bin the attractor state is read in
SIGMA = float(os.environ.get("SIGMA", 2.5))  # bins; the toroidal
MIN_GRID = 8  # cells needed in the module
MOVE = 3.0  # cm/s, the task's own stop criterion


def session_maps(mo, dy, ids):
    """Unrolled position maps and 100 ms rate vectors, built as the toroidal
    figures build them: smoothed, z-scored, clipped to the ephys window."""
    bp, cp = vr_paths(mo, dy)  # noqa: F821
    beh = nap.load_file(bp)  # noqa: F821
    clusters = nap.load_file(cp)  # noqa: F821
    ta = beh["trials"].as_dataframe()
    _, orig = clip_trials(ta, clusters)  # noqa: F821
    keep = np.isin(ta.number.values.astype(int), orig)
    have = [c for c in ids if c in set(int(x) for x in clusters.index)]
    if len(have) < MIN_GRID:
        return None
    tns = beh["trial_number"]
    t0 = float(np.asarray(tns.values)[0])
    dt = beh["travel"] - (t0 - 1) * TL  # noqa: F821
    nb = len(ta) * NBIN  # noqa: F821
    moving = beh["S"].threshold(MOVE, method="above").time_support
    # the busiest cell, not the first: the first may have no spikes at all
    busiest = clusters.index[int(np.nanargmax(clusters.firing_rate))]
    last = float(clusters[busiest].count(bin_size=TIME_BS, time_units="ms").index[-1])
    ep = nap.IntervalSet(start=0, end=last, time_units="s")  # noqa: F821
    spd = beh["S"].bin_average(bin_size=TIME_BS, time_units="ms", ep=ep)
    trav = beh["travel"].bin_average(bin_size=TIME_BS, time_units="ms", ep=ep) - (t0 - 1) * TL  # noqa: F821
    tnum = np.asarray(trav.values) // TL + t0  # noqa: F821
    pos, tim = {}, {}

    def z(v):
        """z-score, or None if the cell has no variance to score."""
        v = np.nan_to_num(np.asarray(v)).astype(float)
        sd = v.std()
        return None if not np.isfinite(sd) or sd < 1e-9 else (v - v.mean()) / sd

    for c in have:
        tc = nap.compute_1d_tuning_curves(  # noqa: F821
            nap.TsGroup([clusters[c]]),
            dt,
            nb_bins=nb,  # noqa: F821
            minmax=[0, len(ta) * TL],
            ep=moving,
        )[0]  # noqa: F821
        ct = clusters[c].count(bin_size=TIME_BS, time_units="ms", ep=ep)
        # only the trials inside the ephys window: the rest are empty, and
        # a block of zeros puts spectral content where there is no recording
        tc = np.asarray(tc).reshape(len(ta), NBIN)[keep].ravel()  # noqa
        a = z(gaussian_filter(np.nan_to_num(tc).astype(float), sigma=SIGMA))
        b = z(gaussian_filter(np.nan_to_num(np.asarray(ct)).astype(float), sigma=SIGMA))
        if a is None or b is None:  # silent cell: nothing to project
            continue
        pos[c], tim[c] = a, b
    have = [c for c in have if c in pos]
    if len(have) < MIN_GRID:
        return None
    return dict(
        pos=pos,
        tim=tim,
        have=have,
        orig=orig,
        ntrial=len(ta),
        tnum=tnum,
        spd=np.asarray(spd.values),
        trackpos=np.asarray(trav.values) % TL,
    )  # noqa: F821


def torus_offsets(pos, cells):
    """Each cell's phase offset on the module's two torus axes.

    spectral_analysis() averages each axis over the windows whose phase
    pattern agrees with some other window, and returns nothing for an axis
    where no window passes that test. Three axes are returned but only two are
    independent -- the third is the beat of the other two -- so the two whose
    phases are most consistent across windows are kept, as Gardner et al. do.
    Both tests run on the whole session, so neither can favour either state.
    """
    tcs = {i: pos[c].reshape(-1, NBIN) for i, c in enumerate(cells)}  # noqa
    out = spectral_analysis(tcs, TL, TL / NBIN)  # noqa: F821
    phi_mod, idx_mod, cons = out[1], out[2], out[7]
    if not idx_mod:
        return None, None
    j = int(np.argmax([len(i) for i in idx_mod]))
    if len(idx_mod[j]) < MIN_GRID:
        return None, None
    phi = np.stack(phi_mod[j])
    ok = np.isfinite(phi).all(1)
    phi, c = phi[ok], np.asarray(cons[j])[ok]
    if not len(phi):
        return None, None
    # all the resolved axes are returned as well: the trajectory display in
    # the figure needs the two that advance along the track, which need not
    # be the two best resolved -- one lattice axis can lie nearly
    # perpendicular to the track and then barely moves.
    return (phi[np.argsort(-c)[:2]], [cells[i] for i in idx_mod[j]], phi)


def bump_pv(R, phi):
    """How concentrated the population is on the torus, moment by moment.

    The projection of the population onto a single bump at phase theta, at its
    best theta, divided by the population's own norm. One if every cell fires
    in register with one bump, zero if the pattern bears no relation to the
    lattice.
    """
    z = np.abs(np.exp(1j * phi) @ R)
    return z / (np.sqrt(len(phi) / 2.0) * np.linalg.norm(R, axis=0) + 1e-9)


def speed_matched(x, spd, a, n, rng, nbin=10, ndraw=40):
    """The same contrast with the two states' running speeds equated.

    Firing rates climb with speed and the mouse runs differently in the two
    states, so the samples are sorted into speed bins and the same number
    drawn from each state in every bin. The population vector is already
    normalised by the population's own norm, so a uniform change in rate
    cancels, but this removes any residual.
    """
    edge = np.quantile(spd[a | n], np.linspace(0, 1, nbin + 1))
    edge[0], edge[-1] = -np.inf, np.inf
    b = np.digitize(spd, edge[1:-1])
    out = []
    for _ in range(ndraw):
        ia, iN = [], []
        for k in range(nbin):
            ka = np.where(a & (b == k))[0]
            kn = np.where(n & (b == k))[0]
            take = min(len(ka), len(kn))
            if take:
                ia.append(rng.choice(ka, take, replace=False))
                iN.append(rng.choice(kn, take, replace=False))
        if not ia:
            return np.nan, np.nan
        out.append([x[np.concatenate(ia)].mean(), x[np.concatenate(iN)].mean()])
    return tuple(float(v) for v in np.mean(out, 0))


def bump_speed(R, Ppos, phi_all, st, a, n, spd, rng, nperm=20, ndraw=20):
    """The bump's own speed against the animal's, moment to moment, by state.

    The two lattice axes that advance along the track are used (as the
    example panel does): on a linear track the third barely moves. Each axis's
    phase in time comes from projecting the 100 ms rates onto the cells'
    offsets; its change per bin, wrapped, is converted to cm/s with that axis's
    phase advance per cm in the position domain (median over anchored trials,
    sign included), and the two are averaged. Then, in each state, over pairs
    of consecutive running bins: Pearson r with the animal's speed (the same
    as r between the two z-scored speeds), the slope (bump cm per cm run, which
    a narrower speed range does not bias), r on samples with the two states'
    speed distributions matched, and r for the phase shuffle, which keeps every
    rate and destroys the lattice, so the part of r that firing rate alone
    would give is removed.
    """
    psi_pos = np.stack([np.angle(np.exp(1j * q) @ Ppos) for q in phi_all])
    psi_pos = psi_pos.reshape(len(phi_all), -1, NBIN)  # noqa: F821
    adv = [abs(np.median([np.unwrap(r)[-1] - np.unwrap(r)[0] for r in w])) for w in psi_pos]
    kk = list(np.argsort(adv)[::-1][:2])
    sa = np.zeros(psi_pos.shape[1], bool)
    sa[: min(len(st), len(sa))] = st[: len(sa)]
    dpdx = np.array([np.median(np.diff(np.unwrap(psi_pos[k][sa], axis=1), axis=1)) / (TL / NBIN) for k in kk])  # noqa: F821
    if np.any(np.abs(dpdx) < 1e-6):
        return None

    def speed_of(ph):
        psi = np.stack([np.angle(np.exp(1j * q) @ R) for q in ph])
        d = (np.diff(psi, axis=1) + np.pi) % (2 * np.pi) - np.pi
        return (d / dpdx[:, None]).mean(0) / (TIME_BS / 1000.0)

    v = spd[1:]
    ma, mn = a[1:] & a[:-1], n[1:] & n[:-1]
    bs = speed_of(phi_all[kk])
    r = lambda m, b: float(np.corrcoef(b[m], v[m])[0, 1])
    out = dict(
        r_a=r(ma, bs),
        r_n=r(mn, bs),
        slope_a=float(np.polyfit(v[ma], bs[ma], 1)[0]),
        slope_n=float(np.polyfit(v[mn], bs[mn], 1)[0]),
        spd_sd_a=float(v[ma].std()),
        spd_sd_n=float(v[mn].std()),
    )
    nul = []
    for _ in range(nperm):
        b0 = speed_of(np.stack([rng.permutation(p) for p in phi_all[kk]]))
        nul.append((r(ma, b0), r(mn, b0)))
    out["rnull_a"], out["rnull_n"] = (float(x) for x in np.mean(nul, 0))
    # speeds matched between states: equal draws per speed decile
    edge = np.quantile(v[ma | mn], np.linspace(0, 1, 11))
    edge[0], edge[-1] = -np.inf, np.inf
    kb = np.digitize(v, edge[1:-1])
    rr = []
    for _ in range(ndraw):
        ia, iN = [], []
        for k in range(10):
            xa, xn = np.where(ma & (kb == k))[0], np.where(mn & (kb == k))[0]
            take = min(len(xa), len(xn))
            if take:
                ia.append(rng.choice(xa, take, replace=False))
                iN.append(rng.choice(xn, take, replace=False))
        ia, iN = np.concatenate(ia), np.concatenate(iN)
        rr.append((np.corrcoef(bs[ia], v[ia])[0, 1], np.corrcoef(bs[iN], v[iN])[0, 1]))
    out["rm_a"], out["rm_n"] = (float(x) for x in np.mean(rr, 0))
    return out
