"""Reusable attractor ring_model methods; study execution lives in scripts/."""


import numpy as np
from scipy.signal import butter, filtfilt, hilbert, welch

DT = 0.0005  # s, 2 kHz
N = 128
TRACK, LAM = 200.0, 55.0
NLAP = 20
TAU_E, TAU_S = 0.005, 0.060  # membrane; slow recurrent synapse holding the bump
TAU_EF = 0.002  # error population: a faster membrane
TAU_G = 0.002  # inhibitory pools
D_SLOW, D_FAST = 0.007, 0.0035  # -> 42 Hz and 86 Hz
A_EE, A_G, DRIVE = 4.0, 2.0, 0.50  # attractor: bump PV 0.66, stable
F_EE, F_G, F_DR = 3.0, 5.0, 0.0  # error ring; F_G from the scan
F_BG, F_NOISE = 0.25, 0.10  # asynchronous background on the error ring
S_THETA = 0.0  # septal theta direct onto the slow pool.
DELAY_LAND = 0.012
F_THETA, THETA_DEPTH = 8.0, 0.35
THETA_PHI_F = 0.0
TAU_PRED = 0.008
G_OPEN = 2.0
NOISE, RMAX = 0.05, 2.0

th = np.arange(N) * 2 * np.pi / N
KF = np.fft.fftfreq(N) * N

dth = (th[:, None] - th[None, :] + np.pi) % (2 * np.pi) - np.pi


def ring(k, amp):
    W = np.exp(k * (np.cos(dth) - 1.0))
    return amp * W / W.sum(1, keepdims=True)


W_EE, W_FF = ring(2.2, A_EE), ring(2.2, F_EE)

relu = lambda x: np.maximum(x, 0.0)


def bump(phase, k=2.2):
    b = np.exp(k * (np.cos(th - phase) - 1.0))
    return b / b.max()


def shift(v, s):
    return relu(np.real(np.fft.ifft(np.fft.fft(v) * np.exp(-2j * np.pi * KF * s / N))))


def run_blocks(seed=0, nblock=33):
    """One session that goes non-anchored, anchored, non-anchored.

    The recordings do not hand us one switch halfway: the population state
    comes in blocks of tens of trials with transitions in both directions, so
    the simulated session is built the same way. Nothing is reset between
    blocks, so the attractor carries straight through each transition.
    """
    global NLAP
    keep = NLAP
    sched = np.r_[np.zeros(nblock), np.full(nblock, G_OPEN), np.zeros(nblock)]
    try:
        NLAP = 3 * nblock
        return run(G_OPEN, seed, schedule=sched), sched
    finally:
        NLAP = keep


def run(gate, seed=0, switch_lap=None, schedule=None):
    rng = np.random.default_rng(seed)
    nstep = int(NLAP * TRACK / 30.0 / DT)
    x, lap = 0.0, 0
    s = bump(0.0)
    r_E = s.copy()
    g_s = 0.0
    r_F = np.zeros(N)
    g_f = 0.0
    pred = np.zeros(N)
    buf_s = [0.0] * int(D_SLOW / DT)
    buf_f = [0.0] * int(D_FAST / DT)
    land = [0.0] * max(1, int(DELAY_LAND / DT))
    rec = {k: [] for k in ("t", "x", "lap", "spd", "phi", "mism", "lfp_s", "lfp_f", "lfp_th", "rE")}
    for i in range(nstep):
        t = i * DT
        spd = (
            30.0
            + 9.0 * np.sin(2 * np.pi * x / TRACK)
            - 11.0 * np.exp(-(((x - 100.0) / 22.0) ** 2))
            + 2.5 * rng.standard_normal()
        )
        spd = max(spd, 3.0)
        x += spd * DT
        if x >= TRACK:  # position resets; the bump does not
            x -= TRACK
            lap += 1
        land.append(2 * np.pi * (x % LAM) / LAM)
        phi_land = land.pop(0)

        # septal theta, multiplicative on the recurrent drive and scaling with
        # speed; added as a current its trough rectifies the bump away
        a_th = THETA_DEPTH * (0.55 + 0.015 * spd)
        th_t = a_th * np.cos(2 * np.pi * F_THETA * t)
        th_f = a_th * np.cos(2 * np.pi * F_THETA * t + THETA_PHI_F)

        pred = pred + DT / TAU_PRED * (-pred + s)
        # theta GATES the transmission of the error rather than driving the
        # error population on its own. Added as an independent current it is
        # still there when the error is zero, so the residual fast gamma in the
        # anchored state is the theta-locked part and theta-fast coupling goes
        # UP when the gate opens -- the opposite of what is measured.
        # the error signal is theta-gated; the background is NOT. When the
        # gate is open the error collapses and the background becomes the
        # larger share of what is left in this band, so theta-fast coupling
        # falls even though nothing about the timing has moved. Without a
        # background the residual is pure theta-gated error and coupling goes
        # UP when the gate opens -- the opposite of the recordings.
        I_F = (
            (1.0 + 1.6 * th_f) * (1.6 * bump(phi_land) - 1.1 * pred)
            - F_G * buf_f[0]
            + F_DR
            + F_BG
            + F_NOISE * rng.standard_normal(N)
        )
        r_F = r_F + DT / TAU_EF * (-r_F + np.clip(I_F, 0, RMAX))
        g_f = g_f + DT / TAU_G * (-g_f + relu((r_F**2).mean()))
        buf_f.append(g_f)
        buf_f.pop(0)

        corr = r_F - r_F.mean()  # zero-mean: moves the bump, adds no drive
        I_E = (
            (1.0 + th_t) * (W_EE @ s) - A_G * buf_s[0] + DRIVE + gate * corr + NOISE * rng.standard_normal(N)
        )
        r_E = r_E + DT / TAU_E * (-r_E + np.clip(I_E, 0, RMAX))
        s = s + DT / TAU_S * (-s + r_E)
        # the medial septum projects onto interneurons directly, so the
        # slow pool's theta modulation need not be inherited through the
        # bump. Inherited, it scales with how well formed the bump is and
        # theta-slow coupling rises when the gate opens; the recordings
        # have it unchanged.
        g_s = g_s + DT / TAU_G * (-g_s + relu((r_E**2).mean() + S_THETA * th_t))
        buf_s.append(g_s)
        buf_s.pop(0)

        sh = spd * DT / LAM * N
        s = shift(s, sh)
        r_E = shift(r_E, sh)

        if schedule is not None:
            gate = float(schedule[min(lap, len(schedule) - 1)])
        elif switch_lap is not None and lap >= switch_lap:
            gate = 0.0
        rec["lfp_s"].append(g_s)
        rec["lfp_f"].append(g_f)
        rec["lfp_th"].append(th_t)
        if i % 4 == 0:
            phi = np.angle((s * np.exp(1j * th)).sum()) % (2 * np.pi)
            rec["t"].append(t)
            rec["x"].append(x)
            rec["lap"].append(lap)
            rec["spd"].append(spd)
            rec["phi"].append(phi)
            rec["mism"].append(abs(np.angle(np.exp(1j * (phi_land - phi)))))
            rec["rE"].append(s.copy())
    return {k: np.asarray(v) for k, v in rec.items()}


def lfp_of(r, w_th=9.0):
    """One field potential: the two inhibitory pools plus the theta drive."""
    z = lambda v: v - v.mean()
    return z(r["lfp_s"]) + z(r["lfp_f"]) + w_th * z(r["lfp_th"])


def band(x, lo, hi, fs=1 / DT, order=3):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def tort_mi(phase, amp, nb=18):
    e = np.linspace(-np.pi, np.pi, nb + 1)
    m = np.array([amp[(phase >= e[i]) & (phase < e[i + 1])].mean() for i in range(nb)])
    p = m / m.sum()
    return float((np.log(nb) + (p * np.log(p + 1e-12)).sum()) / np.log(nb))


def ppc(ph):
    n = len(ph)
    if n < 50:
        return np.nan
    z = np.exp(1j * ph)
    return float((np.abs(z.sum()) ** 2 - n) / (n * (n - 1)))


def ratemap(r, unit, nb=40):
    L = int(r["lap"].max())
    M = np.full((L, nb), np.nan)
    b = ((r["x"] % LAM) / LAM * nb).astype(int) % nb
    for lp in range(L):
        m = r["lap"] == lp
        for k in range(nb):
            v = r["rE"][m][b[m] == k, unit]
            if len(v):
                M[lp, k] = v.mean()
    return M


def population_state(r, nbin=50):
    """The model's own anchoring raster and PC1, built as Figure 1 builds them.

    The simulated ring is passed through the recordings' own classifier --
    trial_cluster_labels on each unit's trial-by-position map, then the first
    principal component of the cell-by-trial label matrix -- so the model's
    population state is produced by the same code, and the same choices, as
    the measured one.
    """
    import sys
    from spatial_manifolds.anchoring.classifier import trial_cluster_labels

    lap = np.asarray(r["lap"])
    pos = np.asarray(r["x"]) % TRACK
    nlap = int(lap.max()) + 1
    b = np.clip((pos / TRACK * nbin).astype(int), 0, nbin - 1)
    rE = r["rE"]
    M = np.full((rE.shape[1], nlap, nbin), np.nan)
    for L in range(nlap):
        m = lap == L
        if not m.any():
            continue
        for k in range(nbin):
            mm = m & (b == k)
            if mm.any():
                M[:, L, k] = rE[mm].mean(0)
    lab = np.stack([trial_cluster_labels(M[i])[0] for i in range(len(M))])
    P = lab[~np.isnan(lab).all(1)]
    frac = np.nanmean(P, axis=0)
    Pc = np.nan_to_num(P - np.nanmean(P, axis=1, keepdims=True))
    U, sv, Vt = np.linalg.svd(Pc, full_matrices=False)
    pc1, load = Vt[0], U[:, 0]
    if np.corrcoef(pc1, np.nan_to_num(frac))[0, 1] < 0:
        pc1, load = -pc1, -load
    return dict(labels=lab, pc1=pc1, pc1_load=load, frac_anch=frac, maps=M)


def lap_spectra(r, nper=2048):
    """One spectrum per lap, so the model can be summarised as Figure 8 is.

    Figure 8E plots two things the recordings allow because they have trials:
    a whitened spectrum with the session mean removed, and each frequency
    z-scored across trials. A single Welch estimate per state supports
    neither. The model's laps are its trials, so the field potential is cut
    at lap boundaries and a spectrum taken within each.
    """
    lfp = lfp_of(r)
    lap = np.repeat(np.asarray(r["lap"]), 4)[: len(lfp)]
    f, rows = None, []
    for L in np.unique(lap):
        seg = lfp[lap == L]
        if len(seg) < nper:
            continue
        f, P = welch(seg, fs=1 / DT, nperseg=nper)
        rows.append(np.log10(P + 1e-30))
    return f, np.asarray(rows)


def analyse(r, seed=0):
    fs, out = 1 / DT, {}
    lfp = lfp_of(r)
    f, P = welch(lfp, fs=fs, nperseg=4096)
    out["f"], out["P"] = f, P
    for nm, lo, hi in (("theta", 6, 10), ("slow", 30, 48), ("fast", 60, 100)):
        out[nm] = float(np.log10(P[(f >= lo) & (f < hi)]).mean())
    ph_t = np.angle(hilbert(band(lfp, 5, 11)))
    rng = np.random.default_rng(seed)
    step = int(round(fs / 500))
    pop = r["rE"].sum(1)
    spk = rng.random(len(pop)) < np.clip(pop / pop.max() * 0.4, 0, 1)
    for nm, lo, hi in (("slow", 30, 48), ("fast", 60, 100)):
        a = np.abs(hilbert(band(lfp, lo, hi)))
        out[f"mi_{nm}"] = tort_mi(ph_t, a)
        out[f"amp_{nm}"] = a
        pg = np.angle(hilbert(band(lfp, lo, hi)))[::step][: len(pop)]
        out[f"ppc_{nm}"] = ppc(pg[spk])
        out[f"pref_{nm}"] = float(
            np.degrees(np.angle(np.mean(np.exp(1j * ph_t[::step][: len(pop)][spk])))) % 360
        )
        # where in theta each band peaks: phase of theta at that band's maxima
        env = a[::step][: len(pop)]
        pk = env > np.quantile(env, 0.9)
        out[f"thphase_{nm}"] = float(
            np.degrees(np.angle(np.mean(np.exp(1j * ph_t[::step][: len(pop)][pk])))) % 360
        )
    at = np.abs(hilbert(band(lfp, 5, 11)))[::step][: len(r["spd"])]
    out["theta_speed"] = float(np.polyfit(r["spd"], at, 1)[0])
    return out


def bump_excess(rE, rng, bin_ms=100.0, sigma=2.5, nperm=200):
    """The bump measured exactly as attractor_coherence.py measures it.

    The model's own bump statistic is the resultant of the rate profile over
    the ring, which is not what the recordings can report: there, each cell's
    phase offset is estimated and the population is projected onto it, and the
    answer is the excess over a shuffle of which offset belongs to which cell.
    To compare the two, the same measure is applied here -- rates binned to
    100 ms and smoothed as the recordings are, z-scored per neuron, projected
    onto the ring phase, and referred to the same phase shuffle.
    """
    from scipy.ndimage import gaussian_filter

    k = max(1, int(round(bin_ms / 1e3 / (DT * 4))))  # rE is every 4 dt
    T = (len(rE) // k) * k
    R = rE[:T].reshape(-1, k, rE.shape[1]).mean(1).T  # neurons x bins
    R = gaussian_filter(R, sigma=(0, sigma))
    sd = R.std(1, keepdims=True)
    R = (R - R.mean(1, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    pv = lambda ph: (
        np.abs(np.exp(1j * ph) @ R) / (np.sqrt(len(ph) / 2.0) * np.linalg.norm(R, axis=0) + 1e-9)
    ).mean()
    nul = np.mean([pv(rng.permutation(th)) for _ in range(nperm)])
    return float(pv(th)), float(nul)
