"""Reusable attractor sheet_model methods; study execution lives in scripts/."""


import os
import numpy as np

_NSC = float(os.environ.get("NOISE_SCALE", 1.0))
DT = 0.0005
NS = 36  # sheet is NS x NS units
TRACK, LAM = 200.0, 42.0  # 1.2x the ring's 55 cm: a longer period
NLAP = 20
TRACK_ANGLE = np.radians(12.0)  # the track's heading in the arena.
TAU_E, TAU_S, TAU_EF, TAU_G = 0.005, 0.060, 0.002, 0.002
D_SLOW, D_FAST = 0.007, 0.0035
A_EE, A_G, DRIVE = 4.0, 2.0, 0.50
F_EE, F_G, F_DR = 3.0, 5.0, 0.0
F_BG, F_NOISE = 0.25, 0.10 * _NSC
DELAY_LAND = 0.012
F_THETA, THETA_DEPTH = 8.0, 0.35
TAU_PRED = 0.008
G_OPEN = 5.0  # raised with the period: at LAM=66 the same
NOISE, RMAX = 0.05 * _NSC, 2.0
PI_DIFF = 0.0 * _NSC
G_SHIFT = 4.0  # per second, when the gate is open
G_CURR = 5.0
G_LAND = 0.0
KK = 1.6  # width of the sheet kernel
_KM = 4 * np.pi / (np.sqrt(3) * LAM)
K1 = _KM * np.array([1.0, 0.0])
K2 = _KM * np.array([np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)])
KMAT = np.vstack([K1, K2])  # x (cm) -> (theta1, theta2)

_i = np.arange(NS)
TH1, TH2 = np.meshgrid(2 * np.pi * _i / NS, 2 * np.pi * _i / NS, indexing="ij")
FX, FY = np.meshgrid(np.fft.fftfreq(NS) * NS, np.fft.fftfreq(NS) * NS, indexing="ij")


def hexkern(a, b, k=KK):
    """Symmetric in all three lattice axes, so the bump is hexagonal.

    The third axis is theta3 = -(theta1 + theta2); with k1 and k2 120 degrees
    apart all three have equal length and this is the standard hexagonal form.
    """
    return np.exp(k * (np.cos(a) + np.cos(b) + np.cos(a + b) - 3.0))


_W = hexkern(TH1, TH2)
_W = _W / _W.sum()
WF_E = np.fft.fft2(_W) * A_EE

relu = lambda x: np.maximum(x, 0.0)


def bump_at(p1, p2):
    b = hexkern(TH1 - p1, TH2 - p2)
    return b / b.max()


def conv(v, WF):
    return np.real(np.fft.ifft2(np.fft.fft2(v) * WF))


def shift2(v, d1, d2):
    """Translate on the torus by (d1, d2) radians, exactly, in Fourier space."""
    ph = np.exp(-2j * np.pi * (FX * d1 / (2 * np.pi) + FY * d2 / (2 * np.pi)))
    return relu(np.real(np.fft.ifft2(np.fft.fft2(v) * ph)))


MODULES = [(40.0, np.radians(0.0)), (56.0, np.radians(14.0)), (78.0, np.radians(-11.0))]
NS_M = 24  # units per side in a multi-module run


def module_setup(lam, ori, ns=NS_M, k=KK):
    """Everything one module needs: its lattice, kernels and sheet grids."""
    km = 4 * np.pi / (np.sqrt(3) * lam)
    rot = lambda a: np.array([np.cos(a), np.sin(a)])
    kmat = np.vstack([km * rot(ori), km * rot(ori + 2 * np.pi / 3)])
    i = np.arange(ns)
    t1, t2 = np.meshgrid(2 * np.pi * i / ns, 2 * np.pi * i / ns, indexing="ij")
    fx, fy = np.meshgrid(np.fft.fftfreq(ns) * ns, np.fft.fftfreq(ns) * ns, indexing="ij")
    w = np.exp(k * (np.cos(t1) + np.cos(t2) + np.cos(t1 + t2) - 3.0))
    w = w / w.sum()
    return dict(
        lam=lam,
        ori=ori,
        kmat=kmat,
        ns=ns,
        th1=t1,
        th2=t2,
        fx=fx,
        fy=fy,
        wf_e=np.fft.fft2(w) * A_EE,
        wf_f=np.fft.fft2(w) * F_EE,
    )


def m_bump(M, p1, p2):
    b = np.exp(
        KK * (np.cos(M["th1"] - p1) + np.cos(M["th2"] - p2) + np.cos(M["th1"] - p1 + M["th2"] - p2) - 3.0)
    )
    return b / b.max()


def m_conv(M, v, wf):
    return np.real(np.fft.ifft2(np.fft.fft2(v) * wf))


def m_shift(M, v, d1, d2):
    ph = np.exp(-2j * np.pi * (M["fx"] * d1 + M["fy"] * d2) / (2 * np.pi))
    return relu(np.real(np.fft.ifft2(np.fft.fft2(v) * ph)))


def run_multi(gate, seed=0, schedule=None, nlap=None, mods=None):
    """The same session, with several modules running side by side.

    The gate is one global signal and every module sees the same position, so
    the modules differ only in their lattice. That is the point: a lap on
    which a drifting phase happens to land where it sat when anchored is a
    coincidence in one module and not in the others, so the coincidences stop
    being shared and the population average can clear them.
    """
    rng = np.random.default_rng(seed)
    nlap = nlap or NLAP
    MM = [module_setup(*m) for m in (mods or MODULES)]
    nstep = int(nlap * TRACK / 30.0 / DT)
    heading = np.array([np.cos(TRACK_ANGLE), np.sin(TRACK_ANGLE)])
    x2 = np.array([12.0, 9.0])
    x, lap = 0.0, 0
    for M in MM:
        M["s"] = m_bump(M, 0, 0)
        M["rE"] = M["s"].copy()
        M["gs"] = 0.0
        M["rF"] = np.zeros((M["ns"], M["ns"]))
        M["gf"] = 0.0
        M["pred"] = np.zeros((M["ns"], M["ns"]))
        M["bs"] = [0.0] * int(D_SLOW / DT)
        M["bf"] = [0.0] * int(D_FAST / DT)
    land = [x2.copy()] * max(1, int(DELAY_LAND / DT))
    rec = {k: [] for k in ("t", "x", "lap", "spd", "mism", "lfp_s", "lfp_f", "lfp_th", "rE")}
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
        step = spd * DT * heading
        x2 = x2 + step
        if x >= TRACK:
            x -= TRACK
            lap += 1
            x2 = x2 - TRACK * heading
        land.append(x2.copy())
        xl = land.pop(0)
        if schedule is not None:
            gate = float(schedule[min(lap, len(schedule) - 1)])
        a_th = THETA_DEPTH * (0.55 + 0.015 * spd)
        th_t = a_th * np.cos(2 * np.pi * F_THETA * t)
        gs_tot = gf_tot = 0.0
        mism = []
        for M in MM:
            pl1, pl2 = M["kmat"] @ xl
            M["pred"] += DT / TAU_PRED * (-M["pred"] + M["s"])
            I_F = (
                (1.0 + 1.6 * th_t) * (1.6 * m_bump(M, pl1, pl2) - 1.1 * M["pred"])
                - F_G * M["bf"][0]
                + F_DR
                + F_BG
                + F_NOISE * rng.standard_normal((M["ns"], M["ns"]))
            )
            M["rF"] += DT / TAU_EF * (-M["rF"] + np.clip(I_F, 0, RMAX))
            M["gf"] += DT / TAU_G * (-M["gf"] + relu((M["rF"] ** 2).mean()))
            M["bf"].append(M["gf"])
            M["bf"].pop(0)
            _lb = m_bump(M, pl1, pl2)
            I_E = (
                (1.0 + th_t) * m_conv(M, M["s"], M["wf_e"])
                - A_G * M["bs"][0]
                + DRIVE
                + (gate / G_OPEN) * (G_CURR * (M["rF"] - M["rF"].mean()) + G_LAND * (_lb - _lb.mean()))
                + NOISE * rng.standard_normal((M["ns"], M["ns"]))
            )
            M["rE"] += DT / TAU_E * (-M["rE"] + np.clip(I_E, 0, RMAX))
            M["s"] += DT / TAU_S * (-M["s"] + M["rE"])
            M["gs"] += DT / TAU_G * (-M["gs"] + relu((M["rE"] ** 2).mean()))
            M["bs"].append(M["gs"])
            M["bs"].pop(0)
            d1, d2 = M["kmat"] @ step
            if gate > 0:  # the landmark correction
                z1 = np.angle((M["s"] * np.exp(1j * M["th1"])).sum())
                z2 = np.angle((M["s"] * np.exp(1j * M["th2"])).sum())
                d1 += (gate / G_OPEN) * G_SHIFT * DT * ((pl1 - z1 + np.pi) % (2 * np.pi) - np.pi)
                d2 += (gate / G_OPEN) * G_SHIFT * DT * ((pl2 - z2 + np.pi) % (2 * np.pi) - np.pi)
            M["s"] = m_shift(M, M["s"], d1, d2)
            M["rE"] = m_shift(M, M["rE"], d1, d2)
            gs_tot += M["gs"]
            gf_tot += M["gf"]
            if i % 4 == 0:
                z1 = (M["s"] * np.exp(1j * M["th1"])).sum()
                z2 = (M["s"] * np.exp(1j * M["th2"])).sum()
                dd = (np.array([np.angle(z1), np.angle(z2)]) - np.array([pl1, pl2]) + np.pi) % (
                    2 * np.pi
                ) - np.pi
                mism.append(np.hypot(*dd))
        rec["lfp_s"].append(gs_tot)
        rec["lfp_f"].append(gf_tot)
        rec["lfp_th"].append(th_t)
        if i % 4 == 0:
            rec["t"].append(t)
            rec["x"].append(x)
            rec["lap"].append(lap)
            rec["spd"].append(spd)
            rec["mism"].append(float(np.mean(mism)))
            rec["rE"].append(np.concatenate([M["rE"].ravel() for M in MM]))
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["module"] = np.concatenate([np.full(M["ns"] ** 2, j) for j, M in enumerate(MM)])
    return out


def phase_of(x):
    """The grid phases of a position in the arena."""
    return KMAT @ np.asarray(x, float)


RZ_LO, RZ_HI = 90.0, 110.0
STOP_LO, STOP_HI = 95.0, 105.0
APPROACH, T_STOP, V_MIN = 35.0, 1.0, 5.0


def run(
    gate, seed=0, switch_lap=None, nlap=None, walk=False, dur=None, schedule=None, keep=None, behave=False
):
    """One session. walk=True foraged in 2-D instead of running the track.

    keep: unit indices (into the raveled sheet) to record, instead of all
    NS * NS -- a long session at every unit does not fit in memory.
    """
    rng = np.random.default_rng(seed)
    nlap = nlap or NLAP
    nstep = int((dur if dur else nlap * TRACK / 30.0) / DT)
    heading = np.array([np.cos(TRACK_ANGLE), np.sin(TRACK_ANGLE)])
    x2 = np.array([12.0, 9.0])  # where the track starts in the arena
    x, lap, hd = 0.0, 0, rng.uniform(0, 2 * np.pi)
    s = bump_at(0, 0)
    r_E = s.copy()
    g_s = 0.0
    r_F = np.zeros((NS, NS))
    g_f = 0.0
    pred = np.zeros((NS, NS))
    buf_s = [0.0] * int(D_SLOW / DT)
    buf_f = [0.0] * int(D_FAST / DT)
    land = [(0.0, 0.0)] * max(1, int(DELAY_LAND / DT))
    rec = {
        k: []
        for k in (
            "t",
            "x",
            "y",
            "pos",
            "lap",
            "spd",
            "mism",
            "lfp_s",
            "lfp_f",
            "lfp_th",
            "rE",
            "gate",
            "xhat",
            "stop",
        )
    }
    # the landmark phase at each cm of the track, for decoding the bump
    XG = np.arange(0.0, TRACK, 1.0)
    PLG = KMAT @ (x2[:, None] + XG[None, :] * heading[:, None])
    xhat, stop_t, stopped, last_lap = 0.0, 0.0, False, 0
    for i in range(nstep):
        t = i * DT
        if walk:
            hd += 0.9 * np.sqrt(DT) * rng.standard_normal()
            spd = 22.0 + 4.0 * rng.standard_normal()
            spd = float(np.clip(spd, 3.0, 45.0))
            step = spd * DT * np.array([np.cos(hd), np.sin(hd)])
            nxt = x2 + step
            for c in (0, 1):  # reflect at the arena wall
                if not (0.0 <= nxt[c] <= 150.0):
                    hd = np.pi - hd if c == 0 else -hd
                    step = spd * DT * np.array([np.cos(hd), np.sin(hd)])
                    nxt = x2 + step
            x2 = nxt
        else:
            if behave:
                if lap != last_lap:
                    stopped, last_lap = False, lap
                if i % 20 == 0:  # decode every 10 ms
                    z1 = np.angle((s * np.exp(1j * TH1)).sum())
                    z2 = np.angle((s * np.exp(1j * TH2)).sum())
                    xhat = XG[int(np.argmax(np.cos(z1 - PLG[0]) + np.cos(z2 - PLG[1])))]
                base = 30.0 + 6.0 * np.sin(2 * np.pi * x / TRACK) + 2.5 * rng.standard_normal()
                if stop_t > 0:
                    spd = 0.0
                    stop_t -= DT
                    if stop_t <= 0:
                        stopped = True
                elif not stopped and STOP_LO <= xhat <= STOP_HI:
                    spd, stop_t = 0.0, T_STOP
                else:
                    ahead = (0.5 * (RZ_LO + RZ_HI) - xhat) % TRACK
                    spd = base
                    if not stopped and ahead < APPROACH:
                        spd = max(V_MIN, base * ahead / APPROACH)
            else:
                spd = (
                    30.0
                    + 9.0 * np.sin(2 * np.pi * x / TRACK)
                    - 11.0 * np.exp(-(((x - 100.0) / 22.0) ** 2))
                    + 2.5 * rng.standard_normal()
                )
                spd = max(spd, 3.0)
            x += spd * DT
            step = spd * DT * heading
            x2 = x2 + step
            if x >= TRACK:
                # the animal is put back at the start; the integrator is not
                x -= TRACK
                lap += 1
                x2 = x2 - TRACK * heading
        land.append(tuple(phase_of(x2)))
        pl1, pl2 = land.pop(0)

        a_th = THETA_DEPTH * (0.55 + 0.015 * spd)
        th_t = a_th * np.cos(2 * np.pi * F_THETA * t)

        pred = pred + DT / TAU_PRED * (-pred + s)
        I_F = (
            (1.0 + 1.6 * th_t) * (1.6 * bump_at(pl1, pl2) - 1.1 * pred)
            - F_G * buf_f[0]
            + F_DR
            + F_BG
            + F_NOISE * rng.standard_normal((NS, NS))
        )
        r_F = r_F + DT / TAU_EF * (-r_F + np.clip(I_F, 0, RMAX))
        g_f = g_f + DT / TAU_G * (-g_f + relu((r_F**2).mean()))
        buf_f.append(g_f)
        buf_f.pop(0)

        _lb = bump_at(pl1, pl2)
        I_E = (
            (1.0 + th_t) * conv(s, WF_E)
            - A_G * buf_s[0]
            + DRIVE
            + (gate / G_OPEN) * (G_CURR * (r_F - r_F.mean()) + G_LAND * (_lb - _lb.mean()))
            + NOISE * rng.standard_normal((NS, NS))
        )
        r_E = r_E + DT / TAU_E * (-r_E + np.clip(I_E, 0, RMAX))
        s = s + DT / TAU_S * (-s + r_E)
        g_s = g_s + DT / TAU_G * (-g_s + relu((r_E**2).mean()))
        buf_s.append(g_s)
        buf_s.pop(0)

        d1, d2 = KMAT @ step
        d1 += PI_DIFF * rng.standard_normal()  # path-integration noise
        d2 += PI_DIFF * rng.standard_normal()
        if gate > 0:
            # The landmark correction. The error population reports where the
            # bump sits against where the landmarks say it should, and that
            # error is driven towards zero with time constant 1 / G_SHIFT.
            # It translates the bump instead of being added to its input, so
            # the gate can lock the phase without broadening the bump.
            z1 = np.angle((s * np.exp(1j * TH1)).sum())
            z2 = np.angle((s * np.exp(1j * TH2)).sum())
            e1 = (pl1 - z1 + np.pi) % (2 * np.pi) - np.pi
            e2 = (pl2 - z2 + np.pi) % (2 * np.pi) - np.pi
            d1 += (gate / G_OPEN) * G_SHIFT * DT * e1
            d2 += (gate / G_OPEN) * G_SHIFT * DT * e2
        s = shift2(s, d1, d2)
        r_E = shift2(r_E, d1, d2)

        if schedule is not None:
            gate = float(schedule[min(lap, len(schedule) - 1)])
        elif switch_lap is not None and lap >= switch_lap:
            gate = 0.0
        rec["lfp_s"].append(g_s)
        rec["lfp_f"].append(g_f)
        rec["lfp_th"].append(th_t)
        if i % 4 == 0:
            z = (s * np.exp(1j * TH1)).sum(), (s * np.exp(1j * TH2)).sum()
            ph = np.array([np.angle(z[0]), np.angle(z[1])])
            mm = (ph - np.array([pl1, pl2]) + np.pi) % (2 * np.pi) - np.pi
            rec["t"].append(t)
            rec["x"].append(x)
            rec["lap"].append(lap)
            rec["y"].append(x2.copy())
            rec["pos"].append(x2.copy())
            rec["spd"].append(spd)
            rec["mism"].append(float(np.hypot(*mm)))
            rec["rE"].append((r_E.ravel() if keep is None else r_E.ravel()[keep]).copy())
            rec["gate"].append(gate)
            rec["xhat"].append(xhat)
            rec["stop"].append(stop_t > 0)
    out = {k: np.asarray(v) for k, v in rec.items() if k != "pos"}
    out["pos"] = np.asarray(rec["pos"])
    return out


def lfp_of(r, w_th=9.0):
    z = lambda v: v - v.mean()
    return z(r["lfp_s"]) + z(r["lfp_f"]) + w_th * z(r["lfp_th"])


def ratemaps_2d(r, nbin=30, box=150.0, sigma=1.2):
    """Each unit's firing against position in the arena."""
    from scipy.ndimage import gaussian_filter

    p = r["pos"]
    bx = np.clip((p[:, 0] / box * nbin).astype(int), 0, nbin - 1)
    by = np.clip((p[:, 1] / box * nbin).astype(int), 0, nbin - 1)
    idx = bx * nbin + by
    occ = np.bincount(idx, minlength=nbin * nbin).astype(float)
    R = r["rE"]
    tot = np.zeros((R.shape[1], nbin * nbin))
    for k in range(R.shape[1]):
        tot[k] = np.bincount(idx, weights=R[:, k], minlength=nbin * nbin)
    M = tot / np.maximum(occ, 1)[None, :]
    M[:, occ < 3] = np.nan
    M = M.reshape(-1, nbin, nbin)
    return np.stack([gaussian_filter(np.nan_to_num(m), sigma) for m in M])
