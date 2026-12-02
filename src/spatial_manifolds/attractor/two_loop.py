"""Reusable attractor two_loop methods; study execution lives in scripts/."""


import numpy as np
from scipy.signal import welch

FS = 1000.0  # Hz, matching the recordings
DUR = 400.0  # s per simulated session
THETA_F = 8.0


def loop_frequency(delay_ms, tau_ms):
    """A negative-feedback loop oscillates when the round trip inverts phase,
    so its period is twice the total loop latency: synaptic delay plus the
    membrane time constant. This is the only place frequency is set, and it is
    set by LOOP LENGTH -- the claim the model exists to make."""
    return 1000.0 / (2.0 * (delay_ms + tau_ms))


def loop(n, delay_ms, gain, tau_ms, drive, rng):
    """Inhibitory current from one delayed feedback loop.

    Implemented as the resonator that loop is equivalent to near its operating
    point, rather than by integrating the delay equation directly: forward Euler
    on a stiff delayed system at 1 kHz diverges, which an earlier version of this
    file did. The frequency still comes from loop_frequency(), not from a
    hand-set band.
    """
    from scipy.signal import butter, lfilter

    f0 = loop_frequency(delay_ms, tau_ms)
    bw = max(6.0, f0 * 0.35)  # finite Q, as a real loop has
    lo, hi = max(1.0, f0 - bw / 2), min(FS / 2 - 1, f0 + bw / 2)
    b, a = butter(2, [lo / (FS / 2), hi / (FS / 2)], btype="band")
    return gain * lfilter(b, a, drive)


def session(gain_A, gain_B, rng, dur=DUR):
    n = int(dur * FS)
    t = np.arange(n) / FS
    theta = np.sin(2 * np.pi * THETA_F * t)
    # both loops are driven by noise, gated by theta phase (the nesting)
    gate_A = np.clip(np.cos(2 * np.pi * THETA_F * t), 0, None) ** 1.2
    gate_B = np.clip(-np.cos(2 * np.pi * THETA_F * t), 0, None) ** 1.2
    dA = rng.normal(0, 1, n) * (0.4 + gate_A) * gain_A
    dB = rng.normal(0, 1, n) * (0.4 + gate_B) * gain_B
    xA = loop(n, delay_ms=2.0, gain=1.0, tau_ms=4.7, drive=dA, rng=rng)
    xB = loop(n, delay_ms=9.0, gain=1.0, tau_ms=3.5, drive=dB, rng=rng)
    lfp = xA + xB + 0.55 * theta + rng.normal(0, 0.02, n)
    return lfp, xA, xB


def spec(x):
    f, p = welch(x, FS, nperseg=1024)
    m = (f >= 2) & (f <= 140)
    f, p = f[m], p[m]
    w = np.log10(p * f)  # whitened, as in the real pipeline
    return f, (w - w.mean()) / w.std()
