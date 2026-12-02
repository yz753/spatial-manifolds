"""Reusable attractor spectral_components methods; study execution lives in scripts/."""


import numpy as np
from sklearn.decomposition import PCA, FastICA

K = 4  # chosen by split-half stability: only K = 4 keeps
VAR_KEEP = 0.90
N_PER_SESSION = 800
SEED = 0


def load_session(fn, kind):
    z = np.load(fn, allow_pickle=True)
    cnt = z["cnt"][:, None, :]
    A = z[f"{kind}_sum"] / np.maximum(cnt, 1)
    med = np.median(A, axis=(0, 2), keepdims=True)
    L = np.log(np.maximum(A / med, 1e-6))
    level = L.mean(axis=(1, 2))
    shape = L - level[:, None, None]
    meta = {k: z[k] for k in ("anch", "speed", "trial", "theta_amp") if k in z.files}
    return shape.reshape(len(shape), -1).astype(np.float32), level, meta


def fit(X, k=K, seed=SEED):
    pca = PCA(n_components=VAR_KEEP, svd_solver="full", random_state=seed).fit(X)
    Z = pca.transform(X)
    k = min(k, Z.shape[1])
    ica = FastICA(n_components=k, random_state=seed, max_iter=2000, whiten="unit-variance").fit(Z)
    T = ica.mixing_.T @ pca.components_  # templates in map space
    s = np.sign(T[np.arange(len(T)), np.abs(T).argmax(1)])
    T = T * s[:, None]
    unmix = ica.components_ * s[:, None]  # in PCA space

    def project(Y):
        return pca.transform(Y) @ unmix.T

    return T, project


def match(T1, T2):
    """Greedy best-correlation matching of two template sets."""
    C = np.corrcoef(T1, T2)[: len(T1), len(T1) :]
    pairs, used = [], set()
    for i in np.argsort(-np.abs(C).max(1)):
        j = max((j for j in range(len(T2)) if j not in used), key=lambda j: abs(C[i, j]))
        used.add(j)
        pairs.append((i, j, C[i, j]))
    return sorted(pairs)


def speed_matched_idx(speed, anch, rng, nq=10):
    q = np.quantile(speed, np.linspace(0, 1, nq + 1))
    q[0] -= 1
    q[-1] += 1
    keep = []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (speed > lo) & (speed <= hi)
        a = np.flatnonzero(m & anch)
        b = np.flatnonzero(m & ~anch)
        n = min(len(a), len(b))
        if n:
            keep += list(rng.choice(a, n, replace=False)) + list(rng.choice(b, n, replace=False))
    return np.array(sorted(keep), int)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, p[i] * (len(p) - r))
        out[i] = min(run, 1.0)
    return out
