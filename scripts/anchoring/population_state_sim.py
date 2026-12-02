"""Simulate population labels to compare fraction-anchored and PC1 state estimates.
Includes coherent followers, independent cells and a competing population state.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import time

import numpy as np

HERE = str(_paths.WORK_ROOT)
from spatial_manifolds.anchoring.classifier import trial_cluster_labels  # noqa: E402

# the S1 simulation, imported without running its figure: its module-level code
# loads S1's caches, which exist after S1 has been built once
from spatial_manifolds.anchoring import simulation as S1

OUT = str(_paths.DATA_ROOT) + _configured_file('classifier_sim_population_state_sim_npz')
N_SESS = 8
N_TRIALS = 120
N_POOL = {'followers': 80, 'incoherent': 60, 'competing': 60}
P_STAY = (.85, .93)                       # non-anchored, anchored: mean epochs ~7 and ~14 trials
HIT = (.3, .8)                            # uncued hit probability, non-anchored and anchored
STRETCH = {'whole': lambda tc: tc, 'task': lambda tc: tc[:, 25:55],
           'box': lambda tc: np.concatenate(
               [np.r_[np.full((1, 15), np.nan), tc[:-1, -15:]], tc[:, :15]], axis=1)}


def markov(rng, n=N_TRIALS, start=1):
    s = np.empty(n, int)
    s[0] = start
    for t in range(1, n):
        s[t] = s[t - 1] if rng.uniform() < P_STAY[s[t - 1]] else 1 - s[t - 1]
    return s


def classify(tc):
    return {k: trial_cluster_labels(f(tc), medfilt_size=0, nan_aware=True)[0]
            for k, f in STRETCH.items()}


if __name__ == '__main__':
    res = {}
    t0 = time.time()
    for s in range(N_SESS):
        rng = np.random.default_rng(500 + s)
        truth = markov(rng)
        other = markov(rng, start=int(rng.integers(0, 2)))
        uncued = rng.uniform(size=N_TRIALS) < .5
        hit = rng.uniform(size=N_TRIALS) < np.where(truth == 1, HIT[1], HIT[0])
        cells = {}
        units = rng.choice(S1.N_UNITS, sum(N_POOL.values()), replace=False)
        i = 0
        for grp, n in N_POOL.items():
            u = units[i:i + n]; i += n
            if grp == 'followers':
                tcs = S1.simulate(u, truth, rng)[0]
                states = np.tile(truth, (n, 1))
            elif grp == 'competing':
                tcs = S1.simulate(u, other, rng)[0]
                states = np.tile(other, (n, 1))
            else:                                   # each cell its own state and offsets
                states = np.array([markov(rng, start=int(rng.integers(0, 2))) for _ in u])
                tcs = np.concatenate([S1.simulate([uu], st, rng)[0] for uu, st in zip(u, states)])
            labs = [classify(tc) for tc in tcs]
            for k in STRETCH:
                res[f's{s}_{grp}_{k}'] = np.array([l[k] for l in labs])
            res[f's{s}_{grp}_state'] = states
            print(f'  session {s}: {grp} classified, {time.time() - t0:.0f}s', flush=True)
        res[f's{s}_truth'], res[f's{s}_other'] = truth, other
        res[f's{s}_uncued'], res[f's{s}_hit'] = uncued, hit
    np.savez_compressed(OUT, n_sess=N_SESS, **res)
    print(f'wrote {OUT}')
