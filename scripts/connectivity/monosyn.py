"""Putative monosynaptic connections, with the multiple-comparison bug fixed.

Usage:  python3 monosyn.py [worker n_workers]

The original uncorrected implementation applies the English et al. /
Stark & Abeles criteria and finds ZERO connections in 17,366 tested pairs. That
is not biology, it is the two rejection rules:

    R1  reject if ANY non-peak bin exceeds 2.5 SD of the corrected CCG
    R2  reject if ANY anticausal bin has Poisson p < 0.01

Both are applied per-bin and uncorrected, across a +-50 ms window holding 101
bins. Under the null, 2.5 SD one-sided is p = 0.006, so R1 alone fires on about
45% of pairs by chance; R2 tests ~50 anticausal bins at 0.01 and fires on ~39%.
Together they reject roughly two thirds of ALL pairs regardless of what the CCG
contains. The original analysis's top-ranked pair shows it: cell 102 -> 83 has a
z = 10.4 peak at +1 ms that passes every positive criterion and is thrown out by
R1 and R2.

So the rejection rules get the same correction the detection does. A violation
must survive Sidak correction across the number of bins actually examined, which
is what makes "no anticausal structure" a statement about the pair rather than
about how many bins were looked at.

WHAT IS UNCHANGED. 1 ms bins, +-50 ms, hollow-Gaussian predictor (sigma = 5 ms,
60% hollow), the 0.7-4.7 ms causal window, Poisson tests with continuity
correction, minimum spike counts, and the zero-lag exclusion.

VALIDATION IS NOT OPTIONAL HERE. Loosening a rejection rule can only increase
the count, so a higher number is not evidence the fix is right. `jitter_null`
reruns the whole detector on spike trains jittered within +-JITTER_MS, which
destroys millisecond timing while preserving firing rate, slow co-modulation and
the coarse CCG shape. A correct detector finds essentially nothing there. The
false-positive rate it returns is the number that licenses the real count.
"""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from spatial_manifolds.connectivity.detection import JITTER_MS, MIN_SPIKES, detect, n_tested, session_ccgs

warnings.filterwarnings('ignore')

OUT = str(_paths.DATA_ROOT) + _configured_file('monosyn')

os.makedirs(OUT, exist_ok=True)

def sessions_with_labels():
    """Sessions carrying anchoring labels -- the only ones this can speak to."""
    d = (str(_paths.DATA_ROOT) + _configured_file('population_state_labels_2'))
    return sorted({(int(f.split('M')[1].split('D')[0]),
                    int(f.split('D')[1].split('.')[0]))
                   for f in os.listdir(d) if f.endswith('.npz')})

def run_all(worker=0, n_workers=1, null_every=4):
    """Detect in every labelled session; jitter null in every `null_every`-th.

    The null costs as much as the detection itself, and its job is to estimate a
    false-positive RATE, which a subset of sessions does as well as all of them.
    Running it everywhere would double a run that already takes hours.
    """
    sess = [s for i, s in enumerate(sessions_with_labels())
            if i % n_workers == worker]
    cpath = _configured_file('connections2_w_worker_csv', root=OUT, worker=worker)
    upath = _configured_file('cells2_w_worker_csv', root=OUT, worker=worker)
    done = set()
    C, U = [], []
    if os.path.exists(cpath):
        C.append(pd.read_csv(cpath)); U.append(pd.read_csv(upath))
        done = set(map(tuple, U[0][['mouse', 'day']].drop_duplicates().values))
    print(f'worker {worker}/{n_workers}: {len(sess)} sessions, {len(done)} done',
          flush=True)
    t0 = time.time()
    for mo, dy in sess:
        if (mo, dy) in done:
            continue
        try:
            S = session_ccgs(mo, dy)
            if S is None:
                print(f'  - M{mo}D{dy}: too few usable cells', flush=True); continue
            # both signs on the same CCGs: the correlograms are the expensive
            # part, and inhibitory connections are the ones the interneuron
            # question needs
            D = pd.concat([detect(S, kind=k) for k in ('exc', 'inh')],
                          ignore_index=True)
            nt = n_tested(S)
            nnull = nnull_inh = np.nan
            if null_every and (len(done) + len(U) - 1) % null_every == 0:
                J = session_ccgs(mo, dy, jitter=True,
                                 rng=np.random.default_rng(abs(hash((mo, dy))) % 2**32))
                if J is not None:
                    nnull = len(detect(J, kind='exc'))
                    nnull_inh = len(detect(J, kind='inh'))
            D['mouse'], D['day'] = mo, dy
            md = S['meta']
            cells = pd.DataFrame(dict(
                mouse=mo, day=dy, cluster_id=S['ids'], n_spikes=S['n_spikes'],
                region=md['brain_region'].values.astype(str) if md is not None else '',
                px=md['coord_probe_x'].values if md is not None else np.nan,
                py=md['coord_probe_y'].values if md is not None else np.nan,
                n_tested=nt, n_conn=len(D), n_null=nnull, n_null_inh=nnull_inh,
                n_exc=int((D.kind == 'exc').sum()) if len(D) else 0,
                n_inh=int((D.kind == 'inh').sum()) if len(D) else 0))
            C.append(D); U.append(cells)
            pd.concat(C, ignore_index=True).to_csv(cpath, index=False)
            pd.concat(U, ignore_index=True).to_csv(upath, index=False)
            print(f'  M{mo}D{dy}: {len(S["ids"])} cells, {nt} pairs, '
                  f'{int((D.kind=="exc").sum())} exc / {int((D.kind=="inh").sum())} inh, '
                  f'null {nnull}/{nnull_inh}, {time.time()-t0:.0f}s', flush=True)
        except Exception as e:
            if os.environ.get("SPATIAL_STRICT") == "1":
                raise
            import traceback
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True)
            traceback.print_exc(limit=3)
    print(f'worker {worker} done in {time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    if sys.argv[1:2] == ['batch']:
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        nw = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        run_all(w, nw); sys.exit()
    mo, dy = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (25, 25)
    t0 = time.time()
    S = session_ccgs(mo, dy)
    print(f'M{mo}D{dy}: {len(S["ids"])} cells with >= {MIN_SPIKES} spikes, '
          f'{n_tested(S)} ordered pairs tested ({time.time()-t0:.0f}s)')
    for corr_ in (False, True):
        D = detect(S, corrected=corr_)
        tag = 'CORRECTED' if corr_ else 'uncorrected (original rules)'
        print(f'  {tag:34s}: {len(D)} connections '
              f'({100*len(D)/max(n_tested(S),1):.3f}% of tested pairs)')
    t1 = time.time()
    J = session_ccgs(mo, dy, jitter=True, rng=np.random.default_rng(0))
    DJ = detect(J, corrected=True)
    print(f'  JITTER NULL (+-{JITTER_MS} ms)            : {len(DJ)} connections '
          f'({100*len(DJ)/max(n_tested(J),1):.3f}%) [{time.time()-t1:.0f}s]')
    D = detect(S, corrected=True)
    if len(D):
        print('\ntop connections:')
        print(D.sort_values('z', ascending=False)
              .head(10)[['pre', 'post', 'lag_ms', 'z', 'width_ms']]
              .to_string(index=False))
