"""Theta-nested spectral components (tSCs) and the anchoring state.

Reads the per-cycle maps written by theta_cycle_spectra.py and asks whether anchored and
non-anchored trials are built from different KINDS of theta cycle.

NORMALISATION. Each session's maps are divided, frequency by frequency, by that
session's median amplitude at the frequency (removing the 1/f slope and
electrode differences between sessions). The log of that is taken, and each
cycle's own mean subtracted, so a map describes the SHAPE of the cycle -- where in
frequency and theta phase its power sits -- and not how strong it is. The
cycle's overall amplitude is kept separately (`level`).

DECOMPOSITION. Equal numbers of cycles from every session (so no session
dominates), PCA to the components carrying VAR_KEEP of the variance, then
FastICA for K components. Each component is a frequency x phase template, signed
so its largest absolute value is positive. Every cycle is then projected to give
its weight on each. Fitted on the INDUCED maps (theta-locked waveform removed --
see theta_cycle_spectra.py) and separately on the RAW maps; a raw component with no
induced counterpart is theta waveform shape, not gamma.

STABILITY. Templates are fitted twice on disjoint halves of the sessions and
matched; a component that does not reproduce is not reported as a finding.

STATE. Within each session, anchored and non-anchored cycles are matched on
running speed (deciles), and the mean weight on each component compared; the
session is the unit (Wilcoxon), Holm across components. Also the fraction of
cycles whose largest weight is each component.

Writes data/lfp/tsc_components.npz and data/lfp/tsc_state.csv
"""


from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths
import glob
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from spatial_manifolds.attractor.spectral_components import K, N_PER_SESSION, SEED, fit, holm, load_session, match, speed_matched_idx

ROOT = str(_paths.REPO_ROOT)

def analyse(files, kind, k=K, seed=SEED, verbose=True):
    rng = np.random.default_rng(seed)
    S = [load_session(f, kind) for f in files]
    keys = [os.path.basename(f)[:-4] for f in files]
    fitX = np.concatenate([x[rng.choice(len(x), min(N_PER_SESSION, len(x)), replace=False)]
                           for x, _, _ in S])
    T, project = fit(fitX, k, seed)
    # split-half stability over sessions
    half = rng.permutation(len(S))
    h1, h2 = half[: len(S) // 2], half[len(S) // 2:]
    stab = None
    if len(h1) >= 2 and len(h2) >= 2:
        T1, _ = fit(np.concatenate([S[i][0][:N_PER_SESSION] for i in h1]), k, seed)
        T2, _ = fit(np.concatenate([S[i][0][:N_PER_SESSION] for i in h2]), k, seed)
        full1 = match(T, T1); full2 = match(T, T2)
        stab = [min(abs(a[2]), abs(b[2])) for a, b in zip(full1, full2)]
    rows = []
    for key, (x, level, meta) in zip(keys, S):
        W = project(x)
        if 'anch' not in meta or meta['anch'].all() or (~meta['anch']).all():
            continue
        idx = speed_matched_idx(meta['speed'], meta['anch'], rng)
        if len(idx) < 40:
            continue
        a = meta['anch'][idx]; Wm = W[idx]
        dom = Wm.argmax(1)
        r = dict(session=key, n=len(idx), level_anch=level[idx][a].mean(),
                 level_non=level[idx][~a].mean())
        for c in range(W.shape[1]):
            r[f'w{c}_anch'] = Wm[a, c].mean(); r[f'w{c}_non'] = Wm[~a, c].mean()
            r[f'occ{c}_anch'] = (dom[a] == c).mean(); r[f'occ{c}_non'] = (dom[~a] == c).mean()
        rows.append(r)
    D = pd.DataFrame(rows)
    res = []
    for c in range(T.shape[0]):
        d = D[f'w{c}_anch'] - D[f'w{c}_non']
        o = D[f'occ{c}_anch'] - D[f'occ{c}_non']
        res.append(dict(component=c, d_weight=float(d.median()),
                        p_weight=float(wilcoxon(d).pvalue) if len(d) >= 6 else np.nan,
                        d_occupancy=float(o.median()),
                        p_occupancy=float(wilcoxon(o).pvalue) if len(o) >= 6 else np.nan,
                        stability=None if stab is None else float(stab[c])))
    R = pd.DataFrame(res)
    R['holm_weight'] = holm(R.p_weight.fillna(1)); R['holm_occupancy'] = holm(R.p_occupancy.fillna(1))
    if verbose:
        print(f'[{kind}] {len(S)} sessions, {len(D)} with both states, K = {T.shape[0]}')
        print(R.round(4).to_string(index=False))
    return T, R, D

if __name__ == '__main__':
    files = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else _configured_file('lfp_tsc_m_d_npz', root=_paths.DATA_ROOT)))
    out = {}
    for kind in ('ind', 'raw'):
        T, R, D = analyse(files, kind)
        out[kind] = (T, R, D)
    Ti, Tr = out['ind'][0], out['raw'][0]
    print('\nraw components against induced (|r| of best match): '
          + ', '.join(f'raw{i}->ind{j} {abs(c):.2f}' for i, j, c in match(Tr, Ti)))
    z0 = np.load(files[0])
    dest = sys.argv[2] if len(sys.argv) > 2 else _configured_file('lfp_tsc_components_npz', root=_paths.DATA_ROOT)
    np.savez_compressed(dest, induced=Ti, raw=Tr, freqs=z0['freqs'], nph=z0['nph'])
    out['ind'][1].assign(kind='induced').to_csv(dest.replace('.npz', _configured_file('state_csv')), index=False)
    print('wrote', dest)
