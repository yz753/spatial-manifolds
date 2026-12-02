
from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import warnings
import numpy as np
import matplotlib.pyplot as plt
import pynapple as nap
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Arial'

from spatial_manifolds.anchoring.classifier import trial_cluster_labels

# Shared definitions are normal Python imports. Classification is loaded only
# when a calculation needs it; importing numerical helpers needs no recordings.
from spatial_manifolds.data import session as _session
REQUIRED = ['SOURCE_PATH', 'TL', 'BS', 'NBIN', 'RZ', 'vr_paths', 'clip_trials']
def __getattr__(name):
    if name == 'CLS':
        return _session.classification_table()
    raise AttributeError(name)

from spatial_manifolds.data.session import NBIN, SOURCE_PATH, TL, clip_trials, trial_cluster_labels, vr_paths
from spatial_manifolds.anchoring.classifier import ANCH_COLOR
from spatial_manifolds.anchoring.classifier import NONANCH_COLOR
ANCH, NONANCH = ANCH_COLOR, NONANCH_COLOR

FIG = str(_paths.WORK_ROOT)
OUT = str(_paths.DATA_ROOT) + _configured_file('decoding')

DT       = 0.200     # decoding time bin, s
PBIN     = 2.0       # position bin, cm
NP       = int(TL / PBIN)
SMOOTH   = 2.0       # circular tuning-curve smoothing, position bins
MIN_SPD  = 3.0       # cm/s, the task's own stop threshold
K_FOLD   = 5
MIN_CELL = 8         # per population
MIN_TR   = 15        # per state, per session
EPS      = 1e-3
rng_global = np.random.default_rng(0)


# ----------------------------------------------------------------- decoder
def circ_smooth(A, sigma=SMOOTH):
    """Gaussian smoothing around the ring (axis 0)."""
    n = A.shape[0]
    d = np.minimum(np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]),
                   n - np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]))
    K = np.exp(-0.5 * (d / sigma) ** 2)
    K /= K.sum(axis=1, keepdims=True)
    return K @ A


def tuning(counts, pbin, n_pos=NP):
    """Poisson rate map per cell: [n_pos, n_cells], smoothed on the ring."""
    occ = np.bincount(pbin, minlength=n_pos).astype(float) * DT
    spk = np.zeros((n_pos, counts.shape[1]))
    np.add.at(spk, pbin, counts)
    spk = circ_smooth(spk)
    occ = circ_smooth(occ[:, None])            # keep the trailing axis so that
    return (spk + EPS) / (occ + EPS)           # [n_pos, n_cells] / [n_pos, 1]


def decode(counts, f):
    """Maximum-likelihood position bin for each time bin."""
    logf = np.log(f + EPS)
    ll = counts @ logf.T - DT * f.sum(axis=1)[None, :]
    return np.argmax(ll, axis=1), ll


def circ_err_cm(dec, true, n_pos=NP):
    d = (dec - true + n_pos // 2) % n_pos - n_pos // 2
    return np.abs(d) * PBIN


def circ_corr(a, b, n_pos=NP):
    """Jammalamadaka-Sarma circular correlation."""
    ta, tb = 2 * np.pi * a / n_pos, 2 * np.pi * b / n_pos
    ma = np.angle(np.mean(np.exp(1j * ta))); mb = np.angle(np.mean(np.exp(1j * tb)))
    num = np.sum(np.sin(ta - ma) * np.sin(tb - mb))
    den = np.sqrt(np.sum(np.sin(ta - ma) ** 2) * np.sum(np.sin(tb - mb) ** 2))
    return num / den if den > 0 else np.nan

# ------------------------------------------------------------- session prep
def session_bins(mouse, day):
    """Time-binned spike counts, position bin, speed and trial for one session."""
    bp, cp = vr_paths(mouse, day)
    beh = nap.load_file(bp); clusters = nap.load_file(cp)
    trials_all = beh['trials'].as_dataframe()
    trials, orig = clip_trials(trials_all, clusters)
    if len(trials) < 2 * MIN_TR:
        return None
    keep_idx = np.isin(trials_all.number.values.astype(int), orig)

    CLS = _session.classification_table()
    cls = CLS[(CLS.mouse == mouse) & (CLS.day == day)]
    ids_all = [int(c) for c in cls[cls.cell_class_of1.isin(['GC', 'NGS'])].cluster_id
               if int(c) in clusters.index]
    ids_gc = [int(c) for c in cls[cls.cell_class_of1 == 'GC'].cluster_id
              if int(c) in clusters.index]
    ids_ng = [int(c) for c in cls[cls.cell_class_of1 == 'NGS'].cluster_id
              if int(c) in clusters.index]
    if len(ids_all) < MIN_CELL:
        return None

    # ---- anchoring labels on the clipped trials (same pipeline as elsewhere) --
    tn, trav = beh['trial_number'], beh['travel']
    dt_feat = trav - (float(np.asarray(tn.values)[0]) - 1) * TL
    moving = beh['S'].threshold(MIN_SPD, method='above').time_support
    n_tr_all = len(trials_all)
    tc = nap.compute_1d_tuning_curves(clusters[ids_all], dt_feat,
                                      nb_bins=n_tr_all * NBIN,
                                      minmax=[0, n_tr_all * TL], ep=moving)
    labs = []
    for c in ids_all:
        M = np.asarray(tc[c]).reshape(n_tr_all, NBIN)[keep_idx]
        lab, _, _, _ = trial_cluster_labels(M)
        if not np.isnan(lab).all():
            labs.append(lab)
    if not labs:
        return None
    frac = np.nanmean(np.array(labs), axis=0)
    state = frac > 0.5                              # per clipped trial

    # ---- time bins -----------------------------------------------------------
    t0, t1 = float(trials.start.min()), float(trials.end.max())
    edges = np.arange(t0, t1, DT)
    ctr = edges[:-1] + DT / 2
    P, S, TNs = beh['P'], beh['S'], beh['trial_number']
    def at(tsd):
        idx = np.searchsorted(np.asarray(tsd.index), ctr).clip(0, len(tsd) - 1)
        return np.asarray(tsd.values)[idx]
    pos, spd, trn = at(P), at(S), at(TNs).astype(int)

    remap = {int(o): int(n) for o, n in zip(orig, trials.number)}
    tr_new = np.array([remap.get(t, -1) for t in trn])
    ok = (spd >= MIN_SPD) & (tr_new > 0) & np.isfinite(pos)
    pbin = (np.floor(pos / PBIN).astype(int) % NP)

    counts = np.zeros((len(ctr), len(ids_all)))
    for j, c in enumerate(ids_all):
        st = np.asarray(clusters[c].index)
        counts[:, j] = np.histogram(st, bins=edges)[0]

    idx_all = {c: j for j, c in enumerate(ids_all)}
    return dict(counts=counts[ok], pbin=pbin[ok], trial=tr_new[ok], spd=spd[ok],
                state=state, trials=trials,
                cols={'all': [idx_all[c] for c in ids_all],
                      'GC': [idx_all[c] for c in ids_gc],
                      'NGS': [idx_all[c] for c in ids_ng]},
                n_cells={'all': len(ids_all), 'GC': len(ids_gc), 'NGS': len(ids_ng)})


def speed_match(spd, tr_state, rng, n_q=10):
    """Subsample time bins so the two states have the same speed distribution.

    Decoding evidence accumulates per unit time, so a state in which the animal
    runs slower dwells longer in each position bin and is easier to decode for a
    reason that has nothing to do with the code. The states differ by ~0.8 cm/s
    here (p = 0.03) -- small, but free to remove.
    """
    keep = np.zeros(len(spd), bool)
    qs = np.quantile(spd, np.linspace(0, 1, n_q + 1))
    qs[0] -= 1; qs[-1] += 1
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (spd > lo) & (spd <= hi)
        a = np.where(m & tr_state)[0]; b = np.where(m & ~tr_state)[0]
        n = min(len(a), len(b))
        if n == 0:
            continue
        keep[rng.choice(a, n, replace=False)] = True
        keep[rng.choice(b, n, replace=False)] = True
    return keep


def rate_match(counts, tr_state, rng):
    """Thin the busier state's counts, per cell, so mean rates match.

    The load-bearing control: silence is coordinated across cells and enriched in
    non-anchored trials, and decoding error falls steeply with spike count.
    """
    out = counts.copy()
    A, N = tr_state, ~tr_state
    if A.sum() < 10 or N.sum() < 10:
        return out
    for j in range(counts.shape[1]):
        ra, rn = counts[A, j].mean(), counts[N, j].mean()
        if ra <= 0 or rn <= 0:
            continue
        if ra > rn:
            p = rn / ra
            out[A, j] = rng.binomial(counts[A, j].astype(int), p)
        else:
            p = ra / rn
            out[N, j] = rng.binomial(counts[N, j].astype(int), p)
    return out


# ------------------------------------------------------- train x test matrix
def run_matrix(D, cols, rng, match_rate=True, shuffle=False, match_speed=False,
               n_sub=None, n_rep=3):
    """The 2x2 train x test matrix for one cell population.

    Contiguous-block CV: trials are split into K_FOLD consecutive blocks, so a
    held-out block is temporally separated from its training data. Random trial
    splits would leak, because anchoring state comes in runs and adjacent trials
    are correlated.

    Within every fold, the anchored and non-anchored training sets are subsampled
    to a common size, and so are the two test sets, so that all four cells of the
    matrix rest on the same amount of data.
    """
    if n_sub is not None:
        # cell-count-matched population: average over n_rep random subsets, so a
        # comparison between populations is not just a comparison of how many
        # cells each contains
        if len(cols) < n_sub:
            return None
        outs = [run_matrix(D, list(rng.choice(cols, n_sub, replace=False)), rng,
                           match_rate, shuffle, match_speed) for _ in range(n_rep)]
        outs = [o for o in outs if o]
        if not outs:
            return None
        return {k: float(np.mean([o[k] for o in outs])) for k in outs[0]}

    counts = D['counts'][:, cols]
    if counts.shape[1] < MIN_CELL:
        return None
    pbin, trial, state = D['pbin'], D['trial'], D['state']
    tr_state = state[trial - 1]                       # per time bin
    if match_speed:
        km = speed_match(D['spd'], tr_state, rng)
        counts, pbin, trial, tr_state = counts[km], pbin[km], trial[km], tr_state[km]
    if match_rate:
        counts = rate_match(counts, tr_state, rng)
    if shuffle:                                        # circular shift per trial
        pbin = pbin.copy()
        for t in np.unique(trial):
            m = trial == t
            pbin[m] = np.roll(pbin[m], rng.integers(1, max(2, m.sum())))

    tr_ids = np.array(sorted(np.unique(trial)))
    blocks = np.array_split(tr_ids, K_FOLD)
    res = {k: [] for k in ('AA', 'AN', 'NA', 'NN')}
    n_tr_used = []
    for b in blocks:
        te = np.isin(trial, b)
        trn = ~te
        sets = {}
        for nm, sel in (('A', tr_state), ('N', ~tr_state)):
            sets[f'tr{nm}'] = trn & sel
            sets[f'te{nm}'] = te & sel
        # equalise sizes within the fold
        n_tr = min(sets['trA'].sum(), sets['trN'].sum())
        n_te = min(sets['teA'].sum(), sets['teN'].sum())
        if n_tr < 150 or n_te < 30:
            continue
        n_tr_used.append(n_tr)
        def sub(mask, n):
            idx = np.where(mask)[0]
            return rng.choice(idx, n, replace=False)
        iA, iN = sub(sets['trA'], n_tr), sub(sets['trN'], n_tr)
        jA, jN = sub(sets['teA'], n_te), sub(sets['teN'], n_te)
        fA = tuning(counts[iA], pbin[iA])
        fN = tuning(counts[iN], pbin[iN])
        for key, f, j in (('AA', fA, jA), ('AN', fA, jN),
                          ('NA', fN, jA), ('NN', fN, jN)):
            dec, _ = decode(counts[j], f)
            res[key].append((circ_err_cm(dec, pbin[j]), dec, pbin[j]))
    if not res['AA']:
        return None
    out = {}
    for k, v in res.items():
        err = np.concatenate([x[0] for x in v])
        dec = np.concatenate([x[1] for x in v]); tru = np.concatenate([x[2] for x in v])
        out[f'err_{k}'] = float(np.median(err))
        out[f'merr_{k}'] = float(np.mean(err))      # median is chunky on 2 cm bins
        out[f'acc20_{k}'] = float(np.mean(err <= 20))
        out[f'cc_{k}'] = float(circ_corr(dec, tru))
    out['n_train_bins'] = int(np.mean(n_tr_used))
    return out


def run_within_across(D, cols, rng):
    """Is a non-anchored map coherent within a run but drifting between runs?

    N->N pools non-anchored trials from the whole session, so if the map drifts
    between runs it fails even when every run is internally perfect. Decoding a
    held-out trial from OTHER TRIALS IN ITS OWN RUN separates those two.
    """
    counts = D['counts'][:, cols]
    if counts.shape[1] < MIN_CELL:
        return None
    pbin, trial, state = D['pbin'], D['trial'], D['state']
    tr_state = state[trial - 1]
    counts = rate_match(counts, tr_state, rng)
    tr_ids = np.array(sorted(np.unique(trial)))
    st = state[tr_ids - 1]
    # contiguous runs of constant state
    runs, cur = [], [tr_ids[0]]
    for a, b in zip(tr_ids[:-1], tr_ids[1:]):
        if st[list(tr_ids).index(b)] == st[list(tr_ids).index(a)] and b == a + 1:
            cur.append(b)
        else:
            runs.append(cur); cur = [b]
    runs.append(cur)
    out = {}
    for nm, want in (('A', True), ('N', False)):
        errs = []
        for r in runs:
            if len(r) < 4 or st[list(tr_ids).index(r[0])] != want:
                continue
            for held in r:
                tr_m = np.isin(trial, [x for x in r if x != held])
                te_m = trial == held
                if tr_m.sum() < 120 or te_m.sum() < 15:
                    continue
                f = tuning(counts[tr_m], pbin[tr_m])
                dec, _ = decode(counts[te_m], f)
                errs.append(circ_err_cm(dec, pbin[te_m]))
        if errs:
            e = np.concatenate(errs)
            out[f'within_run_err_{nm}'] = float(np.median(e))
            out[f'within_run_merr_{nm}'] = float(np.mean(e))
            out[f'within_run_n_{nm}'] = int(len(errs))
    return out


def run_condition(D, cols, rng, field, values):
    """Decode within each state, split further by trial type or outcome."""
    counts = D['counts'][:, cols]
    if counts.shape[1] < MIN_CELL:
        return {}
    pbin, trial, state = D['pbin'], D['trial'], D['state']
    tr_state = state[trial - 1]
    counts = rate_match(counts, tr_state, rng)
    T = D['trials']
    lut = dict(zip(T.number.astype(int), T[field].astype(str)))
    tval = np.array([lut.get(t, '') for t in trial])
    out = {}
    for v in values:
        for nm, want in (('A', True), ('N', False)):
            m = (tval == v) & (tr_state == want)
            if m.sum() < 200:
                continue
            idx = np.where(m)[0]
            rng.shuffle(idx)
            half = len(idx) // 2
            f = tuning(counts[idx[:half]], pbin[idx[:half]])
            dec, _ = decode(counts[idx[half:]], f)
            _e = circ_err_cm(dec, pbin[idx[half:]])
            out[f'err_{field}_{v}_{nm}'] = float(np.median(_e))
            out[f'merr_{field}_{v}_{nm}'] = float(np.mean(_e))
            out[f'n_{field}_{v}_{nm}'] = int(m.sum())
    return out
