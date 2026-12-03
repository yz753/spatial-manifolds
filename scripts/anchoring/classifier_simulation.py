"""Generate classifier-validation simulations and caches."""
from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.ndimage import median_filter
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

from spatial_manifolds.anchoring.classifier import ANCH_COLOR, MIN_ACTIVITY, NONANCH_COLOR, _mean_corr, null_mean_corr, smooth_nanaware, trial_cluster_labels

SIMDIR = str(_paths.DATA_ROOT) + _configured_file('classifier_sim')
FIG = str(_paths.WORK_ROOT)
OUT = _configured_file("fig1_supp_classifier_pdf", root=FIG)
os.makedirs(SIMDIR, exist_ok=True)
CLF_CACHE = _configured_file('classifier_validation_cache_npz', root=SIMDIR)
GATE_CACHE = _configured_file('classifier_gate_sweep_cache_npz', root=SIMDIR)

# ============================ the simulation ===================================
TRACK_CM, BS_CM = 200., 2.
X = np.arange(BS_CM / 2, TRACK_CM, BS_CM)       # bin centres, 100 bins
N_BINS = len(X)
SPACING = np.array([42., 59., 83., 116.])        # module spacings (cm), ratio ~1.4
N_UNITS = 500
DWELL = BS_CM / 30.                              # s per bin at 30 cm/s
JITTER_CM = 2.5                                  # anchored trials: field jitter
MODULE_C = ['0.2', '#a6761d', '#e6ab02', '0.6']             # no red or blue: those are cell types

_r = np.random.default_rng(7)
MODULE = _r.integers(0, len(SPACING), N_UNITS)
PERIOD = SPACING[MODULE] * _r.uniform(1., 1.4, N_UNITS)
PHASE0 = _r.uniform(0, 1, N_UNITS) * PERIOD
PEAK = np.exp(_r.normal(np.log(10.), .5, N_UNITS))           # Hz
FIELD_AMP = np.exp(_r.normal(0, .35, (N_UNITS, 12)))         # per-field amplitude


def rate(u, shift):
    """Cell u's expected rate (Hz) along the track with its fields moved by shift cm."""
    sig = .11 * PERIOD[u]
    k = np.arange(-2, 10)
    c = PHASE0[u] + shift + k * PERIOD[u]
    f = (FIELD_AMP[u][:, None] * np.exp(-(X[None, :] - c[:, None]) ** 2 / (2 * sig ** 2))).sum(0)
    return .3 + .03 * PEAK[u] + PEAK[u] * f


def simulate(units, states, rng):
    """Return rate maps (units, trials, bins) and offsets (trials, modules).
    Non-anchored trials redraw offsets shared by cells in each module."""
    states = np.asarray(states)
    nt = len(states)
    off = np.where(states[:, None] == 1, rng.normal(0, JITTER_CM, (nt, len(SPACING))),
                   rng.uniform(0, 1, (nt, len(SPACING))) * SPACING[None, :])
    dwell = DWELL * rng.uniform(.8, 1.25, nt)                 # running speed per trial
    gain = np.exp(rng.normal(0, .25, (len(units), nt)))       # trial-to-trial rate
    tc = np.empty((len(units), nt, N_BINS))
    for i, u in enumerate(units):
        for t in range(nt):
            lam = rate(u, off[t, MODULE[u]]) * gain[i, t] * dwell[t]
            tc[i, t] = rng.poisson(lam) / dwell[t]
    return tc, off


N_A1, N_C, N_A2 = 35, 30, 35
TRUTH = np.r_[np.ones(N_A1), np.zeros(N_C), np.ones(N_A2)].astype(int)
N_TRIALS = len(TRUTH)
T1, T2 = N_A1, N_A1 + N_C                       # anchoring lost, restored
TC, OFFSET = simulate(np.arange(N_UNITS), TRUTH, np.random.default_rng(11))

MEDFILT = 5                                     # the pipeline's value
GRID_C = '#d95f02'                              # the gate and the null


# ============================ classification ===================================
def _acc(lab, truth):
    ok = ~np.isnan(lab).any(axis=1)
    acc = np.full(lab.shape[0], np.nan)
    acc[ok] = (lab[ok] == truth[None, :]).mean(axis=1)
    return acc, ok


def classify_all(tc, tag=''):
    """Return median-filtered and unfiltered labels; filter after gating."""
    n = tc.shape[0]
    nf = np.full(tc.shape[:2], np.nan)
    t0 = time.time()
    for u in range(n):
        nf[u] = trial_cluster_labels(tc[u], medfilt_size=0, nan_aware=True)[0]
        if tag and (u + 1) % 100 == 0:
            el = time.time() - t0
            print(f'  {tag} {u + 1}/{n}  {el:.0f}s elapsed', flush=True)
    f = np.vstack([median_filter(r, size=MEDFILT, mode='nearest')
                   if np.isfinite(r).all() else r for r in nf])
    return f, nf


# Sweep non-anchored epoch length across independent sessions; offsets are shared within modules.
KS = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30]
N_SESS, N_PER = 8, 32

if os.path.exists(CLF_CACHE):
    _c = np.load(CLF_CACHE)
    LAB, LAB_NF = _c['lab'], _c['lab_nf']
    D = pd.DataFrame({'k': _c['k'], 'acc': _c['acc_k'], 'recall': _c['recall']})
    print(f'loaded {CLF_CACHE}')
else:
    print(f'classifying {N_UNITS} cells (one pass, both filter settings) ...', flush=True)
    LAB, LAB_NF = classify_all(TC, tag='cells')
    rows = []
    for k in KS:
        truth_k = np.r_[np.ones(N_A1), np.zeros(k), np.ones(N_A2)].astype(int)
        accs, recs = [], []
        for i_ in range(N_SESS):
            r_ = np.random.default_rng(1000 * k + i_)
            tc_k, _ = simulate(r_.choice(N_UNITS, N_PER, replace=False), truth_k, r_)
            lab_k, _ = classify_all(tc_k)
            acc_k, ok_k = _acc(lab_k, truth_k)
            accs += list(acc_k[ok_k])
            recs += list((lab_k[ok_k][:, N_A1:N_A1 + k] == 0).mean(axis=1))
        rec = float(np.mean(recs))
        rows.append(dict(k=k, acc=np.nanmedian(accs), recall=rec))
        print(f'  epoch {k:>2}: median acc {rows[-1]["acc"]:.3f}, recall {rec:.3f}', flush=True)
    D = pd.DataFrame(rows)
    np.savez_compressed(CLF_CACHE, lab=LAB, lab_nf=LAB_NF, k=D.k.values,
                        acc_k=D.acc.values, recall=D.recall.values)
    print(f'wrote {CLF_CACHE}')

ACC, OK = _acc(LAB, TRUTH)
ACC_NF, OK_NF = _acc(LAB_NF, TRUTH)
BOTH = OK & OK_NF

# Compare reported and true anchored fractions using contiguous state blocks.
# Average independent sessions with and without the gate.
N_F = 30
MS = [0, 1, 2, 3, 5, 8, 11, 15, 19, 22, 25, 27, 28, 29, 30]
N_GATE_SESS, N_GATE_PER = 10, 20
N_GATE_UNITS = N_GATE_SESS * N_GATE_PER

if os.path.exists(GATE_CACHE):
    _g = np.load(GATE_CACHE)
    FR_ON, FR_OFF, AC_ON, AC_OFF = (_g['fr_on'], _g['fr_off'], _g['ac_on'], _g['ac_off'])
    print(f'loaded {GATE_CACHE}')
else:
    FR_ON = np.full((len(MS), N_GATE_UNITS), np.nan)
    FR_OFF, AC_ON, AC_OFF = (np.full_like(FR_ON, np.nan) for _ in range(3))
    print(f'gate sweep: {len(MS)} anchored fractions x {N_GATE_UNITS} cells ...', flush=True)
    for i, m in enumerate(MS):
        truth_m = np.r_[np.ones(m), np.zeros(N_F - m)].astype(int)
        tc_m = np.concatenate([
            simulate(r_.choice(N_UNITS, N_GATE_PER, replace=False), truth_m, r_)[0]
            for r_ in (np.random.default_rng(2000 * m + i_) for i_ in range(N_GATE_SESS))])
        for j in range(N_GATE_UNITS):
            for gate, FR, AC in ((True, FR_ON, AC_ON), (False, FR_OFF, AC_OFF)):
                lab = trial_cluster_labels(tc_m[j], medfilt_size=0, nan_aware=True, gate=gate)[0]
                if not np.isfinite(lab).all():
                    continue
                lab = median_filter(lab, size=MEDFILT, mode='nearest')
                FR[i, j] = lab.mean()
                AC[i, j] = (lab == truth_m).mean()
        print(f'  true fraction {m / N_F:.2f}: reported {np.nanmean(FR_ON[i]):.3f} gated, '
              f'{np.nanmean(FR_OFF[i]):.3f} ungated', flush=True)
    np.savez_compressed(GATE_CACHE, fr_on=FR_ON, fr_off=FR_OFF, ac_on=AC_ON,
                        ac_off=AC_OFF, ms=np.array(MS), n_f=N_F)
    print(f'wrote {GATE_CACHE}')

TRUE_FR = np.array(MS) / N_F
ERR_ON = np.nanmean(np.abs(np.nanmean(FR_ON, axis=1) - TRUE_FR))
ERR_OFF = np.nanmean(np.abs(np.nanmean(FR_OFF, axis=1) - TRUE_FR))


def _cm(lab, mask):
    c = confusion_matrix(np.tile(TRUTH, int(mask.sum())),
                         lab[mask].ravel().astype(int), labels=[0, 1])
    return c / c.sum(axis=1, keepdims=True)


CM, CM_F, CM_NF = _cm(LAB, OK), _cm(LAB, BOTH), _cm(LAB_NF, BOTH)

# Compare track segments without median filtering. Black boxes join trial t-1
# and trial t; score against state t, with and without switch-adjacent trials.
SEG_CACHE = _configured_file('classifier_stretch_cache_npz', root=SIMDIR)
_bb = lambda tc: np.concatenate([np.r_[np.full((1, 15), np.nan), tc[:-1, -15:]], tc[:, :15]], axis=1)
STRETCH = {'whole track': lambda tc: tc, 'task region': lambda tc: tc[:, 25:55], 'black box': _bb}
if os.path.exists(SEG_CACHE):
    _s = np.load(SEG_CACHE)
    LAB_ST = {k: _s[k.replace(' ', '_')] for k in STRETCH}
    print(f'loaded {SEG_CACHE}')
else:
    LAB_ST = {}
    for k, f_ in STRETCH.items():
        LAB_ST[k] = (LAB_NF if k == 'whole track' else
                     np.array([trial_cluster_labels(f_(TC[u]), medfilt_size=0, nan_aware=True)[0]
                               for u in range(N_UNITS)]))
        print(f'  classified the {k}', flush=True)
    np.savez_compressed(SEG_CACHE, **{k.replace(' ', '_'): v for k, v in LAB_ST.items()})
    print(f'wrote {SEG_CACHE}')
EDGE = np.zeros(N_TRIALS, bool)
EDGE[[T1 - 1, T1, T2 - 1, T2]] = True                 # the trials either side of a switch
ST_ACC = {}
for k, L_ in LAB_ST.items():
    ok_ = np.isfinite(L_).all(axis=1)
    hit_ = L_[ok_] == TRUTH[None, :]
    ST_ACC[k] = dict(acc=np.median(hit_.mean(1)), acc_in=np.median(hit_[:, ~EDGE].mean(1)),
                     sens=(L_[ok_][:, TRUTH == 1] == 1).mean(),
                     spec=(L_[ok_][:, TRUTH == 0] == 0).mean(), n=int(ok_.sum()),
                     per_cell=hit_.mean(1))

# Decode position against noise-free anchored population templates.
TEMPL = np.array([rate(u, 0.) for u in range(N_UNITS)])          # (units, bins)
TZ = (TEMPL - TEMPL.mean(0)) / TEMPL.std(0)
DECODE_ERR = np.empty(N_TRIALS)
for t in range(N_TRIALS):
    P = np.array([smooth_nanaware(TC[u, t]) for u in range(N_UNITS)])
    PZ = (P - P.mean(0)) / (P.std(0) + 1e-9)
    DECODE_ERR[t] = np.abs(X[np.argmax(PZ.T @ TZ, axis=1)] - X).mean()

# Choose a module-2 example with >=95% accuracy; rank by accuracy, then peak rate.
_cand = [u for u in range(N_UNITS) if OK[u] and ACC[u] >= .95 and MODULE[u] == 1]
EX = int(max(_cand, key=lambda u: (ACC[u], PEAK[u])))
print(f'walkthrough cell: {EX}, module {MODULE[EX] + 1}, period {PERIOD[EX]:.0f} cm, '
      f'peak {PEAK[EX]:.1f} Hz, accuracy {ACC[EX]:.3f}')

raw = TC[EX].astype(float)
sm = np.array([smooth_nanaware(raw[t]) for t in range(N_TRIALS)])
valid = sm.sum(axis=1) > MIN_ACTIVITY
C = np.corrcoef(sm[valid])
mc = _mean_corr(C)
THR = null_mean_corr(sm[valid])
_km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(mc.reshape(-1, 1))
CENT = np.sort(_km.cluster_centers_.ravel())
mc_full = np.full(N_TRIALS, np.nan)
mc_full[valid] = mc
