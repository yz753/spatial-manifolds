"""Extract per-trial theta amplitude and instantaneous frequency with anchoring labels."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import os, time, warnings
import h5py, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
from scipy.signal import welch, butter, filtfilt
import pynapple as nap
from spatial_manifolds.lfp.session import LFP_ROOT, FS, mec_groups, speed_matched, vr_paths, clip_trials                       # noqa

OUT = str(_paths.DATA_ROOT) + _configured_file('lfp')
BP = butter(3, [6 / (FS / 2), 10 / (FS / 2)], btype='band')


def run_session(mo, dy, rng):
    lf = _configured_file('m_mouse_d_day_vr_sub_m_mouse_ses_d_day_typ_vr_beh_nwb', root=LFP_ROOT, mouse=mo, day=dy)
    if not os.path.exists(lf):
        return None
    f = h5py.File(lf, 'r')
    if 'processing/ecephys/LFP/lfp/data' not in f:
        f.close(); return None
    names = [n.decode() for n in f['general/extracellular_ephys/electrodes/channel_name'][:]]
    M = mec_groups(mo, dy, names)
    if len(M) < 4:
        f.close(); return None
    bp_, cp = vr_paths(mo, dy)
    beh = nap.load_file(bp_); clusters = nap.load_file(cp)
    trials, orig = clip_trials(beh['trials'].as_dataframe(), clusters)
    # Use current population-state labels independently of eye-data availability.
    T = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('population_state_anchoring_trials_csv_2'))
    st = T[(T.mouse == mo) & (T.day == dy)]
    if not len(st):
        f.close(); return None
    state = dict(zip(st.trial.astype(int), st.frac_anch > 0.5))

    cols = M.g.values
    rc = np.sort(cols); back = np.array([int(np.where(rc == c)[0][0]) for c in cols])
    L = f['processing/ecephys/LFP/lfp/data'][:, rc][:, back]
    PH = f['processing/ecephys/Processed/theta/data'][:, rc][:, back]
    f.close()
    n = L.shape[0]
    t = np.arange(n) / FS
    S = beh['S']
    spd = np.asarray(S.values)[np.searchsorted(np.asarray(S.index), t).clip(0, len(S) - 1)]
    run = spd >= 3.0

    # Use local wrapped phase differences for instantaneous frequency;
    # np.unwrap would propagate NaNs beyond a gap.
    d = np.diff(PH, axis=0)
    d = (d + np.pi) % (2 * np.pi) - np.pi            # to [-pi, pi]
    inst = d * FS / (2 * np.pi)
    inst = np.vstack([inst[:1], inst])
    inst[(inst < 2) | (inst > 20)] = np.nan          # physiologically impossible
    filt = filtfilt(*BP, L, axis=0)

    rows = []
    for _, tr in trials.iterrows():
        u = int(tr.number)
        if u not in state:
            continue
        m = (t >= tr.start) & (t <= tr.end) & run
        if m.sum() < FS:
            continue
        fr, P = welch(L[m], fs=FS, nperseg=512, axis=0)
        sel = (fr >= 4) & (fr < 15)
        peak = fr[sel][np.argmax(P[sel], axis=0)]
        rows.append(dict(mouse=mo, day=dy, trial=u, anch=bool(state[u]),
                         speed=float(spd[m].mean()),
                         peak_hz=float(np.nanmean(peak)),
                         inst_hz=float(np.nanmedian(inst[m])),
                         amp=float(np.sqrt(np.nanmean(filt[m] ** 2)))))
    R = pd.DataFrame(rows)
    if not len(R):
        return None
    R['z_amp'] = (R.amp - R.amp.mean()) / R.amp.std()
    # Retain single-state sessions as unmatched rather than dropping their trial data.
    km = speed_matched(R.speed.values, R.anch.values, rng)
    R['speed_matched'] = False
    if len(km):
        R.loc[R.index[km], 'speed_matched'] = True
    return R


if __name__ == '__main__':
    T = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('population_state_anchoring_trials_csv_2'))
    sess = sorted(set(zip(T.mouse, T.day)))
    out, t0 = [], time.time()
    for k, (mo, dy) in enumerate(sess, 1):
        rng = np.random.default_rng(abs(hash((mo, dy))) % 2**32)
        try:
            R = run_session(int(mo), int(dy), rng)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True); raise  # Unexpected failures must not silently change the cohort.
        if R is None:
            continue
        out.append(R)
        if k % 10 == 0:
            print(f'[{k}/{len(sess)}] {time.time()-t0:.0f}s', flush=True)
    A = pd.concat(out, ignore_index=True)
    A.to_csv(_configured_file('theta_frequency_csv', root=OUT), index=False)
    print(f'\n{len(A)} trials from {A.groupby(["mouse","day"]).ngroups} sessions')
