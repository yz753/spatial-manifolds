"""Relate fast-gamma amplitude to position-decoding error within non-anchored trials."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import glob
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from spatial_manifolds.lfp.session import LFP_ROOT  # noqa
from spatial_manifolds.decoding.decoder import FIG, circ_err_cm, decode, tuning, wilcoxon
import matplotlib.pyplot as plt
from spatial_manifolds.lfp.gamma_decoding import GAMMA, gamma_env, partial_r, session

warnings.filterwarnings('ignore')

ROOT = str(_paths.REPO_ROOT)

FIG = str(_paths.WORK_ROOT)

OUT_CSV = _configured_file('lfp_gamma_vs_decode_error_csv', root=_paths.DATA_ROOT)

def main():
    sess = sorted(glob.glob(_configured_file('m_d_vr', root=LFP_ROOT)))
    if not sess:
        raise SystemExit(
            f'no sessions under {LFP_ROOT} -- mount the LFP volume. The '
            'behaviour and spikes are read from elsewhere and are available, '
            'but this test needs the field potential.')
    print(f'{len(sess)} LFP sessions')
    rows = []
    for d in sess:
        mo = int(d.split(_configured_file('m'))[1].split('/')[0])
        dy = int(d.split(_configured_file('d'))[1].split('/')[0])
        try:
            S = session(mo, dy)
        except Exception as e:
            print(f'  ! M{mo}D{dy}: {type(e).__name__}: {e}', flush=True)
            raise  # Unexpected failures must not silently change the cohort.
        if S is None or S['state'].sum() < 50 or (~S['state']).sum() < 50:
            continue
        E = gamma_env(mo, dy, S['t'])
        if E is None:
            continue
        # tuning curves from ANCHORED bins define the task frame
        f_tc = tuning(S['counts'][S['state']], S['pbin'][S['state']])
        dec, _ = decode(S['counts'], f_tc)
        err = circ_err_cm(dec, S['pbin'])
        st = S['state']
        rec = dict(mouse=mo, day=dy, n_non=int((~st).sum()),
                   n_anch=int(st.sum()), err_non=float(err[~st].mean()),
                   err_anch=float(err[st].mean()))
        for nmb, _, _ in GAMMA:
            for tag, m in (('non', ~st), ('anch', st)):
                r, p = partial_r(E[nmb][m], err[m], S['spd'][m], S['pbin'][m])
                rec[f'r_{nmb}_{tag}'] = r
        rows.append(rec)
        print(f'  M{mo}D{dy}: {rec["n_non"]:4d} non-anchored bins, '
              f'err {rec["err_non"]:5.1f} cm, '
              f'fast r={rec["r_fast_non"]:+.3f} slow r={rec["r_slow_non"]:+.3f}',
              flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT_CSV, index=False)
    print(f'wrote {OUT_CSV}')

if __name__ == '__main__':
    main()
