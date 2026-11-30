"""Two atlas-free ways to find the VIS-MEC boundary along one shank.

1. SPECTRAL CLUSTERING OF CHANNELS. Each LFP channel's full log power spectrum
   (1-300 Hz, Welch on 2 s windows of running only) is z-scored per frequency
   across channels and reduced to 3 PCs. Channels are then split (a) by k-means
   with k = 2 and 3, ignoring depth, and (b) into two contiguous depth segments
   minimising within-segment variance in PC space (the multivariate step). If
   the spectra carry the boundary, (a) labels change at one depth and (b) lands
   there.

2. WAVEFORMS. Every sorted cluster except Bombcell 'noise' (all mua, good and
   non-soma units, curated or not), at its extremum channel's depth, described
   by |amplitude|, peak-to-trough duration, trough half-width, repolarisation
   slope, recovery slope, SNR and firing rate (log where skewed). Profiles are
   running medians over 150 um; the multivariate two-segment split is taken on
   the per-cell z-scored features ordered by depth.

Each split is compared with the atlas border (midway between the deepest VIS
and shallowest MEC channel / cluster). Writes data/lfp/boundary/unsup_M{mo}D{dy}.npz
"""

import warnings
from spatial_manifolds.curation.boundaries import session

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    for mo, dy in [(26, 18), (21, 19)]:
        C, ls, bl, m, W, ws, bw = session(mo, dy)
        print(f'M{mo}D{dy}: atlas border {bl:.0f} um')
        print('   region :', ''.join(r[0] for r in C.region))
        print('   k=2    :', ''.join(str(k) for k in C.k2))
        print('   k=3    :', ''.join(str(k) for k in C.k3))
        print(f'   spectral two-segment split {ls:.0f} um ({ls - bl:+.0f})')
        print(f'   waveforms: {len(m)} clusters; two-segment split {ws:.0f} um ({ws - bw:+.0f} vs border {bw:.0f})')
        for k in W.columns:
            print(f'      {k:24s} VIS median {W[k][m.region == "VIS"].median():.3f}  MEC {W[k][m.region == "MEC"].median():.3f}')
