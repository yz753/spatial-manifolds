"""Estimate the VIS-MEC boundary using LFP spectral clustering and depth segmentation."""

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
