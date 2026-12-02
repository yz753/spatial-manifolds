"""Cache two-dimensional open-field rate maps from the trained net7 RNN."""

from spatial_manifolds.common.config import file_path as _configured_file


from spatial_manifolds.common import paths as _paths
import sys

import numpy as np
import torch

REPO = str(_paths.REPO_ROOT) + _configured_file('grid_pattern_formation')
sys.path.insert(0, REPO)
from model import RNN
from place_cells import PlaceCells
from trajectory_generator import TrajectoryGenerator
from visualize import compute_ratemaps

NET = str(_paths.DATA_ROOT) + _configured_file('rnn_xgboost_survey_s7_ng1024')
CACHE = str(_paths.DATA_ROOT) + _configured_file('rnn_xgboost_net7_1d_track_sim')
OUT = _configured_file('of_ratemaps_cache_npz', root=CACHE)
RES, N_AVG = 50, 250

DEVICE = ('mps' if torch.backends.mps.is_available()
          else 'cuda' if torch.cuda.is_available() else 'cpu')


class Options:
    pass


o = Options()
o.Np, o.Ng, o.sequence_length, o.batch_size = 512, 1024, 20, 200
o.learning_rate, o.weight_decay = 1e-4, 1e-4
o.place_cell_rf, o.surround_scale = 0.12, 2
o.pc_rf_seed = 55
o.RNN_type, o.activation, o.DoG, o.periodic = 'RNN', 'relu', True, False
o.box_width = o.box_height = 2.2
o.device = DEVICE

pc = PlaceCells(o)
pc.us = torch.tensor(np.load(_configured_file('net_place_cells_npy', NET=NET)),
                     dtype=torch.float32).to(DEVICE)
model = RNN(o, pc).to(DEVICE)
model.load_state_dict(torch.load(f'{NET}/ckpt.pth',
                                 map_location=DEVICE)['model'])
model.eval()
tg = TrajectoryGenerator(o, pc)

gs = np.load(_configured_file('net_multiscale_scores_npz', NET=NET))['grid_scores']
grid_order = np.argsort(gs)[::-1]
# Cache top-grid and near-zero-score units for contrast. Walkthrough units
# keep firing in the blind block, illustrating decorrelation rather than
# classification by the activity floor.
WALKTHROUGH_CANDIDATES = [413, 415, 403, 417, 865, 869]
units = np.concatenate([grid_order[:4], np.argsort(np.abs(gs))[:4],
                        WALKTHROUGH_CANDIDATES]).astype(int)
units = np.unique(units)
print(f'device={DEVICE}; caching {len(units)} units at res={RES}, n_avg={N_AVG}')
print('grid scores:', {int(u): round(float(gs[u]), 3) for u in units})

rm, _, _, _ = compute_ratemaps(model, tg, o, res=RES, n_avg=N_AVG,
                               Ng=len(units), idxs=units)
rm = np.asarray(rm).reshape(len(units), RES, RES)

np.savez_compressed(OUT, ratemaps=rm, units=units, grid_scores=gs[units],
                    res=RES, box_width=o.box_width)
print(f'wrote {OUT}  {rm.shape}')
