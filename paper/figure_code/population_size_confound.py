"""Draw session-size diagnostics from the saved validity table."""
from spatial_manifolds.common import paths as _paths
from spatial_manifolds.common.config import file_path as _configured_file
from spatial_manifolds.anchoring.classifier import ANCH_COLOR, NONANCH_COLOR
import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FIGPATH = str(_paths.WORK_ROOT)
folder = str(_paths.WORK_ROOT) + _configured_file('all_sessions_rasters')
from pathlib import Path
validity_df = pd.read_csv(Path(folder) / _configured_file('session_validity_summary_csv'))
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
for ax, col, xlabel in zip(axes, ['n_cells', 'n_trials'], ['n cells', 'n trials']):
    ax.scatter(validity_df[col], validity_df['z'], s=15,
               color=np.where(validity_df['valid_p05'], ANCH_COLOR, NONANCH_COLOR), alpha=0.7)
    ax.axhline(0, color='grey', linewidth=0.7, linestyle='--')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('z-score (log scale)')
    ax.set_yscale('symlog')
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('Does session size explain population-structure significance?', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIGPATH, _configured_file("session_validity_size_confound_pdf")), dpi=200, bbox_inches='tight')
plt.show()

