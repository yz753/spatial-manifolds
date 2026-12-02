"""Preserve original atlas regions before any rule-based relabelling."""

from spatial_manifolds.common.config import file_path as _configured_file
import pandas as pd
from spatial_manifolds.common import paths
def main():
    path=paths.DATA_ROOT/_configured_file('cell_classifications_v2_csv_2')
    table=pd.read_csv(path)
    if 'brain_region_atlas' not in table:
        table['brain_region_atlas']=table.brain_region
    table.to_csv(path,index=False)
if __name__=='__main__':
    main()
