"""Explicit inclusion policy for paper labels; distinct from general QC curation."""
import numpy as np

def paper_inclusion(table, classes=('GC', 'NGS', 'NS'), region='ENTm'):
    mask = table.cell_class_of1.isin(classes)
    if region is not None:
        mask &= table.brain_region.fillna('').astype(str).str.startswith(region)
    return mask

def isi_exclusion(vr_ratio, of_ratio, threshold=10.):
    return (np.asarray(vr_ratio) > threshold) | (np.asarray(of_ratio) > threshold)
