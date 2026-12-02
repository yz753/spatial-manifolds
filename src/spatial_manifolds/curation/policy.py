"""Explicit inclusion policy for paper labels; distinct from general QC curation."""

import numpy as np


def isi_exclusion(vr_ratio, of_ratio, threshold=10.0):
    return (np.asarray(vr_ratio) > threshold) | (np.asarray(of_ratio) > threshold)
