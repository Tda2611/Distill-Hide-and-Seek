"""Correlation-based feature grouping for group-level Hide&Seek (numpy/scipy only)."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def make_groups(x, thr=0.7, min_groups=4):
    """Group the columns of x by absolute correlation (label-free).

    Average-linkage clustering on 1 - |corr|, cut so that columns in a group are
    correlated at about `thr` or more.  If that leaves fewer than `min_groups`
    groups (e.g. every pair is strongly correlated, so selection would be
    meaningless), the threshold is raised in steps of 0.01 until there are
    `min_groups` groups.  Returns a list of column-index lists, sorted by their
    first column, and the threshold actually used.
    """
    d = x.shape[1]
    min_groups = min(min_groups, d)
    C = np.abs(np.corrcoef(x, rowvar=False))
    dist = np.clip(1.0 - C, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method='average')
    t = thr
    while True:
        labels = fcluster(Z, t=1.0 - t, criterion='distance')
        if len(set(labels)) >= min_groups or t >= 0.999:
            break
        t = min(0.999, t + 0.01)
    groups = [sorted(np.flatnonzero(labels == lab).tolist()) for lab in sorted(set(labels))]
    groups.sort(key=lambda g: g[0])
    return groups, float(t)
