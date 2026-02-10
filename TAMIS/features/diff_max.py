import numpy as np

def compute_diff_max(windowed_data):
    """Computes the maximum difference between consecutive values for each window."""
    return np.max(np.diff(windowed_data, axis=1), axis=1)
