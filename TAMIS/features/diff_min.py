import numpy as np

def compute_diff_min(windowed_data):
    """Computes the minimum difference between consecutive values for each window."""
    return np.min(np.diff(windowed_data, axis=1), axis=1)
