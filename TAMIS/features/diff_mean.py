import numpy as np

def compute_diff_mean(windowed_data):
    """Computes the mean of the differences between consecutive values for each window."""
    return np.mean(np.diff(windowed_data, axis=1), axis=1)
