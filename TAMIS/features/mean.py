import numpy as np

def compute_mean(windowed_data):
    """Computes the mean for each window."""
    return np.mean(windowed_data, axis=1)
