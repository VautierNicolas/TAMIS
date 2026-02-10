import numpy as np

def compute_max(windowed_data):
    """Computes the maximum value for each window."""
    return np.max(windowed_data, axis=1)
