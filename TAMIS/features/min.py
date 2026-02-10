import numpy as np

def compute_min(windowed_data):
    """Computes the minimum value for each window."""
    return np.min(windowed_data, axis=1)
