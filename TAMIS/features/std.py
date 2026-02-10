import numpy as np

def compute_std(windowed_data):
    """Computes the standard deviation for each window."""
    return np.std(windowed_data, axis=1)
