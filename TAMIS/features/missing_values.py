import numpy as np

def compute_missing_values(windowed_data):
    """Computes the number of missing values for each window."""
    return np.isnan(windowed_data).sum(axis=1)
