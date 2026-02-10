import numpy as np

def compute_amplitude(windowed_data):
    """Computes the amplitude (max - min) for each window."""
    return np.max(windowed_data, axis=1) - np.min(windowed_data, axis=1)
