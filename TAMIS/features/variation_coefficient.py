import numpy as np

def compute_variation_coefficient(windowed_data):
    """
    For each window, returns the variation coefficient (std/mean).
    """
    mean = np.mean(windowed_data, axis=1)
    std = np.std(windowed_data, axis=1)
    
    # To avoid division by zero
    # Create an array of NaNs and fill it where mean is not zero
    cv = np.full(mean.shape, np.nan)
    mask = mean != 0
    cv[mask] = std[mask] / np.abs(mean[mask])
    
    return cv
