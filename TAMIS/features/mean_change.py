import numpy as np

def compute_mean_change(windowed_data):
    """
    Computes the mean change for each window.
    """
    def mean_change(x):
        x = np.asarray(x)
        return (x[-1] - x[0]) / (len(x) - 1) if len(x) > 1 else np.nan
        
    return np.apply_along_axis(mean_change, axis=1, arr=windowed_data)
