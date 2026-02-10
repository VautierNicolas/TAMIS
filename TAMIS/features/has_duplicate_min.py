import numpy as np

def compute_has_duplicate_min(windowed_data):
    """
    For each window, checks if the minimal value is observed more than once.
    """
    def has_duplicate(x):
        if not isinstance(x, np.ndarray):
            x = np.asarray(x)
        return np.sum(x == np.min(x)) >= 2
        
    return np.apply_along_axis(has_duplicate, axis=1, arr=windowed_data)
