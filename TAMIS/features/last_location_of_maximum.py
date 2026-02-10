import numpy as np

def compute_last_location_of_maximum(windowed_data):
    """
    For each window, returns the relative last location of the maximum value.
    """
    def last_location(x):
        x = np.asarray(x)
        return 1.0 - np.argmax(x[::-1]) / len(x) if len(x) > 0 else np.nan
        
    return np.apply_along_axis(last_location, axis=1, arr=windowed_data)
