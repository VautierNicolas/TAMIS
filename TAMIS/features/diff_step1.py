import numpy as np

def compute_diff_step1(raw_data, sliding_window):
    """
    Computes the difference between the first value of a window and the last value of the previous window.
    """
    # The first value of each window (from the second window onwards)
    a = raw_data[sliding_window:]
    # The last value of each window (from the first window up to the second to last)
    b = raw_data[sliding_window-1:-1]
    
    diff = a - b
    
    # Prepend a NaN for the first window which has no preceding window
    return np.insert(diff, 0, np.nan)
