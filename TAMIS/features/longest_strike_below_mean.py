import numpy as np

def compute_longest_strike_below_mean(windowed_data):
    """
    For each window, returns the length of the longest consecutive subsequence that is smaller than the mean.
    This is a vectorized implementation.
    """
    # Calculate the mean for each window (row)
    means = np.mean(windowed_data, axis=1, keepdims=True)
    
    # Create a boolean matrix where True indicates the value is below the window's mean
    below_mean = windowed_data < means
    
    # This vectorized approach calculates the length of consecutive True sequences
    padded = np.pad(below_mean, ((0, 0), (1, 1)), 'constant', constant_values=False)
    diffs = np.diff(padded.astype(int), axis=1)
    starts = np.where(diffs == 1)
    ends = np.where(diffs == -1)
    
    max_strikes = np.zeros(windowed_data.shape[0])
    for i in range(windowed_data.shape[0]):
        row_starts = starts[1][starts[0] == i]
        row_ends = ends[1][ends[0] == i]
        if row_starts.size > 0:
            max_strikes[i] = np.max(row_ends - row_starts)
            
    return max_strikes
