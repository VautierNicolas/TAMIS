import numpy as np

def compute_sum_reocurring_values(windowed_data):
    """
    For each window, returns the sum of all values that are present more than once.
    """
    def sum_of_reoccurring_values(x):
        unique, counts = np.unique(x, return_counts=True)
        counts[counts < 2] = 0
        counts[counts > 1] = 1
        return np.sum(counts * unique)

    return np.apply_along_axis(sum_of_reoccurring_values, axis=1, arr=windowed_data)
