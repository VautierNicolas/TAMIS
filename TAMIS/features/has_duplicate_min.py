import numpy as np
import pandas as pd

def has_duplicate_min(x):
    """
    Checks if the minimum value in a time series is observed more than once.

    :param x: The time series to calculate the feature for.
    :type x: numpy.ndarray or pandas.Series
    :return: A boolean value indicating if the minimum value is duplicated.
    :rtype: bool
    """
    if not isinstance(x, (np.ndarray, pd.Series)):
        x = np.asarray(x)
    return np.sum(x == np.min(x)) >= 2
