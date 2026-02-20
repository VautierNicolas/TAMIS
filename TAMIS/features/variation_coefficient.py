import numpy as np

def variation_coefficient(x):
    """
    Calculates the coefficient of variation for each window in a 2D array.
    The coefficient of variation is the ratio of the standard deviation to the mean.

    :param x: A 2D numpy array where each row is a time series window.
    :type x: numpy.ndarray
    :return: A 1D array containing the coefficient of variation for each window.
    :rtype: numpy.ndarray
    """

    # x: 2D ndarray (n_windows, window_size)
    mean = x.mean(axis=1)
    std = x.std(axis=1, ddof=0)  # ddof=1 if you want the sample standard deviation

    cv = np.empty_like(std)
    cv.fill(np.nan)  # default to NaN
    mask_nonzero = mean != 0
    cv[mask_nonzero] = std[mask_nonzero] / np.abs(mean[mask_nonzero])
    return cv
