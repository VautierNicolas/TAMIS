import numpy as np
from scipy import stats

def compute_kde_series(x, nan_policy: str = "propagate"):
    """
    Computes an anomaly score for a 1D series based on Kernel Density Estimation (KDE).

    Parameters
    ----------
    x : array-like (1D)
        A series of float values, which may contain NaNs.
    nan_policy : {"propagate", "zero"}, optional
        - "propagate": returns NaN for corresponding NaN inputs.
        - "zero": returns 0 for corresponding NaN inputs.
        Defaults to "propagate".

    Returns
    -------
    scores : np.ndarray (1D)
        The anomaly score for each point in the series.
    """
    x = np.asarray(x, dtype=float)
    n_total = x.size

    scores_out = np.zeros(n_total, dtype=float)

    valid_mask = ~np.isnan(x)
    if not np.any(valid_mask):
        if nan_policy == "propagate":
            return np.full(n_total, np.nan)
        return scores_out

    xv = x[valid_mask]

    if np.unique(xv).size == 1:
        # If all values are the same, density is uniform, so anomaly score is 0.
        score_v = np.full(len(xv), 0.0)
    else:
        # Use Scott's rule for bandwidth selection.
        bw = "scott"
        kde = stats.gaussian_kde(xv, bw_method=bw)
        # The score is inversely related to the probability density.
        score_v = 1 - kde.pdf(xv) * np.std(xv)

    # Place the computed scores back into the original array structure.
    scores_out[valid_mask] = score_v

    # Handle NaN values according to the specified policy.
    if nan_policy == "propagate":
        scores_out[~valid_mask] = np.nan
    else:
        scores_out[~valid_mask] = 0.0

    return scores_out