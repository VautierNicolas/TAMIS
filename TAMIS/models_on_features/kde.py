import numpy as np
from scipy import stats

def compute_kde_score(feature_series):
    """
    Computes the anomaly score based on Kernel Density Estimation.
    """
    feature_series = np.asarray(feature_series, dtype=float)
    valid_mask = ~np.isnan(feature_series)
    scores_out = np.full(feature_series.shape, np.nan)

    if not np.any(valid_mask):
        return scores_out

    valid_series = feature_series[valid_mask]

    if np.unique(valid_series).size <= 1:
        scores_out[valid_mask] = 0.0
    else:
        kde = stats.gaussian_kde(valid_series, bw_method="scott")
        scores_out[valid_mask] = 1 - kde.pdf(valid_series) * np.std(valid_series)
        
    return scores_out
