import numpy as np

def compute_ashes_score(feature_series):
    """
    Computes the anomaly score based on the ASHES algorithm.
    """
    x = np.asarray(feature_series, dtype=float)
    scores_out = np.full(x.shape, np.nan)
    valid_mask = ~np.isnan(x)

    if not np.any(valid_mask):
        return scores_out

    xv = x[valid_mask]
    n = xv.size

    if n <= 2:
        scores_out[valid_mask] = 0.0
        return scores_out

    order = np.argsort(xv, kind="mergesort")
    sv = xv[order]
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)

    le = np.searchsorted(sv, xv, side="right")
    ge = n - np.searchsorted(sv, xv, side="left")
    K = np.minimum(le, ge).astype(int)
    m = n - 1

    t_min = K
    idx_min_full = np.clip(t_min, 0, n - 1)
    t_max = m - K
    idx_max_full = np.clip(t_max, 0, n - 1)

    min_end = sv[idx_min_full]
    max_end = sv[idx_max_full]

    max_test = np.maximum(xv, max_end)
    min_test = np.minimum(xv, min_end)
    denom = max_test - min_test
    num = max_end - min_end

    detection = np.divide(num, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)
    powK = np.power(0.5, K, dtype=float)
    score_v = np.where(denom <= 0, 0.0, (2.0 * powK) - (detection * powK))
    
    scores_out[valid_mask] = score_v
    return scores_out
