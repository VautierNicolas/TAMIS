import numpy as np

def compute_ashes_series(x, nan_policy: str = "propagate"):
    """
    Vectorized implementation of the simplified Min-Max (ASHES) algorithm on a 1D series.

    Parameters
    ----------
    x : array-like (1D)
        Series of float values, may contain NaNs.
    nan_policy : {"propagate", "zero"}, optional
        - "propagate": returns NaN where x[i] is NaN.
        - "zero": returns 0 where x[i] is NaN.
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
    n = xv.size

    # Degenerate case: if the series is too small, we cannot properly exclude extremes.
    if n <= 2:
        if nan_policy == "propagate":
            scores_out[~valid_mask] = np.nan
        return scores_out

    # Stable sort to assign a unique position to each element (useful for duplicates)
    order = np.argsort(xv, kind="mergesort")
    sv = xv[order]  # sorted values
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)  # position (sorted index) of each xv[i]

    # "Full" counts (including the element itself):
    # le = count <= x ; ge = count >= x
    le = np.searchsorted(sv, xv, side="right")
    ge = n - np.searchsorted(sv, xv, side="left")

    # As shown: K (on sample excluding i) = min(le_full, ge_full)
    K = np.minimum(le, ge).astype(int)

    # Size of the "other" sample
    m = n - 1

    # # Original condition from a previous version:
    # # if K > threshold or 2*K+1 >= count_non_nan(sample_excluding_i): return 0
    # invalid = (K > repetition_threshold) | (2 * K + 1 >= m) | (m <= 0)

    # Prepare indices for min_end/max_end (order statistics on "others")
    # - min_end = K-th smallest of others => index (K-1) in the sorted list of others
    # - max_end = K-th largest of others  => index (m-K) in the sorted list of others
    # Then map to indices of the full sorted list by "skipping" the element to be excluded.
    t_min = K
    idx_min_full = t_min  # + (t_min >= pos)  # skips the excluded element if necessary

    t_max = m - K
    idx_max_full = t_max  # + (t_max >= pos)

    # To avoid any issues with invalid inputs (K too large, etc.),
    # we clip, and then overwrite invalid scores with 0 later.
    idx_min_full = np.clip(idx_min_full, 0, n - 1)
    idx_max_full = np.clip(idx_max_full, 0, n - 1)

    min_end = sv[idx_min_full]
    max_end = sv[idx_max_full]

    # Detection calculation (same logic as the original function)
    max_test = np.maximum(xv, max_end)
    min_test = np.minimum(xv, min_end)
    denom = (max_test - min_test)
    num = (max_end - min_end)

    # detection = (max_end - min_end) / (max_test - min_test) ; if denom==0 => 0
    # detection = np.where(denom == 0, 0.0, (max_end - min_end) / denom)
    # Ensure float dtype is used
    detection = np.divide(
        num, denom,
        out=np.zeros_like(denom, dtype=float),  # output value where condition is False
        where=denom != 0  # only divide where denominator is not 0
    )

    # score = 0.5**(K-1) - detection * 0.5**K ; if denom==0 => 0
    powK = np.power(0.5, K, dtype=float)
    score_v = np.where(
        denom <= 0,
        0.0,
        (2.0 * powK) - (detection * powK)  # = 0.5**(K-1) - detection*0.5**K
    )

    # # Apply invalid conditions
    # score_v[invalid] = 0.0

    # Place the results back into the output vector
    scores_out[valid_mask] = score_v

    if nan_policy == "propagate":
        scores_out[~valid_mask] = np.nan
    else:
        scores_out[~valid_mask] = 0.0

    return scores_out