import numpy as np

def benford_correlation_sliding(x: np.ndarray, window: int) -> np.ndarray:
    """
    Calculate, for each sliding window of size `window`, the Pearson correlation
    between the empirical distribution of the first significant digits (1..9) of the window
    and Benford's theoretical distribution p(d) = log10(1 + 1/d).

    Parameters
    ----------
    x : np.ndarray (1D)
        Numeric series. NaNs and zeros are ignored (they do not contribute to frequencies).
    window : int >= 1
        Sliding window size.

    Returns
    ------
    corr : np.ndarray (1D float)
        Array of length len(x) containing the Benford correlation per window.
        Positions outside the window and windows with no valid values receive np.nan.

    Notes
    -----
    - The absolute value is used to extract the first significant digit.
    - Extracting the first digit of a scalar v>0:
        k = floor(log10(v)); y = v / 10**k in [1,10) ; first_digit = floor(y) in {1..9}.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if window < 1:
        raise ValueError("window must be >= 1")
    if n == 0:
        return np.array([], dtype=float)
    if window > n:
        return np.full(n, np.nan, dtype=float)

    # Valid values mask (not NaN and not equal to 0)
    valid = (~np.isnan(x)) & (x != 0)

    # Extracting the first significant digit for valid values
    fd = np.zeros(n, dtype=np.int8)  # 0 for invalid; 1..9 for valid
    xv = np.abs(x[valid])
    logs = np.log10(xv)
    k = np.floor(logs)
    y = xv / (10 ** k)
    y = np.clip(y, 1.0, 9.999999)            # Avoid y==10 due to numerical error
    fd_valid = np.floor(y).astype(np.int8)    # 1..9
    fd[valid] = fd_valid

    # Binary indicators for each digit 1..9
    indicators = np.zeros((9, n), dtype=np.float64)
    for d in range(1, 10):
        indicators[d - 1] = (fd == d)

    # Sliding sums by digit via convolution
    kernel = np.ones(window, dtype=np.float64)
    counts_per_d = np.stack([
        np.convolve(indicators[d], kernel, mode='valid') for d in range(9)
    ], axis=0)  # (9, n-window+1)

    # Total number of valid values per window
    counts_valid = counts_per_d.sum(axis=0)  # (m,)

    # Frequencies observed per window (9, m)
    with np.errstate(divide='ignore', invalid='ignore'):
        freqs = counts_per_d / counts_valid

    # Benford's Law
    d = np.arange(1, 10, dtype=np.float64)
    p_benford = np.log10(1.0 + 1.0 / d)

    # Pearson correlation between freqs[:, j] and p_benford (vectorized)
    pb_centered = p_benford - p_benford.mean()
    norm_pb = np.sqrt(np.sum(pb_centered ** 2))

    freqs_mean = np.nanmean(freqs, axis=0)       # (m,)
    freqs_centered = freqs - freqs_mean          # (9, m)

    num = np.nansum(freqs_centered * pb_centered[:, None], axis=0)         # (m,)
    den = np.sqrt(np.nansum(freqs_centered ** 2, axis=0)) * norm_pb        # (m,)

    with np.errstate(divide='ignore', invalid='ignore'):
        corr_valid = num / den

    # Correlation undefined if 0 valid value or zero variance
    corr_valid[(counts_valid == 0) | (~np.isfinite(corr_valid))] = np.nan

    return corr_valid
