import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def spectral_entropy_sliding(
    x: np.ndarray,
    window: int,
    bins: int = 100,
    step: int = 1,
    detrend: bool = True,
    apply_hann: bool = True,
    nan_policy: str = "propagate",  # "propagate" -> NaN if the window contains NaNs; "fill_zero" -> replaces NaN with 0
    normalize: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Computes Fourier (Shannon) entropy over sliding windows, with the spectrum
    grouped into 'bins' bands.
    Returns an array of size n_windows (normalized to [0,1] if normalize=True).
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if window <= 0:
        raise ValueError("window must be an integer > 0.")
    if n < window:
        return np.array([], dtype=float)

    # Sliding windows (using stride, no massive copy)
    W = sliding_window_view(x, window)[::step]  # shape: (n_windows, window)
    n_windows = W.shape[0]

    # NaN handling
    has_nan = np.isnan(W).any(axis=1)
    if nan_policy == "propagate":
        # we compute by replacing with 0 for the FFT, then restore NaN at the end
        W_proc = np.where(np.isnan(W), 0.0, W)
    elif nan_policy == "fill_zero":
        W_proc = np.where(np.isnan(W), 0.0, W)
    else:
        raise ValueError("nan_policy must be 'propagate' or 'fill_zero'.")

    # Detrend (removes the mean) and Hann window (optional) — vectorized
    if detrend:
        W_proc = W_proc - W_proc.mean(axis=1, keepdims=True)
    if apply_hann:
        hann = np.hanning(window)
        W_proc = W_proc * hann

    # Power spectrum (rfft for real input)
    SPEC = np.fft.rfft(W_proc, axis=1)
    PSD = (np.abs(SPEC) ** 2)  # shape: (n_windows, n_freq)
    n_freq = PSD.shape[1]

    # Effective number of bands = min(bins, n_freq)
    M = int(min(bins, n_freq))
    if M <= 1:
        # Degenerate case (windows are too short)
        out = np.zeros(n_windows, dtype=float)
        if nan_policy == "propagate":
            out[has_nan] = np.nan
        return out

    # Group into M bands by uniform slicing of the frequency axis
    edges = np.linspace(0, n_freq, M + 1, dtype=int)  # index edges
    # np.add.reduceat: sums PSD[:, edges[i]:edges[i+1]] for each i
    band_power = np.add.reduceat(PSD, edges[:-1], axis=1)  # shape: (n_windows, M)

    # Probability distribution per band
    denom = band_power.sum(axis=1, keepdims=True) + eps
    p = band_power / denom

    # Shannon entropy (in nats), normalized if requested
    H = -(p * (np.log(p + eps))).sum(axis=1)
    if normalize:
        H = H / np.log(M)  # -> results in [0,1]

    # Propagate NaNs if requested
    if nan_policy == "propagate":
        H[has_nan] = np.nan

    return H