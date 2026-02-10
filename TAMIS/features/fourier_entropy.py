import numpy as np

def compute_fourier_entropy(windowed_data, bins=100, normalize=True, eps=1e-12):
    """
    Computes the spectral entropy for each window.
    """
    def spectral_entropy(data):
        data = np.asarray(data, dtype=float).ravel()
        data = data - data.mean()
        data = data * np.hanning(len(data))
        spec = np.fft.rfft(data)
        psd = np.abs(spec) ** 2
        n_freq = len(psd)
        M = int(min(bins, n_freq))
        if M <= 1:
            return 0
        edges = np.linspace(0, n_freq, M + 1, dtype=int)
        band_power = np.add.reduceat(psd, edges[:-1])
        denom = band_power.sum() + eps
        p = band_power / denom
        H = -(p * (np.log(p + eps))).sum()
        if normalize:
            H = H / np.log(M)
        return H

    return np.apply_along_axis(spectral_entropy, axis=1, arr=windowed_data)
