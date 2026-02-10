import numpy as np

def compute_benford_correlation(windowed_data):
    """
    For each window, returns the correlation of the first digit distribution 
    compared to Benford's Law, using a fully vectorized implementation.
    """
    # --- 1. Vectorized First Digit Extraction ---
    # Work with a copy to avoid modifying original data
    data = np.abs(windowed_data)
    
    # Replace zeros and NaNs with 1 to avoid errors in log10. 
    # They don't have a first digit anyway and won't match any digit from 1-9.
    data[data == 0] = 1
    data[np.isnan(data)] = 1
    
    # Mathematical way to get the first digit: d = floor(10^(log10(x) - floor(log10(x))))
    power = np.log10(data)
    first_digits = np.floor(10**(power - np.floor(power))).astype(int)

    # --- 2. Vectorized Distribution Calculation ---
    # Create a 3D matrix where each "slice" corresponds to a digit from 1 to 9
    # The values are True if the first digit matches the slice's digit, False otherwise
    digit_match_matrix = (first_digits[:, :, np.newaxis] == np.arange(1, 10))
    
    # Calculate the frequency of each digit for each window (row)
    data_distribution = np.mean(digit_match_matrix, axis=1)

    # --- 3. Vectorized Pearson Correlation ---
    benford_dist = np.log10(1 + 1 / np.arange(1, 10))
    
    # Center the distributions (subtract the mean)
    mean_data = np.mean(data_distribution, axis=1, keepdims=True)
    mean_benford = np.mean(benford_dist)
    
    centered_data = data_distribution - mean_data
    centered_benford = benford_dist - mean_benford
    
    # Calculate the numerator of the Pearson correlation
    numerator = np.sum(centered_data * centered_benford, axis=1)
    
    # Calculate the denominator
    denom_data = np.sqrt(np.sum(centered_data**2, axis=1))
    denom_benford = np.sqrt(np.sum(centered_benford**2))
    
    denominator = denom_data * denom_benford
    
    # Calculate correlation, handling cases where the denominator is zero
    correlation = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator!=0)
    
    return correlation
