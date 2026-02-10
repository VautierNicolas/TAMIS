import os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import sys

# Adjust path to import from sibling directories
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from TAMIS.utils.data_utilities import load_series
from TAMIS.utils.window_utilities import load_window_size

# Import all compute functions from the features package
from TAMIS.features.mean import compute_mean
from TAMIS.features.std import compute_std
from TAMIS.features.amplitude import compute_amplitude
from TAMIS.features.max import compute_max
from TAMIS.features.min import compute_min
from TAMIS.features.missing_values import compute_missing_values
from TAMIS.features.diff_max import compute_diff_max
from TAMIS.features.diff_min import compute_diff_min
from TAMIS.features.diff_mean import compute_diff_mean
from TAMIS.features.diff_step1 import compute_diff_step1
from TAMIS.features.sum_reocurring_values import compute_sum_reocurring_values
from TAMIS.features.benford_correlation import compute_benford_correlation
from TAMIS.features.fourier_entropy import compute_fourier_entropy
from TAMIS.features.longest_strike_above_mean import compute_longest_strike_above_mean
from TAMIS.features.mean_change import compute_mean_change
from TAMIS.features.last_location_of_maximum import compute_last_location_of_maximum
from TAMIS.features.variation_coefficient import compute_variation_coefficient
from TAMIS.features.permutation_entropy import compute_permutation_entropy
from TAMIS.features.has_duplicate_min import compute_has_duplicate_min
from TAMIS.features.longest_strike_below_mean import compute_longest_strike_below_mean

_this_dir = os.path.dirname(os.path.abspath(__file__))
_base_path = os.path.abspath(os.path.join(_this_dir, '..', '..', 'data', 'TSB'))
_features_path = os.path.join(_base_path, 'features')

def get_features_path():
    """Returns the absolute path to the features folder."""
    return _features_path

_feature_functions = {
    "val_mean": compute_mean,
    "val_std": compute_std,
    "amplitude": compute_amplitude,
    "val_max": compute_max,
    "val_min": compute_min,
    "missing_values": compute_missing_values,
    "diff_max": compute_diff_max,
    "diff_min": compute_diff_min,
    "diff_mean": compute_diff_mean,
    "diff_step1": compute_diff_step1,
    "sum_reocurring_values": compute_sum_reocurring_values,
    "benford_correlation": compute_benford_correlation,
    "fourier_entropy": compute_fourier_entropy,
    "longest_strike_above_mean": compute_longest_strike_above_mean,
    "mean_change": compute_mean_change,
    "last_location_of_max": compute_last_location_of_maximum,
    "variation_coefficient": compute_variation_coefficient,
    "permutation_entropy": compute_permutation_entropy,
    "has_duplicate_min": compute_has_duplicate_min,
    "longest_strike_below_mean": compute_longest_strike_below_mean,
}

def get_all_features():
    """Returns a list of all supported features."""
    return list(_feature_functions.keys())

def compute_feature(feature_name, dataset, series_name):
    """
    Computes a feature series for a given time series.
    1. Loads the raw time series and its sliding window size.
    2. Creates a 2D view of the data based on the window size.
    3. Calls the appropriate feature computation function.
    """
    if feature_name not in _feature_functions:
        raise ValueError(f"Feature '{feature_name}' is not supported.")
    
    raw_data, _ = load_series(dataset, series_name)
    sliding_window = load_window_size(dataset, series_name)
    
    if feature_name == 'diff_step1':
        feature_series = _feature_functions[feature_name](raw_data, sliding_window)
    else:
        windowed_data = sliding_window_view(raw_data, window_shape=sliding_window)
        feature_series = _feature_functions[feature_name](windowed_data)
        
    return feature_series

def store_feature(dataset, series_name, feature_name, feature_series, path=None):
    """Stores a computed feature series."""
    if path is None:
        path = get_features_path()
    
    feature_dir = os.path.join(path, dataset, feature_name)
    os.makedirs(feature_dir, exist_ok=True)
    file_path = os.path.join(feature_dir, f"{series_name}.out")
    
    np.savetxt(file_path, feature_series)

def load_feature(dataset, series_name, feature_name, path=None):
    """
    Loads a feature series. If it doesn't exist, it computes and stores it.
    """
    if path is None:
        path = get_features_path()
        
    file_path = os.path.join(path, dataset, feature_name, f"{series_name}.out")
    
    if os.path.exists(file_path):
        return np.loadtxt(file_path)
    else:
        feature_series = compute_feature(feature_name, dataset, series_name)
        store_feature(dataset, series_name, feature_name, feature_series, path)
        return feature_series
