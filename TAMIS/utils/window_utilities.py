import os
import numpy as np
import sys

# Adjust path to import from sibling directories
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from TAMIS.utils.data_utilities import load_series
from TSB_UAD.utils.slidingWindows import find_length

_this_dir = os.path.dirname(os.path.abspath(__file__))
_base_path = os.path.abspath(os.path.join(_this_dir, '..', '..', 'data', 'TSB'))
_window_sizes_path = os.path.join(_base_path, 'window_sizes')

def get_window_sizes_path():
    """Returns the absolute path to the window_sizes folder."""
    return _window_sizes_path

def store_window_size(dataset, series_name, size, path=None):
    """Stores the computed window size for a given series."""
    if path is None:
        path = get_window_sizes_path()
    
    series_dir = os.path.join(path, dataset)
    os.makedirs(series_dir, exist_ok=True)
    file_path = os.path.join(series_dir, f"{series_name}.txt")
    
    np.savetxt(file_path, [size], fmt='%d')

def load_window_size(dataset, series_name, path=None):
    """
    Loads the window size for a given series.
    If the size file does not exist, it computes and stores it.
    """
    if path is None:
        path = get_window_sizes_path()
        
    file_path = os.path.join(path, dataset, f"{series_name}.txt")
    
    if os.path.exists(file_path):
        return int(np.loadtxt(file_path))
    else:
        # If the size is not pre-computed, calculate, store, and return it
        values, _ = load_series(dataset, series_name)
        window_size = find_length(values)
        store_window_size(dataset, series_name, window_size, path)
        return window_size
