import os
import numpy as np
import sys
import math

# Adjust path to import from sibling directories
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from TAMIS.utils.features_utilities import load_feature
from TAMIS.utils.window_utilities import load_window_size
from TAMIS.models_on_features.kde import compute_kde_score
from TAMIS.models_on_features.ashes import compute_ashes_score

_this_dir = os.path.dirname(os.path.abspath(__file__))
_base_path = os.path.abspath(os.path.join(_this_dir, '..', '..', 'data', 'TSB'))
_scores_on_features_path = os.path.join(_base_path, 'scores_on_features')

def get_scores_on_features_path():
    """Returns the absolute path to the scores_on_features folder."""
    return _scores_on_features_path

_detector_on_feature_functions = {
    "KDE": compute_kde_score,
    "ASHES": compute_ashes_score,
}

def get_all_detectors_on_features():
    """Returns a list of all supported detectors for scores on features."""
    return list(_detector_on_feature_functions.keys())

def compute_score_on_feature(detector, dataset, series_name, feature_name):
    """
    Computes the score of a detector on a specific feature series.
    """
    if detector not in _detector_on_feature_functions:
        raise ValueError(f"Detector '{detector}' is not supported for scores on features.")
    
    # 1. Load the feature series (this will compute it if it doesn't exist)
    feature_series = load_feature(dataset, series_name, feature_name)
    
    # 2. Compute the score on that feature series
    score = _detector_on_feature_functions[detector](feature_series)

    # 3. Pad the scores to match the original series length
    sliding_window = load_window_size(dataset, series_name)
    
    score = np.array(
        [score[0]] * math.ceil((sliding_window - 1) / 2) + list(score) + [score[-1]] * ((sliding_window - 1) // 2)
    )
    
    return score

def store_score_on_feature(dataset, series_name, detector, feature_name, score_series, path=None):
    """Stores a computed score series on a feature."""
    if path is None:
        path = get_scores_on_features_path()
    
    output_dir = os.path.join(path, dataset, detector, feature_name)
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f"{series_name}.out")
    
    np.savetxt(file_path, score_series)

def load_score_on_feature(dataset, series_name, detector, feature_name, path=None):
    """
    Loads a score series for a given detector and feature.
    If it doesn't exist, it computes and stores it.
    """
    if path is None:
        path = get_scores_on_features_path()
        
    file_path = os.path.join(path, dataset, detector, feature_name, f"{series_name}.out")
    
    if os.path.exists(file_path):
        return np.loadtxt(file_path)
    else:
        score_series = compute_score_on_feature(detector, dataset, series_name, feature_name)
        store_score_on_feature(dataset, series_name, detector, feature_name, score_series, path)
        return score_series
