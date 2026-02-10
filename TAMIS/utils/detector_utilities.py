import os
import numpy as np
import math
from TSB_UAD.utils.slidingWindows import find_length
from TSB_UAD.models.feature import Window
from TAMIS.models.ashes_online import ASHES_ONLINE
from TAMIS.models.ashes_continuous import ASHES_CONTINUOUS
from .data_utilities import load_series

_this_dir = os.path.dirname(os.path.abspath(__file__))
_base_path = os.path.abspath(os.path.join(_this_dir, '..', '..', 'data', 'TSB'))

def get_all_detectors():
    """
    Returns a list of all supported detectors.
    """
    return ["AE", "ASHES_CONTINUOUS", "ASHES_ONLINE", "CNN", "HBOS", "IFOREST", "IFOREST1", "LOF", "LSTM", "MP", "NORMA", "OCSVM", "PCA", "POLY"]

def load_anomaly_scores(dataset, filename, detector, path=os.path.join(_base_path, 'scores')):
    """
    Loads the anomaly scores for a given dataset, filename, and detector.
    If the scores don't exist, it computes and stores them.

    Returns:
        A 1D numpy array of anomaly scores.
    """
    file_path = os.path.join(path, dataset, detector, 'score', f"{filename}.out")
    if not os.path.exists(file_path):
        values, _ = load_series(dataset, filename)
        scores = compute_anomaly_scores(values, detector)
        store_anomaly_scores(dataset, filename, detector, scores)
        return scores
    
    scores = np.loadtxt(file_path)
    return scores

def store_anomaly_scores(dataset, filename, detector, scores, path=os.path.join(_base_path, 'scores')):
    """
    Stores the anomaly scores for a given dataset, filename, and detector.
    """
    folder_path = os.path.join(path, dataset, detector, 'score')
    os.makedirs(folder_path, exist_ok=True)
    file_path = os.path.join(folder_path, f"{filename}.out")
    np.savetxt(file_path, scores)

def compute_anomaly_scores(data, detector_name, dict_parameters=None):
    """
    Computes the anomaly scores for a given dataset, filename, and detector.
    """
    if dict_parameters is None:
        dict_parameters = {}

    if detector_name not in get_all_detectors():
        raise ValueError(f"Detector {detector_name} not supported.")

    sliding_window = find_length(data)
    
    # Create rolling window view of the data
    x_data = Window(window=sliding_window).convert(data).to_numpy()

    if detector_name == "ASHES_ONLINE":
        clf = ASHES_ONLINE(**dict_parameters)
    elif detector_name == "ASHES_CONTINUOUS":
        clf = ASHES_CONTINUOUS(**dict_parameters)
    else:
        # Placeholder for other detectors
        raise NotImplementedError(f"Detector {detector_name} is not yet implemented.")

    clf.fit(x_data)
    score = clf.decision_scores_

    score = np.array(
        [score[0]] * math.ceil((sliding_window - 1) / 2) + list(score) + [score[-1]] * ((sliding_window - 1) // 2)
    )

    if not (np.all(score >= 0) and np.all(score <= 1)):
        raise ValueError("Anomaly scores are not between 0 and 1.")
    
    return score
