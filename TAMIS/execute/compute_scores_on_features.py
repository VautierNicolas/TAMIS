import os
import sys
from tqdm import tqdm

# Add the project root to the Python path
_this_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_this_dir, '..', '..'))
sys.path.append(_root_dir)

from TAMIS.utils.data_utilities import get_all_datasets, get_series_in_dataset
from TAMIS.utils.features_utilities import get_all_features
from TAMIS.utils.scores_on_features_utilities import get_all_detectors_on_features, compute_score_on_feature, store_score_on_feature

def compute_all_scores_on_features():
    """
    Computes and stores scores on features for all datasets, series, detectors, and features.
    """
    datasets = get_all_datasets()
    
    # Create a list of all (dataset, series) pairs
    dataset_series_pairs = []
    for dataset in datasets:
        series_list = get_series_in_dataset(dataset)
        for series in series_list:
            dataset_series_pairs.append((dataset, series))

    features = get_all_features()
    detectors = get_all_detectors_on_features()

    for dataset, series in tqdm(dataset_series_pairs, desc="Processing series"):
        for feature in features:
            for detector in detectors:
                try:
                    scores = compute_score_on_feature(detector, dataset, series, feature)
                    store_score_on_feature(dataset, series, detector, feature, scores)
                except Exception as e:
                    print(f"      Error computing scores for detector {detector} on feature {feature} for series {series} in dataset {dataset}: {e}")

if __name__ == "__main__":
    compute_all_scores_on_features()
