import os
import pandas as pd
from .data_utilities import get_data_path
from .detector_utilities import get_all_detectors

def get_available_metrics():
    """
    Returns a list of available metrics.
    """
    return ["AUC_PR", "AUC_ROC", "VUS_PR", "VUS_ROC"]

def get_metric_for_all_detectors(metric):
    """
    Returns a DataFrame with the given metric for each detector.
    """
    if metric not in get_available_metrics():
        raise ValueError(f"Metric {metric} is not available. Choose from: {get_available_metrics()}")

    all_metrics_df = pd.DataFrame()
    metrics_path = os.path.join(get_data_path(), 'metrics')

    for detector in get_all_detectors():
        metric_file = os.path.join(metrics_path, detector, f"{metric}.csv")
        if os.path.exists(metric_file):
            df = pd.read_csv(metric_file, index_col=0)
            if all_metrics_df.empty:
                all_metrics_df = df
            else:
                all_metrics_df = all_metrics_df.join(df, how='outer')
    
    return all_metrics_df
