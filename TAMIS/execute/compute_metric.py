import os
import pandas as pd
from tqdm import tqdm
from TAMIS.utils.data_utilities import get_all_datasets, get_series_in_dataset, load_series, get_data_path
from TAMIS.utils.detector_utilities import load_anomaly_scores
from TSB_UAD.vus.metrics import get_metrics
from TSB_UAD.utils.slidingWindows import find_length

def compute_and_store_all_metrics():
    """
    Computes and stores key performance metrics for a given detector's scores
    across all datasets and series.
    """
    detector_name = "ASHES_CONTINUOUS"
    metrics_to_compute = ["AUC_PR", "AUC_ROC", "VUS_PR", "VUS_ROC"]
    
    # Prepare dictionaries to hold results
    results = {metric: {} for metric in metrics_to_compute}
    errors = []

    # --- 1. Collect all series to be processed ---
    datasets = get_all_datasets()
    all_series = []
    for dataset in datasets:
        for series_name in get_series_in_dataset(dataset):
            all_series.append((dataset, series_name))

    # --- 2. Process all series with a single progress bar ---
    for dataset, series_name in tqdm(all_series, desc=f"Computing metrics for {detector_name}"):
        try:
            # Load the pre-computed scores and the original series data/labels
            scores = load_anomaly_scores(dataset, series_name, detector_name)
            values, labels = load_series(dataset, series_name)
            if labels.sum()==0:
                raise Exception("no anomaly present in this series")

            # Calculate the sliding window size
            slidingWindow = find_length(values)

            # Compute all metrics
            metric_results = get_metrics(scores, labels, metric="all", slidingWindow=slidingWindow)

            # Store each metric in its respective dictionary
            series_id = f"{dataset}/{series_name}.out"
            for metric in metrics_to_compute:
                if metric in metric_results:
                    results[metric][series_id] = metric_results[metric]

        except FileNotFoundError:
            # This can happen if a score file is missing for a given series
            continue 
        except Exception as e:
            errors.append(f"Error processing {dataset}/{series_name}: {e}")

    # --- 3. Store the collected metrics in separate CSV files ---
    output_dir = os.path.join(get_data_path(), 'metrics', detector_name)
    os.makedirs(output_dir, exist_ok=True)

    for metric, data in results.items():
        if data:
            df = pd.DataFrame.from_dict(data, orient='index', columns=[detector_name])
            df.index.name = None # Ensures the first column has no header
            output_path = os.path.join(output_dir, f"{metric}.csv")
            df.to_csv(output_path, sep=',')

    # --- 4. Report any errors ---
    if errors:
        print("\\n--- Errors encountered during processing ---")
        for error in errors:
            print(error)

if __name__ == "__main__":
    compute_and_store_all_metrics()
