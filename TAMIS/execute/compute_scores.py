from tqdm import tqdm
from TAMIS.utils.data_utilities import get_all_datasets, get_series_in_dataset
from TAMIS.utils.detector_utilities import load_anomaly_scores


def compute_and_store_all_scores():
    """
    Computes and stores anomaly scores for all datasets and series
    for the ASHES_CONTINUOUS detector if they don't already exist.
    """
    detector_name = "ASHES_CONTINUOUS"
    errors = []

    datasets = get_all_datasets()

    # Create a single list of all series to process
    all_series = []
    for dataset in datasets:
        for series_name in get_series_in_dataset(dataset):
            all_series.append((dataset, series_name))

    # Process all series with a single progress bar
    for dataset, series_name in tqdm(all_series, desc="Processing all series"):
        try:
            # This will load scores if they exist, or compute, store, and return them if they don't.
            load_anomaly_scores(dataset, series_name, detector_name)

        except Exception as e:
            errors.append(f"Error processing {dataset}/{series_name}: {e}")

    if errors:
        print("\\n--- Errors encountered during processing ---")
        for error in errors:
            print(error)


if __name__ == "__main__":
    compute_and_store_all_scores()
