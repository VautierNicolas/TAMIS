# Standard library imports
import os
import sys

# Third-party imports
from tqdm import tqdm

# --- Project-specific Imports ---
# Add project root to the Python path to enable sibling imports
_this_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_this_dir, '..', '..'))
if _root_dir not in sys.path:
    sys.path.append(_root_dir)

from TAMIS.utils.data_utilities import get_all_datasets, get_series_in_dataset, load_series

def calculate_dataset_statistics():
    """
    Calculates and prints key statistics about the TSB-UAD dataset.

    This script iterates through all datasets and series to compute:
    1. The total number of time series.
    2. The total number of data points across all series.
    """
    print("Starting dataset statistics calculation...")

    # --- 1. Collect all series to be processed ---
    all_series_to_process = []
    datasets = get_all_datasets()
    for dataset in datasets:
        series_list = get_series_in_dataset(dataset)
        for series_name in series_list:
            all_series_to_process.append((dataset, series_name))

    if not all_series_to_process:
        print("No datasets or series found. Please check the data paths in TAMIS/utils/data_utilities.py")
        return

    # --- 2. Iterate and accumulate statistics ---
    total_series_count = 0
    total_points_count = 0

    for dataset, series_name in tqdm(all_series_to_process, desc="Processing series"):
        try:
            # Load the series to get its length
            values, _ = load_series(dataset, series_name)
            
            # Increment counters
            total_series_count += 1
            total_points_count += len(values)
            
        except Exception as e:
            print(f"\nError processing '{dataset}/{series_name}': {e}")

    # --- 3. Print the final results ---
    print("\n--- TSB-UAD Dataset Statistics ---")
    print(f"Total number of time series: {total_series_count}")
    print(f"Total number of data points: {total_points_count:,}")
    print("------------------------------------")

if __name__ == "__main__":
    calculate_dataset_statistics()
