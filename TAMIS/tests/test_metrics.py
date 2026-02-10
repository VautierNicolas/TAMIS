import pandas as pd
import sys
import os

# Adjust the path to import from the parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from TAMIS.utils.metrics_utilities import get_metric_for_all_detectors

def test_get_metrics_dataframe():
    """
    A simple test to verify that get_metric_for_all_detectors
    returns a non-empty pandas DataFrame.
    """
    print("Running test: test_get_metrics_dataframe...")
    
    # 1. Choose a metric to test
    metric_to_test = "AUC_PR"
    
    # 2. Call the function
    metrics_df = get_metric_for_all_detectors(metric_to_test)
    
    # 3. Assert the conditions
    assert isinstance(metrics_df, pd.DataFrame), "Function did not return a pandas DataFrame."
    assert not metrics_df.empty, f"DataFrame for metric '{metric_to_test}' is empty."
    
    # 4. If asserts pass, print success message
    print("Test passed!")
    print(f"Successfully loaded DataFrame for metric: {metric_to_test}")
    print("Head of the DataFrame:")
    print(metrics_df.head())

if __name__ == "__main__":
    test_get_metrics_dataframe()
