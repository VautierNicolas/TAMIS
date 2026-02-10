import os
import sys
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.lib.stride_tricks import sliding_window_view

# Adjust path to import from the project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from TAMIS.utils.features_utilities import _feature_functions, get_all_features

def test_and_benchmark_features():
    """
    Tests all feature computations for correctness (output shape) and benchmarks their performance
    across various time series lengths and window sizes.
    """
    # 1. Define test parameters
    # Series sizes are calculated to always produce 5 windows
    WINDOW_SIZES = [10, 20, 100, 200, 1000, 2000, 10000, 20000, 100000, 200000]
    SERIES_SIZES = [ws + 4 for ws in WINDOW_SIZES]
    EXPECTED_WINDOWS = 5
    
    timing_results = []
    test_failures = []

    print("--- Starting Feature Test & Benchmark ---")

    # 2. Iterate through all features and test configurations
    all_features = get_all_features()
    for feature_name in all_features:
        print(f"Testing feature: {feature_name}...")
        feature_func = _feature_functions[feature_name]
        
        for window_size, series_size in zip(WINDOW_SIZES, SERIES_SIZES):
            try:
                # Generate test data
                raw_data = np.random.rand(series_size)
                
                # Prepare data for the feature function
                if feature_name == 'diff_step1':
                    # Special case that needs the raw series and window size
                    args = (raw_data, window_size)
                else:
                    # Standard case works on a 2D windowed array
                    windowed_data = sliding_window_view(raw_data, window_shape=window_size)
                    args = (windowed_data,)

                # Benchmark the execution
                start_time = time.perf_counter()
                feature_series = feature_func(*args)
                end_time = time.perf_counter()
                execution_time = end_time - start_time
                
                # Verification
                assert len(feature_series) == EXPECTED_WINDOWS, \
                    f"Expected {EXPECTED_WINDOWS} data points, but got {len(feature_series)}"

                timing_results.append({
                    'feature': feature_name,
                    'window_size': window_size,
                    'series_size': series_size,
                    'execution_time_ms': execution_time * 1000  # Store in milliseconds
                })

            except Exception as e:
                failure_info = f"Feature '{feature_name}' failed for window size {window_size}: {e}"
                print(f"  ERROR: {failure_info}")
                test_failures.append(failure_info)

    print("\n--- Benchmark and Test Complete ---")

    # 3. Process and save results
    if not timing_results:
        print("No timing results to process. Did all tests fail?")
        return

    results_df = pd.DataFrame(timing_results)
    output_dir = os.path.dirname(__file__)
    results_df.to_csv(os.path.join(output_dir, 'feature_benchmark_results.csv'), index=False)
    print(f"\nBenchmark results saved to 'feature_benchmark_results.csv'")

    # 4. Generate plots
    plots_dir = os.path.join(output_dir, 'feature_plots')
    os.makedirs(plots_dir, exist_ok=True)
    print(f"Generating performance plots in '{plots_dir}'...")

    for feature_name in all_features:
        feature_df = results_df[results_df['feature'] == feature_name]
        if not feature_df.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=feature_df['window_size'],
                y=feature_df['execution_time_ms'],
                mode='lines+markers'
            ))
            fig.update_layout(
                title=f"Performance of '{feature_name}'",
                xaxis_title="Window Size (log scale)",
                yaxis_title="Execution Time (ms)"
            )
            fig.update_xaxes(type="log")
            fig.write_html(os.path.join(plots_dir, f"{feature_name}_performance.html"))

    # 5. Rank and display features by performance
    print("\n--- Feature Performance Ranking (from slowest to fastest) ---")
    ranking = results_df.groupby('feature')['execution_time_ms'].sum().sort_values(ascending=False)
    print(ranking.to_string())

    # 6. Report failures
    if test_failures:
        print("\n--- Summary of Failures ---")
        for failure in test_failures:
            print(f"- {failure}")

if __name__ == "__main__":
    test_and_benchmark_features()
