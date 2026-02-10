import os
import numpy as np

_this_dir = os.path.dirname(os.path.abspath(__file__))
_base_path = os.path.abspath(os.path.join(_this_dir, '..', '..', 'data', 'TSB'))

def get_all_datasets(path=os.path.join(_base_path, 'data')):
    """
    Returns a list of all dataset folders in the given path.
    """
    return [f for f in os.listdir(path) if os.path.isdir(os.path.join(path, f))]

def get_series_in_dataset(dataset, path=os.path.join(_base_path, 'data')):
    """
    Returns a list of series for a given dataset.
    Series files are named {series_name}.out.
    """
    dataset_path = os.path.join(path, dataset)
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset folder not found at {dataset_path}")
    
    series_files = [f for f in os.listdir(dataset_path) if f.endswith('.out')]
    return [os.path.splitext(f)[0] for f in series_files]

def load_series(dataset, series_name, path=os.path.join(_base_path, 'data')):
    """
    Loads a time series and its labels from a file.

    Returns:
        Two 1D numpy arrays: (values, labels)
    """
    file_path = os.path.join(path, dataset, f"{series_name}.out")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Series file not found at {file_path}")
    
    data = np.loadtxt(file_path, delimiter=',')
    values = data[:, 0]
    labels = data[:, 1].astype(int)
    return values, labels
