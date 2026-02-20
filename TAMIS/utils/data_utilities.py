import os
import numpy as np

# --- Path Configuration ---
_this_dir = os.path.dirname(os.path.abspath(__file__))
# The base path now points to the directory containing TSB and TSB_np folders
_base_data_dir = os.path.abspath(os.path.join(_this_dir, '..', '..', 'data'))

# Path for raw data (as a fallback) and optimized numpy data
_tsb_data_path = os.path.join(_base_data_dir, 'TSB', 'data')
_tsb_np_data_path = os.path.join(_base_data_dir, 'TSB_np', 'data')


def get_all_datasets(path=_tsb_np_data_path):
    """
    Returns a list of all dataset folders from the TSB_np directory.
    """
    if not os.path.exists(path):
        # Fallback to the old directory if the new one does not exist
        path = _tsb_data_path
    return [f for f in os.listdir(path) if os.path.isdir(os.path.join(path, f))]

def get_series_in_dataset(dataset, path=_tsb_np_data_path):
    """
    Returns a list of series for a given dataset, based on .npy files.
    The returned names do not include the extension.
    """
    dataset_path = os.path.join(path, dataset)
    if not os.path.isdir(dataset_path):
        # Fallback to the old directory
        dataset_path = os.path.join(_tsb_data_path, dataset)
        if not os.path.isdir(dataset_path):
            raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")
    
    # List .npy files and return their names without extension
    series_files = [f for f in os.listdir(dataset_path)]
    return [os.path.splitext(f)[0] for f in series_files]

def load_series(dataset, series_name, path=_tsb_np_data_path):
    """
    Loads a time series and its labels from an .npy file.
    Returns two 1D NumPy arrays: (values, labels)
    """
    # The series name is passed without extension, we add .npy
    file_path = os.path.join(path, dataset, f"{series_name}.npy")
    
    if not os.path.exists(file_path):
        # If the .npy file does not exist, try to load it from the old format
        # and convert it on-the-fly for future access.
        old_file_path = os.path.join(_tsb_data_path, dataset, f"{series_name}.out")
        if not os.path.exists(old_file_path):
            raise FileNotFoundError(f"Series file not found: {file_path} or {old_file_path}")
        
        print(f"On-the-fly conversion of {old_file_path} to {file_path}")
        data = np.loadtxt(old_file_path, delimiter=',')
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        np.save(file_path, data)
    else:
        # Load the binary NumPy file directly
        data = np.load(file_path)
    
    values = data[:, 0]
    labels = data[:, 1].astype(int)
    return values, labels
