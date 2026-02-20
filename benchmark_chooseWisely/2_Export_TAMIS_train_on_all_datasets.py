import numpy as np
from tqdm import tqdm
from xgboost import XGBClassifier
import os
from pathlib import Path
import polars as pl
import gc
import time

##################################################################
#                                                                #
#                            PARAMETERS                          #
#                                                                #
##################################################################
# Define the features to be used for training the model.
# These are separated into two groups for clarity but combined for use.
expert_features = ["val_mean", "val_std", "amplitude", "val_max", "val_min", "missing_values", "diff_max", "diff_min", "diff_mean", "diff_step1"]
tsad_based_features = ["sum_reocurring_values", "benford_correlation", "fourier_entropy", "longest_strike_above_mean", "mean_change", "last_location_of_max", "variation_coefficient", "permutation_entropy", "has_duplicate_min", "longest_strike_below_mean"]
l_features_to_keep = expert_features + tsad_based_features

# Define the base detectors whose scores will be used as features.
l_detector = ["KDE", "ASHES"]

# Define the name for the combined model and output paths.
detector_name = 'TAMIS'
source_folder = "data_parquet"
model_output_folder = "models" # New folder for storing trained models

# Ensure the output directory for the model exists.
os.makedirs(model_output_folder, exist_ok=True)

##################################################################
#                                                                #
#                         EXECUTION SETUP                        #
#                                                                #
##################################################################
# Automatically find all available datasets from the source folder.
l_dataset = sorted({
    p.stem[len("scores_"):]
    for p in Path(source_folder).glob("scores_*.parquet")
    if p.is_file() and p.stem.startswith("scores_")
})
print(f"Found {len(l_dataset)} datasets to process.")

# Construct the final list of feature columns to be loaded.
l_col_scores_features = [f"{detector}#{feature}" for detector in l_detector for feature in l_features_to_keep]

##################################################################
#                                                                #
#                        DATA LOADING                            #
#                                                                #
##################################################################
def load_append_dataset(
    dataset: str,
    l_col_to_keep: list,
    base_dir: str = source_folder,
    feature_dtype=np.float32,
    y_dtype=None,
    allow_missing: bool = True # Allow missing feature columns (filled with NaN)
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reads a dataset's Parquet file, extracts the label and specified feature columns,
    and returns them as NumPy arrays.
    """
    path = Path(base_dir) / f"scores_{dataset}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    lf = pl.scan_parquet(str(path))
    schema = list(lf.collect_schema().names())
    
    # Handle missing feature columns if allowed
    for col in l_col_to_keep:
        if col not in schema:
            if allow_missing:
                lf = lf.with_columns(pl.lit(None, dtype=pl.Float32).alias(col))
            else:
                raise ValueError(f"Column '{col}' missing in {path} and allow_missing is False.")
    
    # Select all required columns in the correct order
    lf = lf.select(["label"] + l_col_to_keep)
    df = lf.collect(streaming=True)

    y_part = df.get_column("label").to_numpy()
    if y_dtype:
        y_part = y_part.astype(y_dtype, copy=False)

    X_part = df.select(l_col_to_keep).to_numpy(order='c').astype(feature_dtype, copy=False)
    
    return y_part, X_part

#############################################################
#                  DATA AGGREGATION PIPELINE
#############################################################
# Initialize lists to hold all data for training.
y_full_list = []
X_full_list = []

print("Aggregating data from all datasets...")
for dataset in tqdm(l_dataset, desc="Loading Datasets"):
    try:
        y_part, X_part = load_append_dataset(
            dataset,
            l_col_scores_features,
            feature_dtype=np.float32
        )
        y_full_list.append(y_part)
        X_full_list.append(X_part)
    except Exception as e:
        print(f"Error processing dataset {dataset}: {e}")
        continue

# Concatenate all data into final NumPy arrays for training.
y_train_full = np.concatenate(y_full_list)
X_train_full = np.vstack(X_full_list)

# Clean up memory
del y_full_list, X_full_list
gc.collect()

print(f"Data aggregation complete. Training data shape: {X_train_full.shape}")

#############################################################
#                         MODEL TRAINING
#############################################################
if X_train_full.shape[0] > 0:
    print("Training the XGBoost model on the entire dataset...")
    start_time = time.time()
    
    # Initialize and train the XGBoost classifier.
    model_to_train = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model_to_train.fit(X_train_full, y_train_full)
    
    end_time = time.time()
    print(f"Training finished in {end_time - start_time:.2f} seconds.")

    #############################################################
    #                     MODEL SAVING
    #############################################################
    model_save_path = os.path.join(model_output_folder, f"{detector_name}_model.json")
    print(f"Saving the trained model to: {model_save_path}")
    
    # Save the model in JSON format for portability.
    model_to_train.save_model(model_save_path)
    
    print("Model saved successfully.")
else:
    print("No data was loaded for training. The model was not trained or saved.")
