from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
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
expert_features = ["val_mean", "val_std", "amplitude", "val_max", "val_min", "missing_values", "diff_max", "diff_min", "diff_mean", "diff_step1"]
tsad_based_features = ["sum_reocurring_values", "benford_correlation", "fourier_entropy", "longest_strike_above_mean", "mean_change", "last_location_of_max", "variation_coefficient", "permutation_entropy", "has_duplicate_min", "longest_strike_below_mean"]
l_features_to_keep = expert_features + tsad_based_features

l_detector = ["KDE", "ASHES"]

### Config 1
detector_name = 'TAMIS'

detector_name = f'{detector_name}'
source_folder = "data_parquet"
out_folder = "data_ensembliste"

model = XGBClassifier
folder_path = f"{out_folder}/{detector_name}"
os.makedirs(folder_path, exist_ok=True)

##################################################################
#                                                                #
#                     EXECUTION VARIABLES                        #
#                                                                #
##################################################################
l_dataset_ref = sorted({
    p.stem[len("scores_"):]
    for p in Path(source_folder).glob("scores_*.parquet")
    if p.is_file() and p.stem.startswith("scores_")
})

l_dataset = ["SVDB","MITDB","KDD21","OPPORTUNITY","GHL","SMD","IOPS","MGAB","ECG","Daphnet","SensorScope","YAHOO","NASA_SMAP","NAB","NASA_MSL","Genesis","Occupancy","Dodgers"]

print([x for x in l_dataset if x not in l_dataset_ref])
print([x for x in l_dataset_ref if x not in l_dataset])

l_col_scores_features = [f"{detector_name}#{feature_name}" for detector_name in l_detector for feature_name in l_features_to_keep]

df_test = pl.read_csv(
    "all_accuracy_VUS_PR.csv",
    columns=["filename", "dataset"]
)
a_filename_test = df_test["filename"].to_numpy()
a_dataset_test = df_test["dataset"].to_numpy()


##################################################################
#                                                                #
#                            EXECUTION                           #
#                                                                #
##################################################################
def load_append_dataset(
    dataset: str,
    l_col_to_keep: Iterable[str],
    y: Optional[np.ndarray] = None,
    X: Optional[np.ndarray] = None,
    base_dir: str = source_folder,
    feature_dtype = np.float32,     # output dtype for features
    y_dtype = None,                 # dtype for y (None => keep original dtype)
    allow_missing: bool = False,    # True => missing columns are replaced by NaN
    use_streaming: bool = True      # True => .collect(streaming=True) if possible
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reads 'data_parquet/scores_{dataset}.parquet' with Polars, extracts the 'label' column
    and the columns from l_col_to_keep, then concatenates them into NumPy arrays (y, X).

    - y: 1D ndarray (n,)
    - X: 2D ndarray (n, p) where p = len(l_col_to_keep)

    If y or X are None, they are created. Otherwise, they are extended by concatenation.

    Args:
        dataset: name of the dataset (str).
        l_col_to_keep: feature columns to extract (list/iterable of str).
        y, X: existing arrays to extend (or None to create).
        base_dir: base directory containing the parquet files.
        feature_dtype: final numpy dtype for X (e.g., np.float32).
        y_dtype: numpy dtype for y (None => no conversion).
        allow_missing: if True, missing features are created and filled with NaN.
        use_streaming: collects in streaming mode when supported.

    Returns:
        (y_out, X_out): two updated/assembled ndarrays.
    """
    l_col_to_keep = list(l_col_to_keep)
    path = Path(base_dir) / f"scores_{dataset}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Lazy read to avoid loading unnecessary columns
    lf = pl.scan_parquet(str(path))

    # Schema validation without collecting data
    schema = list(lf.collect_schema().names())  # {col_name: pl.DataType}
    required = ["label"] + l_col_to_keep
    missing = [c for c in required if c not in schema]

    if missing:
        # missing label is a blocking error
        if "label" in missing:
            raise ValueError(f"Column 'label' is missing in {path}. Available columns: {list(schema.keys())}")
        if not allow_missing:
            raise ValueError(
                f"Missing columns in {path}: {missing}. "
                f"Enable allow_missing=True to fill them with NaN."
            )

    # Build the LazyFrame query, ensuring the desired order
    # 1) Start from the existing lf
    # 2) Add missing columns as null/NaN if allowed
    if missing and allow_missing:
        for col in missing:
            if col == "label":
                # already handled above; should not get here
                continue
            lf = lf.with_columns(pl.lit(None).alias(col))

    # Final selection (label + features in the provided order)
    select_cols = ["label"] + l_col_to_keep
    lf = lf.select(select_cols)

    # Collect (streaming if possible)
    df = lf.collect(engine = "streaming")

    # NumPy extraction
    y_part = df.get_column("label").to_numpy()
    if y_dtype is not None:
        y_part = y_part.astype(y_dtype, copy=False)

    # For X, strictly keep the provided order
    X_part = df.select(l_col_to_keep).to_numpy()
    if feature_dtype is not None:
        # Tip: to_numpy can yield heterogeneous dtypes if mixed;
        # we force a single dtype (often float32 for RAM efficiency)
        X_part = X_part.astype(feature_dtype, copy=False)

    # Concatenation / creation
    if y is None:
        y_out = y_part
    else:
        # Dimension check
        if y.ndim != 1:
            raise ValueError(f"y expected to be 1D, found shape {y.shape}")
        y_out = np.concatenate([y, y_part], axis=0)

    if X is None:
        X_out = X_part
    else:
        if X.ndim != 2:
            raise ValueError(f"X expected to be 2D, found shape {X.shape}")
        if X.shape[1] != len(l_col_to_keep):
            raise ValueError(
                f"Feature incompatibility: X has {X.shape[1]} columns, "
                f"but l_col_to_keep requires {len(l_col_to_keep)}."
            )
        X_out = np.vstack([X, X_part])

    # Polars memory release
    del df, lf
    gc.collect()

    return y_out, X_out




def read_index_levels_unique_np(
    dataset: str,
    a_dataset: Optional[np.ndarray] = None,
    a_filename: Optional[np.ndarray] = None,
    base_dir: str = "data_parquet",
    streaming: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reads 'base_dir/scores_{dataset}.parquet' (Polars Lazy), extracts 'dataset' and 'filename',
    optionally merges with (a_dataset, a_filename), then returns the **unique**
    (dataset, filename) pairs as two aligned 1D ndarrays.

    Args:
    ----------
    dataset : str
        Name of the dataset (used to build the parquet file name).
    a_dataset, a_filename : Optional[np.ndarray]
        Two 1D arrays of the same length, optional. If provided, they are
        concatenated with the read data before deduplication.
    base_dir : str
        Directory containing the Parquet files (default 'data_parquet').
    streaming : bool
        If True, uses the "streaming" engine for .collect() (Polars >=1.25).

    Returns:
    ------
    Tuple[np.ndarray, np.ndarray]
        (a_dataset_unique, a_filename_unique) — two 1D arrays of type <U (numpy str),
        aligned, representing the unique (dataset, filename) pairs.
    """
    path = Path(base_dir) / f"scores_{dataset}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Lazy read
    lf = pl.scan_parquet(str(path))

    # Schema validation
    required = {"dataset", "filename"}
    schema = lf.collect_schema()
    schema_names = set(schema.names())
    missing = sorted(required - schema_names)
    if missing:
        raise KeyError(
            f"Missing columns {missing} in {path}. "
            f"Available columns: {sorted(schema_names)}. "
            f"Ensure that index levels were written as columns."
        )

    # Select and cast to Utf8, then deduplicate
    lf_pairs = (
        lf.select(
            [
                pl.col("dataset").cast(pl.Utf8, strict=False).alias("dataset"),
                pl.col("filename").cast(pl.Utf8, strict=False).alias("filename"),
            ]
        )
        .unique(maintain_order=True)
    )

    engine = "streaming" if streaming else "rust"
    df_pl = lf_pairs.collect(engine=engine)

    # Optional merge with existing buffers
    if a_dataset is not None or a_filename is not None:
        if (a_dataset is None) != (a_filename is None):
            raise ValueError("Provide both a_dataset AND a_filename, or neither.")
        if a_dataset.ndim != 1 or a_filename.ndim != 1:
            raise ValueError(
                f"a_dataset and a_filename must be 1D. "
                f"Found shapes: {a_dataset.shape} and {a_filename.shape}"
            )
        if a_dataset.shape[0] != a_filename.shape[0]:
            raise ValueError(
                f"Different lengths: a_dataset={a_dataset.shape[0]}, "
                f"a_filename={a_filename.shape[0]}"
            )

        df_acc = pl.DataFrame(
            {
                "dataset": a_dataset.astype(str),
                "filename": a_filename.astype(str),
            },
            schema={"dataset": pl.Utf8, "filename": pl.Utf8},
        )

        # Vertical concat + global deduplication
        df_pl = pl.concat([df_acc, df_pl], how="vertical").unique(maintain_order=True)

    # Extraction to aligned 1D numpy arrays (without going through pandas)
    a_dataset_unique = df_pl.select("dataset").to_numpy().reshape(-1)
    a_filename_unique = df_pl.select("filename").to_numpy().reshape(-1)

    # Memory release
    del df_pl, lf_pairs, lf
    gc.collect()

    return a_dataset_unique, a_filename_unique


def read_index_levels_to_numpy(dataset: str, a_dataset: Optional[np.ndarray] = None, a_filename: Optional[np.ndarray] = None, base_dir: str = source_folder, streaming: bool = True) -> pd.DataFrame:
    """
    Reads 'data_parquet/scores_{dataset}.parquet' with Polars (Lazy), extracts the
    'dataset' and 'filename' columns (considered as index values), and returns a pandas DataFrame.

    Args:
    ----------
    dataset : str
        Name of the dataset to read (used in the file name).
    base_dir : str
        Root directory containing the Parquet files.
    streaming : bool
        Enables streaming mode collection if supported (Polars).

    Returns:
    ------
    pd.DataFrame
        A pandas DataFrame with two columns: 'dataset' and 'filename' (string dtype if possible).
    """
    path = Path(base_dir) / f"scores_{dataset}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Lazy read
    lf = pl.scan_parquet(str(path))

    # Schema validation (pandas indexes are stored as columns in Parquet)
    required = {"dataset", "filename"}
    schema = lf.collect_schema()  # dict: col_name -> pl.DataType
    schema_names = set(schema.names())
    missing = sorted(required - schema_names)
    if missing:
        raise KeyError(
            f"Missing columns {missing} in {path}. "
            f"Available columns: {list(schema.keys())}. "
            f"Ensure that index levels were written as columns."
        )

    # Strict selection of the two columns, cast to string (Utf8)
    lf_sel = lf.select([
        pl.col("dataset").cast(pl.Utf8, strict=False).alias("dataset"),
        pl.col("filename").cast(pl.Utf8, strict=False).alias("filename"),
    ])

    # Collect (streaming if possible) then convert to pandas
    df_pl = lf_sel.collect(engine="streaming")
    out = df_pl.to_pandas()  # returns Python objects (strings)

    a_dataset_part = df_pl.select("dataset").to_numpy()[:,0]
    # Concatenation / creation
    if a_dataset is None:
        a_dataset_out = a_dataset_part
    else:
        # Dimension check
        if a_dataset.ndim != 1:
            raise ValueError(f"a_dataset expected to be 1D, found shape {a_dataset.shape}")
        a_dataset_out = np.concatenate([a_dataset, a_dataset_part], axis=0)

    a_filename_part = df_pl.select("filename").to_numpy()[:,0]
    # Concatenation / creation
    if a_filename is None:
        a_filename_out = a_filename_part
    else:
        # Dimension check
        if a_filename.ndim != 1:
            raise ValueError(f"a_dataset expected to be 1D, found shape {a_filename.shape}")
        a_filename_out = np.concatenate([a_filename, a_filename_part], axis=0)

    # Polars memory release
    del df_pl, lf_sel, lf
    gc.collect()

    return a_dataset_out, a_filename_out


#############################################################
#                  RAM-FRIENDLY PIPELINE
#############################################################

# Prepare a set of test keys for O(1) access
test_keys = set(zip(a_dataset_test.astype(str),
                    a_filename_test.astype(str)))

# Small-sized test buffers
y_test_list = []
X_test_list = []
id_list = []

# Train buffer (training in "warm_start" mode)
y_train = []
X_train = []

for dataset in tqdm(l_dataset):
    t0 = time.time()

    # --- Read label + features ---
    y_part, X_part = load_append_dataset(
        dataset,
        l_col_scores_features,
        y=None,
        X=None,
        feature_dtype=np.float32
    )

    # --- Read dataset/filename ---
    a_dataset_part, a_filename_part = read_index_levels_to_numpy(
        dataset,
        a_dataset=None,
        a_filename=None
    )

    # --- Split train/test without global concatenation ---
    for (ds_i, fn_i, yi, Xi) in zip(a_dataset_part,
                                    a_filename_part,
                                    y_part,
                                    X_part):
        key = (ds_i, fn_i)
        if key in test_keys:
            # accumulate test
            y_test_list.append(yi)
            X_test_list.append(Xi)
            id_list.append(key)
        else:
            # accumulate train
            y_train.append(yi)
            X_train.append(Xi)

    print(f"[{dataset}] OK {time.time() - t0:.1f}s")

# Convert to numpy (small volume)
y_train = np.array(y_train)
X_train = np.array(X_train, dtype=np.float32)

y_test = np.array(y_test_list)
X_test = np.array(X_test_list, dtype=np.float32)

a_dataset_out = np.array([k[0] for k in id_list])
a_filename_out = np.array([k[1] for k in id_list])

#############################################################
#                         TRAINING
#############################################################

if len(X_train) > 0:
    model_i = XGBClassifier()
    model_i.fit(X_train, y_train)
    y_pred = model_i.predict_proba(X_test)[:, 1]
else:
    y_pred = np.full(len(X_test), np.nan)

#############################################################
#                     FINAL SAVING
#############################################################

df_series = pd.DataFrame({
    "dataset": a_dataset_out,
    "filename": a_filename_out,
    "label": y_test,
    detector_name: y_pred
})

df_series["point"] = df_series.groupby("filename").cumcount()
df_series.to_parquet("scores_choose_wisely.parquet")