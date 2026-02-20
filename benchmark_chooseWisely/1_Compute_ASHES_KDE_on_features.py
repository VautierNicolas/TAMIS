import math
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
import polars as pl

from TAMIS.models_on_features.tamis_main import TAMIS_PREPA
from TAMIS.utils.data_utilities import get_all_datasets, get_series_in_dataset, load_series
from TAMIS.utils.window_utilities import load_window_size
from TSB_UAD.models.feature import Window

from tqdm import tqdm
import os
import gc

########################################################################################################################
#                                                                                                                      #
#                                           Score Loading & Model Setup                                                #
#                                                                                                                      #
########################################################################################################################
model = TAMIS_PREPA
dict_parameters = {
    'is_step': True
}
model_name = (model(**dict_parameters).model_name).upper()
########################################################################################################################
#                                                                                                                      #
#                                           Score Loading Functions                                                    #
#                                                                                                                      #
########################################################################################################################
def save_scores(df_scores:pd.DataFrame, dataset:str) -> None:
    os.makedirs("data_parquet", exist_ok=True)
    df_scores.to_parquet(f"data_parquet/scores_{dataset}.parquet")

def load_scores(dataset:str) -> None:
    if os.path.exists(f"data_parquet/scores_{dataset}.parquet"):
        return pd.read_parquet(f"data_parquet/scores_{dataset}.parquet")
    return None

def load_filenames_polars(dataset: str) -> set[str]:
    """
    Returns the set of 'filename' values already present in
    data_parquet/scores_{dataset}.parquet by reading **only** that column.

    Assumption: the parquet file contains a 'filename' column (standard case
    when a pandas MultiIndex is written to parquet, the index levels
    become columns).
    """
    path = Path(f"data_parquet/scores_{dataset}.parquet")
    if not path.exists():
        return set()

    # Lazy read: selects only the useful column.
    # Note for Polars >= 1.25: 'collect(engine="streaming")' replaces the old 'streaming=True' parameter
    lf = pl.scan_parquet(str(path))

    # If your file might contain multiple datasets, uncomment the following line
    # (at the cost of also reading the 'dataset' column, which remains very efficient thanks to pruning/pushdown)
    # lf = lf.filter(pl.col("dataset") == dataset)

    df = (
        lf.select("filename")
          .unique()
          .collect(engine="streaming")
    )

    # Failsafe: if the column does not have the correct name (some pandas exports index differently)
    if "filename" not in df.columns:
        # Fallback attempts for index names sometimes seen
        for alt in ("__index_level_0__", "level_0", "index", "Filename", "FILENAME"):
            if alt in df.columns:
                df = df.rename({alt: "filename"})
                break
        else:
            raise KeyError(
                "Column 'filename' not found in the parquet file. "
                "Check the file schema or rename the column during writing."
            )

    return set(df.get_column("filename").to_list())


df = pd.read_csv("all_accuracy_VUS_PR.csv")

source_folder = "data_parquet"

########################################################################################################################
#                                                                                                                      #
#                                    List of series to iterate over                                                    #
#                                                                                                                      #
########################################################################################################################
a_filename_benchmark = df["filename"].values
a_dataset_benchmark = df["dataset"].values
del df

l_dataset = []
l_filename = []
for dataset in get_all_datasets():
    for filename in get_series_in_dataset(dataset):
        l_dataset.append(dataset)
        l_filename.append(filename+".out")
a_dataset = np.array(l_dataset)
a_filename = np.array(l_filename)
del l_filename, l_dataset

# Test
pairs_benchmark = np.array(list(zip(a_dataset_benchmark, a_filename_benchmark)), dtype=object)
pairs_actual    = np.array(list(zip(a_dataset,            a_filename)),            dtype=object)
set_actual = set(map(tuple, pairs_actual))
is_present = np.array([tuple(p) in set_actual for p in pairs_benchmark])
missing_idx = np.where(~is_present)[0]
if missing_idx.size == 0:
    print("✅ All (dataset, filename) pairs from the benchmark are present.")
else:
    print(f"❌ {missing_idx.size} pair(s) missing from the current set:")
    for i in missing_idx:
        ds, fn = pairs_benchmark[i]
        print(f"  - index {i}: (dataset={ds!r}, filename={fn!r})")


order = np.argsort(a_dataset, kind="mergesort")
a_dataset = a_dataset[order]
a_filename = a_filename[order]

########################################################################################################################
#                                                                                                                      #
#                                    Iteration, metric calculation, and score storage                                  #
#                                                                                                                      #
########################################################################################################################

# Define a_filename and a_dataset
a_filename_to_compute, a_dataset_to_compute = [],[]

dataset_old = ""
df_all_scores = None           # <-- if you use it to accumulate then save_scores
filenames_present = set()      # <-- set of filenames already present (from Polars)


for filename, dataset in tqdm(zip(a_filename, a_dataset),
                              total=len(a_filename),
                              desc="Progression"):
    if dataset != dataset_old:
        dataset_old = dataset
        print(dataset)
        filenames_present = load_filenames_polars(dataset)

    # O(1) membership test via the set
    if filename not in filenames_present:
        a_filename_to_compute.append(filename)
        a_dataset_to_compute.append(dataset)


# Exec

i=0
dataset_old = ""
for filename, dataset in tqdm(zip(a_filename_to_compute, a_dataset_to_compute), total=len(a_filename_to_compute), desc="Progression"):

    if dataset_old != dataset:
        if dataset_old != "":
            save_scores(df_all_scores, dataset_old)
            del df_all_scores
            gc.collect()
            df_all_scores = None
        dataset_old = dataset
        df_all_scores = load_scores(dataset)

    data, label = load_series(dataset, filename[:-4])

    data = data.astype(float)
    label = label.astype(int)

    slidingWindow = load_window_size(dataset, filename[:-4])
    X_data = Window(window=slidingWindow).convert(data).to_numpy()

    clf = model(**dict_parameters)
    clf.fit(X_data)
    df_score = clf.decision_scores_
    df_score_i = pd.DataFrame(index=np.arange(len(X_data)+len(X_data[0])-1), data={"label":label})

    for col in df_score.columns:
        score = np.array(df_score[col])
        score = MinMaxScaler(feature_range=(0, 1)).fit_transform(score.reshape(-1, 1)).ravel() #TODO try without
        score = np.array(
            [score[0]] * math.ceil((slidingWindow - 1) / 2) + list(score) + [score[-1]] * ((slidingWindow - 1) // 2))
        df_score_i[col] = score

    df_score_i["dataset"] = [dataset] * len(df_score_i)
    df_score_i["filename"] = [filename] * len(df_score_i)
    df_score_i["point"] = np.arange(len(df_score_i))
    df_score_i.set_index(["point", "dataset", "filename"], inplace = True)

    df_all_scores = pd.concat([df_all_scores, df_score_i]) if df_all_scores is not None else df_score_i

    i += 1
    if i % 2 == 0:
        save_scores(df_all_scores, dataset)



########################################################################################################################
#                                                                                                                      #
#                                                 Score Saving                                                         #
#                                                                                                                      #
########################################################################################################################
save_scores(df_all_scores, dataset)