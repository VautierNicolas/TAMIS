import pandas as pd
from tqdm import tqdm

from TAMIS.utils.window_utilities import load_window_size
from TSB_UAD.vus.metrics import get_metrics

import warnings

warnings.filterwarnings(
    "ignore",
    message="Series.__getitem__ treating keys as positions is deprecated",
    category=FutureWarning
)

##################################################################
#                                                                #
#                        RUN-TIME VARIABLES                      #
#                                                                #
##################################################################

detector = "TAMIS"

df_scores = pd.read_parquet("scores_choose_wisely.parquet").set_index(["dataset", "filename"])
df_scores = df_scores.sort_index(level=["dataset", "filename"])
l_dataset = df_scores.index.get_level_values("dataset").unique()

##################################################################
#                                                                #
#                            EXECUTION                           #
#                                                                #
##################################################################

rows = []
for dataset in tqdm(l_dataset):
    print(dataset)
    l_filename = df_scores.loc[dataset].index.get_level_values("filename").unique()
    for filename in tqdm(l_filename):
        slidingWindow = load_window_size(dataset, filename[:-4])
        results = get_metrics(df_scores.loc[dataset, filename][detector], df_scores.loc[dataset, filename]["label"], metric="vus", slidingWindow=slidingWindow, version='opt_mem')
        row = {"dataset": dataset, "filename": filename}
        for k, v in results.items():
            row[k] = v
        rows.append(row)

df_metrics = pd.DataFrame(rows)
df_metrics.to_parquet(f"metrics_choose_wisely.parquet")

##################################################################
#                                                                #
#                            CONVERSION                          #
#                                                                #
##################################################################
def save_scores(dict_scores:dict) -> None:
    for metric in dict_scores.keys():
        df = dict_scores[metric]
        df.to_csv(f"all_accuracy_{metric}.csv", index=True)

l_metrics = ["VUS_PR"]
dict_scores = {}

for metric in l_metrics :
    data_path = f"all_accuracy_{metric}.csv"
    df = pd.read_csv(data_path)
    df.set_index(["filename", "dataset"], inplace = True)
    dict_scores[metric] = df

##################################################################
#                                                                #
#                            EXECUTION                           #
#                                                                #
##################################################################

for i, row in df_metrics.iterrows():
    for metric in l_metrics:
        dict_scores[metric].loc[(row["filename"], row["dataset"]), detector] = row[metric]
save_scores(dict_scores)