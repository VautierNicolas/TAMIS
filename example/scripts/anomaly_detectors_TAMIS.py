import matplotlib.pyplot as plt
import pandas as pd
import os

from TAMIS.models.tamis import TAMIS
from TSB_UAD.utils.slidingWindows import find_length
from TSB_UAD.utils.visualisation import plotFig

dataset = "ECG"
filename = "MBA_ECG805_data.out"

# Data Preprocessing
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
filepath = os.path.join(_project_root, 'data', 'TSB', 'data', dataset, filename)

# --- Diagnosis Step ---
print(f"Attempting to access: {filepath}")
if not os.path.exists(filepath):
    raise FileNotFoundError(f"Diagnosis: File does not exist at the constructed path: {filepath}")
# --- End Diagnosis ---

df = pd.read_csv(filepath, header=None).dropna().to_numpy()

name = os.path.basename(filepath)
max_length = 10000

data = df[:max_length,0].astype(float)
label = df[:max_length,1]

slidingWindow = find_length(data)

modelName='TAMIS'
clf = TAMIS()
x = data
clf.fit(x)
score = clf.decision_scores_

# save result as figure
plotFig(data, label, score, slidingWindow, fileName=name, modelName=modelName)
plt.savefig(modelName+'.png')
plt.close()
