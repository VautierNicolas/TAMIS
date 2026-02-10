import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os

from TAMIS.models.ashes_continuous import ASHES_CONTINUOUS
from TSB_UAD.models.feature import Window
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
X_data = Window(window = slidingWindow).convert(data).to_numpy()

modelName='ASHES_CONTINUOUS'
clf = ASHES_CONTINUOUS()
x = X_data
clf.fit(x)
score = clf.decision_scores_

# Post processing
score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
score = np.array([score[0]]*math.ceil((slidingWindow-1)/2) + list(score) + [score[-1]]*((slidingWindow-1)//2))

# save result as figure
plotFig(data, label, score, slidingWindow, fileName=name, modelName=modelName)
plt.savefig(modelName+'.png')
plt.close()
