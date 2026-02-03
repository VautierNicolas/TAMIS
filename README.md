# ASHES: Anomaly Scoring based on Historical ExtremeS

This repository contains the official Python implementation of **ASHES**, the anomaly detection algorithm introduced in the paper:

> **From Benchmarks to Production: Transferring Time Series Anomaly Detection Methods for Electricity Production Monitoring** > *Submitted to ICDE 2025*

ASHES is a lightweight, interpretable, and scalable anomaly detector designed for industrial time series. It decouples the **Extremity Rank ($K$)** from the **Relative Amplitude ($r$)** to detect both extreme events and subtle contextual anomalies within a feature space.

## Prerequisite: TSB-UAD Dependency

This implementation is built upon the architecture of the **TSB-UAD (Time Series Benchmark for Unsupervised Anomaly Detection)** library, specifically using the `DetectorB` base class.

To use ASHES, you must integrate it into a TSB-UAD compatible structure:
1.  Clone or download the [TSB-UAD Repository](https://github.com/TheDatumOrg/TSB-UAD).
2.  Place the `ashes_*.py` files in the appropriate detector directory (e.g., `TSB_UAD/models/`).
3.  Ensure `detectorB.py` and `utils/utility.py` are accessible in your Python path, as ASHES imports them:
   
    ```python
    from .detectorB import DetectorB
    from ..utils.utility import invert_order
    ```

## Repository Structure

The repository provides two implementations of the algorithm, tailored for different use cases:

* **`ashes_continuous.py`**: A **vectorized, high-performance** implementation.
    * *Best for:* Batch processing, retrospective analysis, and large historical datasets.
    * *Method:* Uses efficient sorting and numpy vectorization to compute scores across the entire series at once.
* **`ashes_online.py`**: An **iterative** implementation.
    * *Best for:* Streaming simulations and production scenarios requiring strict "past-only" knowledge.
    * *Method:* Computes the score for each window relative strictly to the history available at that specific time step (no look-ahead).

## Installation & Requirements

The code relies on standard Python data science libraries.

```bash
pip install numpy scikit-learn
```

## Usage

ASHES expects input data `X` as a **2D numpy array** of shape `(n_samples, window_size)`. Each row represents a time series window (e.g., a daily profile of 48 points).

### 1. Feature Extraction
ASHES automatically computes a set of 10 statistical features internally for every window (Mean, Std, Range, Max, Min, NaN count, and derivative statistics). **You do not need to pre-compute features**; simply pass the raw time series windows.

### 2. Using `ASHES_CONTINUOUS` (Batch Mode)

Use this version for fast evaluation on historical datasets.

```python
import numpy as np
from ashes_continuous import ASHES_CONTINUOUS

# Generate dummy data: 100 days (samples), 48 measures per day
X = np.random.rand(100, 48)

# Initialize the detector
# is_step=True treats data as sliding windows/steps
detector = ASHES_CONTINUOUS(is_step=True)

# Fit and score
detector.fit(X)

# Access scores
# Higher scores = more abnormal
scores = detector.decision_scores_
print(f"Computed {len(scores)} anomaly scores.")
```

### 3. Using `ASHES_ONLINE` (Streaming Mode)

Use this version to simulate a strict online environment where future data is unknown.

```python
import numpy as np
from ashes_online import ASHES_ONLINE

# Generate dummy data
X = np.random.rand(100, 48)

# Initialize the detector
# is_online=True ensures the score depends ONLY on past data
detector = ASHES_ONLINE(is_online=True, n_repetition=25)

# Fit and score
detector.fit(X)

scores = detector.decision_scores_
print(f"Computed {len(scores)} online anomaly scores.")
```

## Citation

```bibtex
@inproceedings{tamis2025,
  title={From Benchmarks to Production: Transferring Time Series Anomaly Detection Methods for Electricity Production Monitoring},
  author={Vautier, Nicolas and Caron, Paul and Xhepi, Nardi and Bizeul, Félicie and Boumghar, Manel and Degouy, Christophe and Boniol, Paul},
  booktitle={ICDE},
  year={2025}
}
