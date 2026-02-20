# Standard library imports
from __future__ import division, print_function
from typing import List

# Third-party imports
import numpy as np
from sklearn.utils.validation import check_is_fitted

# Project-specific imports
from TSB_UAD.models.detectorB import DetectorB


def compute_scores_on_features(
    sample: List[float],
    window_size: int = 100,
    repetition_threshold: int = 25,
    is_step: bool = True,
    is_online: bool = True
) -> list:
    """
    Computes anomaly scores over a list of features, dispatching to the appropriate
    online or offline calculation method.
    """
    if not is_step:
        if is_online:
            # Online, full history: compare each point to all its predecessors.
            return [compute_scores_on_sample(sample[:i], x, repetition_threshold) for i, x in enumerate(sample)]
        else:
            # Offline, full series: compare each point to all other points in the series.
            return [compute_scores_on_sample(np.concatenate((sample[:i], sample[i + 1:])), x, repetition_threshold) for i, x in enumerate(sample)]
    else:
        if is_online:
            # Online, stepped history: compare each point to a subset of its predecessors.
            return [compute_scores_on_sample(sample[i % window_size:i:window_size], x, repetition_threshold) for i, x in enumerate(sample)]
        else:
            # Offline, stepped series: compare each point to a subset of other points.
            return [compute_scores_on_sample(np.concatenate((sample[i % window_size:i:window_size], sample[i + window_size:window_size])), x, repetition_threshold) for i, x in enumerate(sample)]


def compute_scores_on_sample(sample: List[float], test_value: float, repetition_threshold: int = 100) -> float:
    """
    Computes the ASHES anomaly score for a single test value against a sample of historical data.

    Args:
        sample (List[float]): A list or array of historical data points.
        test_value (float): The single data point to be scored.
        repetition_threshold (int): A threshold on the rank 'K' to limit the detection
                                    of anomalies. Defaults to 100.

    Returns:
        float: The computed anomaly score for the test value. A higher score
               indicates a higher likelihood of being an anomaly.
    """
    # Step 1: Calculate the rank K.
    # K is the minimum number of points in the sample that are strictly
    # greater or strictly smaller than the test value.
    k_max = np.count_nonzero(sample - test_value >= 0) + 1
    k_min = np.count_nonzero(sample - test_value <= 0) + 1
    k = min(k_max, k_min)

    # If the rank K is too high or the sample is too small, the point is not an anomaly.
    if k > repetition_threshold or 2 * k + 1 >= np.count_nonzero(~np.isnan(sample)):
        return 0.0

    # Step 2: Filter the sample by removing the (K-1) most extreme values.
    for _ in range(k - 1):
        sample = np.delete(sample, np.nanargmax(sample))
        sample = np.delete(sample, np.nanargmin(sample))

    # Step 3: Calculate the detection value based on the filtered sample.
    max_end = np.nanmax(sample)
    min_end = np.nanmin(sample)
    max_test = np.nanmax(np.append(test_value, max_end))
    min_test = np.nanmin(np.append(test_value, min_end))

    if max_test == min_test:
        return 0.0
    
    detection = (max_end - min_end) / (max_test - min_test)

    # Step 4: Compute the final score using the ASHES formula.
    return 0.5 ** (k - 1) - detection * (0.5 ** k)


class ASHES_ONLINE(DetectorB):
    """
    ASHES (Anomaly Scoring with Human-in-the-loop Explanations) Detector.
    This class implements the online version of the ASHES algorithm. It processes
    data by creating a set of features from windowed time series data and then
    applies the ASHES scoring function to each feature series.

    The final score is the average of the scores from all features.
    """

    def __init__(self, is_online: bool = False, n_repetition: int = 25, is_step: bool = True):
        """
        Initializes the ASHES_ONLINE detector.

        Args:
            is_online (bool): Controls whether the scoring is performed in an online
                              or offline manner. Defaults to False.
            n_repetition (int): The repetition threshold used in the underlying
                                `compute_scores_on_sample` function. Defaults to 25.
            is_step (bool): Controls the behavior of feature score calculations.
                            Defaults to True.
        """
        super().__init__()
        self.model_name = 'ASHES_ONLINE'
        self.is_online = is_online
        self.n_repetition = n_repetition
        self.is_step = is_step

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        """
        Fits the detector on the input data. For ASHES, this involves computing
        the anomaly scores for the provided data.

        Args:
            X (np.ndarray): A 2D array of shape (n_samples, n_features), where
                            n_samples is the number of windows and n_features is
                            the window size (subsequence length).
            y (np.ndarray, optional): Ignored. Present for API consistency.

        Returns:
            self: The fitted estimator with `decision_scores_` populated.
        """
        # Initialize an array to accumulate scores.
        out_scores = np.zeros(len(X[:, 0]))

        # --- Feature Engineering ---
        # The algorithm computes several statistical features from the windowed data.
        
        # Feature: Difference between consecutive windows
        diffs = np.diff(X, axis=1)

        # Feature: Difference between the start of the current window and the end of the previous one
        n_samples, window_size = X.shape
        a = X[1:, 0]
        b = X[:-1, -1]
        valid = np.isfinite(a) & np.isfinite(b)
        diff_step1 = np.full(n_samples, np.nan, dtype=float)
        tmp = np.full(n_samples - 1, np.nan, dtype=float)
        tmp[valid] = a[valid] - b[valid]
        diff_step1[1:] = tmp

        # A list containing all engineered feature series
        feature_series_list = [
            X.mean(axis=1),
            X.std(axis=1),
            X.max(axis=1) - X.min(axis=1),
            X.max(axis=1),
            X.min(axis=1),
            np.isnan(X).sum(axis=1),
            diffs.max(axis=1),
            diffs.min(axis=1),
            diffs.mean(axis=1),
            diff_step1
        ]
        n_features = len(feature_series_list)

        # --- Score Aggregation ---
        # Compute ASHES scores for each feature series and sum them up.
        for feature_series in feature_series_list:
            out_scores += compute_scores_on_features(
                feature_series,
                window_size=window_size,
                repetition_threshold=self.n_repetition,
                is_step=self.is_step,
                is_online=self.is_online
            )

        # Normalize the final scores by the number of features.
        if n_features > 0:
            out_scores /= n_features

        self.decision_scores_ = out_scores
        return self

    def decision_function(self, X: np.ndarray):
        """
        Predicts the raw anomaly score of X using the fitted detector.
        Note: For this specific implementation, the scores are pre-computed in `fit`.
        This method is not used for re-prediction and is kept for API consistency.
        """
        check_is_fitted(self, ['decision_scores_'])
        # This part seems to be a placeholder from a template and might not be
        # directly applicable as `self.detector_` is not defined.
        # Returning self.decision_scores_ would be more appropriate if this
        # method were to be used.
        # return invert_order(self.detector_.decision_function(X))
        raise NotImplementedError("Decision function is not implemented for this detector. Use `fit` to compute scores.")

    # The following methods are placeholders for scikit-learn API compatibility
    # and are not implemented for this detector.
    def estimators_(self):
        """Not implemented for this detector."""
        raise NotImplementedError("This attribute is not available for the ASHES_ONLINE detector.")

    def estimators_samples_(self):
        """Not implemented for this detector."""
        raise NotImplementedError("This attribute is not available for the ASHES_ONLINE detector.")

    def max_samples_(self):
        """Not implemented for this detector."""
        raise NotImplementedError("This attribute is not available for the ASHES_ONLINE detector.")
