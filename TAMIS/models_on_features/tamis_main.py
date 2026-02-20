from __future__ import division
from __future__ import print_function

import pandas as pd
from sklearn.utils.validation import check_is_fitted

from TAMIS.models_on_features.tamis_kde import compute_kde_series
from TAMIS.models_on_features.tamis_ashes import compute_ashes_series

from TAMIS.features.benford_correlation import benford_correlation_sliding

from TAMIS.features.fourier_entropy import spectral_entropy_sliding
from TAMIS.features.has_duplicate_min import has_duplicate_min
from TAMIS.features.last_location_of_maximum import last_location_of_maximum
from TAMIS.features.longest_strike_above_mean import longest_strike_above_mean, longest_strike_below_mean
from TAMIS.features.mean_change import mean_change
from TAMIS.features.sum_of_reoccuring_values import sum_of_reoccurring_values
from TAMIS.features.variation_coefficient import variation_coefficient
from TAMIS.features.permutation_entropy import permutation_entropy
from TSB_UAD.utils.utility import invert_order
from TSB_UAD.models.detectorB import DetectorB

import numpy as np
from typing import List

########################################################################################################################
#                                             FEATURE COMPUTATION TOOLS                                                #
########################################################################################################################

def compute_remove_nan(bucket, function_to_execute):
    time_series = bucket[~np.isnan(bucket)]

    if len(time_series) > 0:
        return function_to_execute(time_series)
    else:
        return np.nan


########################################################################################################################
#                                            DETECTOR CALCULATION TOOLS                                                #
########################################################################################################################


def compute_scores_on_features(model_name:str, sample: List[float], window_size:int=100, is_step:bool=True) -> float:

    if not is_step:
        if model_name == "ASHES":
            return compute_ashes_series(sample)
        elif model_name == "KDE":
            return compute_kde_series(sample)
        raise Exception(f"Model not implemented : {model_name}")
    else:
        out = np.zeros(sample.size, dtype=float)
        for i in range(window_size):
            if model_name == "ASHES":
                out[i::window_size] = compute_ashes_series(sample[i::window_size])
            elif model_name == "KDE":
                out[i::window_size] = compute_kde_series(sample[i::window_size])
            else:
                raise Exception(f"Model not implemented : {model_name}")
        return out

class TAMIS_PREPA(DetectorB):
    """
    This class is a wrapper for preparing the feature set used by the main TAMIS model.
    It computes a wide range of features and then applies base detectors (like ASHES, KDE)
    on those features to generate a final feature matrix.
    """

    def __init__(self, is_step:bool = True):

        self.model_name = 'TAMIS_PREPA'
        self.is_step = is_step

    def fit(self, X, y=None):
        """
        Fit detector. For this class, "fitting" means computing the full feature matrix.

        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            The input samples (time series length). n_features corresponds to the subsequence length.
        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : object
            Fitted estimator with the `decision_scores_` attribute populated with the feature matrix.
        """
        # (optional) validate inputs X and y

        # Reconstruct the linear time series from the windowed view
        X_linear = np.concatenate([X[0], X[1:, -1]])


        # diffs for feature
        diffs = np.diff(X, axis=1)

        # calc for diff_step_1
        n, m = X.shape
        a = X[1:, 0]
        b = X[:-1, -1]
        valid = np.isfinite(a) & np.isfinite(b)
        diff = np.empty(n, dtype=float)
        diff[0] = np.nan
        tmp = np.empty(n - 1, dtype=float)
        tmp[:] = np.nan
        tmp[valid] = a[valid] - b[valid]
        diff[1:] = tmp

        slidingWindow = m

        # create a dictionary of different features
        dict_F = {
            "val_mean":X.mean(axis=1),
            "val_std":X.std(axis=1),
            "amplitude":X.max(axis=1) - X.min(axis=1),
            "val_max":X.max(axis=1),
            "val_min":X.min(axis=1),
            "missing_values":np.isnan(X).sum(axis=1),
            "diff_max":diffs.max(axis=1),
            "diff_min":diffs.min(axis=1),
            "diff_mean":diffs.mean(axis=1),
            "diff_step1":diff,

            "sum_reocurring_values": np.apply_along_axis(lambda x:compute_remove_nan(x, sum_of_reoccurring_values), axis=1, arr=X),
            "benford_correlation": benford_correlation_sliding(X_linear, slidingWindow),
            "fourier_entropy":spectral_entropy_sliding(X_linear, slidingWindow),
            "longest_strike_above_mean":np.apply_along_axis(lambda x:compute_remove_nan(x, longest_strike_above_mean), axis=1, arr=X),
            "mean_change":np.apply_along_axis(lambda x:compute_remove_nan(x, mean_change), axis=1, arr=X),
            "last_location_of_max":np.apply_along_axis(lambda x:compute_remove_nan(x, last_location_of_maximum), axis=1, arr=X),
            "variation_coefficient":variation_coefficient(X),
            "permutation_entropy":np.apply_along_axis(lambda x:compute_remove_nan(x, permutation_entropy), axis=1, arr=X),
            "has_duplicate_min": np.apply_along_axis(lambda x:compute_remove_nan(x, has_duplicate_min), axis=1, arr=X).astype(float),
            "longest_strike_below_mean":np.apply_along_axis(lambda x:compute_remove_nan(x, longest_strike_below_mean), axis=1, arr=X),
        }
        l_model = ["ASHES", "KDE"]

        results = {}  # dict: column_name -> Series
        for model_name in l_model:
            for feature_name, feature in dict_F.items():
                results[f"{model_name}#{feature_name}"] = compute_scores_on_features(model_name, feature, window_size=slidingWindow, is_step=self.is_step).astype(float)


        df_scores = pd.DataFrame(results)

        self.decision_scores_ = df_scores
        return self

    def decision_function(self, X):
        """
        Predict raw anomaly score of X using the fitted detector.
        The anomaly score of an input sample is computed based on different
        detector algorithms. For consistency, outliers are assigned with
        larger anomaly scores.
        
        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            The training input samples. Sparse matrices are accepted only
            if they are supported by the base estimator.
        
        Returns
        -------
        anomaly_scores : numpy array of shape (n_samples,)
            The anomaly score of the input samples.
        """
        check_is_fitted(self, ['decision_scores_', 'threshold_', 'labels_'])
        # invert outlier scores. Outliers comes with higher outlier scores
        return invert_order(self.detector_.decision_function(X))



    def estimators_(self):
        """The collection of fitted sub-estimators.
        Decorator for scikit-learn Isolation Forest attributes.

        :meta private:
        """
        return self.detector_.estimators_


    def estimators_samples_(self):
        """The subset of drawn samples (i.e., the in-bag samples) for
        each base estimator.
        Decorator for scikit-learn Isolation Forest attributes.

        :meta private:
        """
        return self.detector_.estimators_samples_

    def max_samples_(self):
        """The actual number of samples.
        Decorator for scikit-learn Isolation Forest attributes.

        :meta private:
        """
        return self.detector_.max_samples_
