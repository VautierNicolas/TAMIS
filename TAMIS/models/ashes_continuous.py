from __future__ import division
from __future__ import print_function

from sklearn.utils.validation import check_is_fitted

from TSB_UAD.utils.utility import invert_order
from TSB_UAD.models.detectorB import DetectorB

import numpy as np
from typing import List

def compute_scores_series(x, nan_policy: str = "propagate"):
    """
    Vectorized implementation of the ASHES algorithm on a univariate series.

    Parameters
    ----------
    x : array-like (1D)
        Series of float values, may contain NaNs.
    nan_policy : {"propagate", "zero"}
        - "propagate": returns NaN when x[i] is NaN
        - "zero": returns 0 when x[i] is NaN

    Returns
    -------
    scores : np.ndarray (1D)
        Score for each point in the series.
    """
    x = np.asarray(x, dtype=float)
    n_total = x.size

    scores_out = np.zeros(n_total, dtype=float)

    valid_mask = ~np.isnan(x)
    if not np.any(valid_mask):
        if nan_policy == "propagate":
            return np.full(n_total, np.nan)
        return scores_out

    xv = x[valid_mask]
    n = xv.size

    # Case too small: we can't remove "K-1" extremes, or even exclude properly
    if n <= 2:
        if nan_policy == "propagate":
            scores_out[~valid_mask] = np.nan
        return scores_out

    # Stable sort to assign a unique position to each element (useful for duplicates)
    order = np.argsort(xv, kind="mergesort")
    sv = xv[order]  # sorted values
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)  # position (sorted index) of each xv[i]

    # "Full" counts (including the element itself):
    # le = #<= x ; ge = #>= x
    le = np.searchsorted(sv, xv, side="right")
    ge = n - np.searchsorted(sv, xv, side="left")

    # As shown: K (on sample excluding i) = min(le_full, ge_full)
    K = np.minimum(le, ge).astype(int)

    # Size of the "other" sample
    m = n - 1

    # # Same condition as in your code:
    # # if K > threshold or 2*K+1 >= count_non_nan(sample_excluding_i): return 0
    # invalid = (K > repetition_threshold) | (2 * K + 1 >= m) | (m <= 0)

    # Prepare indices for min_end/max_end (order statistics on "others")
    # - min_end = K-th smallest of others  => index (K-1) in the sorted list of others
    # - max_end = K-th largest of others  => index (m-K) in the sorted list of others
    # Then map to indices of the full sorted list by "skipping" the element to be excluded.
    t_min = K
    idx_min_full = t_min  # + (t_min >= pos)  # skips the excluded element if necessary

    t_max = m - K
    idx_max_full = t_max  # + (t_max >= pos)

    # To avoid any issues with invalid inputs (K too large, etc.),
    # we clip, and then overwrite invalid scores with 0 later.
    idx_min_full = np.clip(idx_min_full, 0, n - 1)
    idx_max_full = np.clip(idx_max_full, 0, n - 1)

    min_end = sv[idx_min_full]
    max_end = sv[idx_max_full]

    # Detection calculation (same logic as your function)
    max_test = np.maximum(xv, max_end)
    min_test = np.minimum(xv, min_end)
    denom = (max_test - min_test)
    num = (max_end - min_end)

    # detection = (max_end - min_end) / (max_test - min_test) ; if denom==0 => 0
    # detection = np.where(denom == 0, 0.0, (max_end - min_end) / denom)
    # Make sure to use a float dtype
    detection = np.divide(
        num, denom,
        out=np.zeros_like(denom, dtype=float),  # output value where condition is False
        where=denom != 0  # only divide where den != 0
    )

    # score = 0.5**(K-1) - detection * 0.5**K ; if denom==0 => 0
    powK = np.power(0.5, K, dtype=float)
    score_v = np.where(
        denom <= 0,
        0.0,
        (2.0 * powK) - (detection * powK)  # = 0.5**(K-1) - detection*0.5**K
    )

    # Place results back into the output vector
    scores_out[valid_mask] = score_v

    if nan_policy == "propagate":
        scores_out[~valid_mask] = np.nan
    else:
        scores_out[~valid_mask] = 0.0

    return scores_out

def compute_scores_on_features(sample: List[float], window_size:int=100, is_step:bool=True) -> float:

    if not is_step:
        return compute_scores_series(sample)
    else:
        out = np.zeros(sample.size, dtype=float)
        for i in range(window_size):
            out[i::window_size] = compute_scores_series(sample[i::window_size])
        return out

class ASHES_CONTINUOUS(DetectorB):
    """Wrapper of scikit-learn IsolationForest Class with more functionalities.

    Parameters
    ----------

    
    Attributes
    ----------
    decision_scores_ : numpy array of shape (n_samples,)
        The outlier scores of the training data.
        The higher, the more abnormal. Outliers tend to have higher
        scores. This value is available once the detector is
        fitted.
    estimators_ : list of DecisionTreeClassifier
        The collection of fitted sub-estimators.
    estimators_samples_ : list of arrays
        The subset of drawn samples (i.e., the in-bag samples) for each base
        estimator.
    max_samples_ : integer
        The actual number of samples
    threshold_ : float
        The threshold is based on ``contamination``. It is the
        ``n_samples * contamination`` most abnormal samples in
        ``decision_scores_``. The threshold is calculated for generating
        binary outlier labels.
    labels_ : int, either 0 or 1
        The binary labels of the training data. 0 stands for inliers
        and 1 for outliers/anomalies. It is generated by applying
        ``threshold_`` on ``decision_scores_``.
    """

    def __init__(self, is_step:bool = True):

        self.model_name = 'ASHES_CONTINUOUS'
        self.is_step = is_step

    def fit(self, X, y=None):
        """Fit detector. y is ignored in unsupervised methods.

        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            The input samples (time series length). n_features corresponds to the subsequence length.
        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # validate inputs X and y (optional)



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

        # create different dataframe, one for each feature
        l_F = [
            X.mean(axis=1),
            X.std(axis=1),
            X.max(axis=1) - X.min(axis=1),
            X.max(axis=1),
            X.min(axis=1),
            np.isnan(X).sum(axis=1),
            diffs.max(axis=1),
            diffs.min(axis=1),
            diffs.mean(axis=1),
            diff
        ]

        # create an empty list for output
        out_sum = np.empty((len(l_F), n), dtype=float)

        for i, F in enumerate(l_F):
            out_sum[i:] = compute_scores_on_features(F, window_size=slidingWindow, is_step=self.is_step).astype(float)


        # Average ignoring NaNs (0 if no valid values)
        out = np.nanmean(out_sum, axis=0)

        self.decision_scores_ = out
        return self

    def decision_function(self, X):
        """Predict raw anomaly score of X using the fitted detector.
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
