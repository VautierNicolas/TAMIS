# Standard library imports
import os
import sys
import math

# Third-party imports
import numpy as np
from sklearn.utils.validation import check_is_fitted
import pandas as pd
from xgboost import XGBClassifier

# --- Project-specific Imports ---
# Add project root to the Python path to enable sibling imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from TSB_UAD.models.detectorB import DetectorB
from TSB_UAD.utils.slidingWindows import find_length
from TSB_UAD.models.feature import Window

# Import feature and score computation functions
from TAMIS.models_on_features.tamis_main import compute_scores_on_features, compute_remove_nan
from TAMIS.features.benford_correlation import benford_correlation_sliding
from TAMIS.features.fourier_entropy import spectral_entropy_sliding
from TAMIS.features.has_duplicate_min import has_duplicate_min
from TAMIS.features.last_location_of_maximum import last_location_of_maximum
from TAMIS.features.longest_strike_above_mean import longest_strike_above_mean, longest_strike_below_mean
from TAMIS.features.mean_change import mean_change
from TAMIS.features.sum_of_reoccuring_values import sum_of_reoccurring_values
from TAMIS.features.variation_coefficient import variation_coefficient
from TAMIS.features.permutation_entropy import permutation_entropy

# --- Constants and Configuration ---
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH = os.path.abspath(os.path.join(_THIS_DIR, 'TAMIS_model.json'))
BASE_MODELS = ["ASHES", "KDE"]


class TAMIS(DetectorB):
    """
    TAMIS (Time-Aware Meta-learning for Interpretable Scoring) Detector.

    This class serves as a high-level meta-detector. It does not perform training.
    Instead, it orchestrates a two-stage process:
    1. It calculates a rich set of features from the raw time series.
    2. It feeds these features into a pre-trained XGBoost model to generate the
       final anomaly scores.
    This encapsulates the entire TAMIS scoring pipeline into a single, consistent
    detector interface.
    """

    def __init__(self, is_step: bool = True):
        """
        Initializes the TAMIS detector by loading the pre-trained XGBoost model.

        Args:
            is_step (bool): A parameter controlling the behavior of underlying
                            feature score calculations.
        
        Raises:
            FileNotFoundError: If the pre-trained model file is not found at the
                               expected path.
        """
        super().__init__()
        self.model_name = 'TAMIS'
        self.is_step = is_step
        
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(f"TAMIS model file not found at: {_MODEL_PATH}")
            
        self.xgb_model = XGBClassifier()
        self.xgb_model.load_model(_MODEL_PATH)

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        """
        Computes anomaly scores for a given time series.

        This method implements the full TAMIS inference pipeline: it converts the
        raw time series into a matrix of feature-based scores and then uses the
        pre-trained XGBoost model to predict final anomaly probabilities.

        Args:
            X (np.ndarray): The input time series, expected as a 1D NumPy array.
            y (np.ndarray, optional): Ignored. Present for API consistency.

        Returns:
            self: The instance of the detector with `decision_scores_` populated.
        """
        print("TAMIS: Preparing features for the XGBoost model...")
        
        # Step 1: Create a sliding window view of the raw time series.
        sliding_window = find_length(X)
        X_windowed = Window(window=sliding_window).convert(X).to_numpy()

        # Step 2: Engineer the full set of features, replicating the logic used during training.
        # This involves calculating statistics on the windowed data.
        diffs = np.diff(X_windowed, axis=1)
        n, m = X_windowed.shape
        a = X_windowed[1:, 0]
        b = X_windowed[:-1, -1]
        valid = np.isfinite(a) & np.isfinite(b)
        diff = np.empty(n, dtype=float)
        diff[0] = np.nan
        tmp = np.empty(n - 1, dtype=float)
        tmp[valid] = a[valid] - b[valid]
        diff[1:] = tmp

        # A dictionary holding all engineered features before scoring
        feature_dict = {
            "val_mean": X_windowed.mean(axis=1), "val_std": X_windowed.std(axis=1),
            "amplitude": X_windowed.max(axis=1) - X_windowed.min(axis=1),
            "val_max": X_windowed.max(axis=1), "val_min": X_windowed.min(axis=1),
            "missing_values": np.isnan(X_windowed).sum(axis=1),
            "diff_max": diffs.max(axis=1), "diff_min": diffs.min(axis=1),
            "diff_mean": diffs.mean(axis=1), "diff_step1": diff,
            "sum_reocurring_values": np.apply_along_axis(lambda x: compute_remove_nan(x, sum_of_reoccurring_values), axis=1, arr=X_windowed),
            "benford_correlation": benford_correlation_sliding(X, sliding_window),
            "fourier_entropy": spectral_entropy_sliding(X, sliding_window),
            "longest_strike_above_mean": np.apply_along_axis(lambda x: compute_remove_nan(x, longest_strike_above_mean), axis=1, arr=X_windowed),
            "mean_change": np.apply_along_axis(lambda x: compute_remove_nan(x, mean_change), axis=1, arr=X_windowed),
            "last_location_of_max": np.apply_along_axis(lambda x: compute_remove_nan(x, last_location_of_maximum), axis=1, arr=X_windowed),
            "variation_coefficient": variation_coefficient(X_windowed),
            "permutation_entropy": np.apply_along_axis(lambda x: compute_remove_nan(x, permutation_entropy), axis=1, arr=X_windowed),
            "has_duplicate_min": np.apply_along_axis(lambda x: compute_remove_nan(x, has_duplicate_min), axis=1, arr=X_windowed).astype(float),
            "longest_strike_below_mean": np.apply_along_axis(lambda x: compute_remove_nan(x, longest_strike_below_mean), axis=1, arr=X_windowed),
        }
        
        # Step 3: Compute scores on each feature using the base models (KDE, ASHES).
        score_results = {}
        for model_name in BASE_MODELS:
            for feature_name, feature_data in feature_dict.items():
                column_name = f"{model_name}#{feature_name}"
                score_results[column_name] = compute_scores_on_features(
                    model_name, feature_data, window_size=sliding_window, is_step=self.is_step
                )

        # Assemble the final feature matrix for the XGBoost model.
        df_scores = pd.DataFrame(score_results)
        
        # Ensure the column order strictly matches the order used during training.
        expert_features = ["val_mean", "val_std", "amplitude", "val_max", "val_min", "missing_values", "diff_max",
                           "diff_min", "diff_mean", "diff_step1"]
        tsad_based_features = ["sum_reocurring_values", "benford_correlation", "fourier_entropy",
                               "longest_strike_above_mean", "mean_change", "last_location_of_max",
                               "variation_coefficient", "permutation_entropy", "has_duplicate_min",
                               "longest_strike_below_mean"]
        l_features_to_keep = expert_features + tsad_based_features
        l_detector = ["KDE", "ASHES"]
        feature_names = [f"{detector}#{feature}" for detector in l_detector for feature in l_features_to_keep]

        X_features = df_scores[feature_names].to_numpy()

        # Step 4: Perform inference with the pre-trained XGBoost model.
        print("TAMIS: Performing inference with XGBoost model...")
        # We predict probabilities and take the second column, which corresponds to the 'anomaly' class.
        final_scores_windowed = self.xgb_model.predict_proba(X_features)[:, 1]
        
        # Step 5: Pad the windowed scores to match the length of the original time series.
        # This ensures the output can be aligned with the input series.
        padding_start = math.ceil((sliding_window - 1) / 2)
        padding_end = (sliding_window - 1) // 2
        
        padded_scores = np.array(
            [final_scores_windowed[0]] * padding_start +
            list(final_scores_windowed) +
            [final_scores_windowed[-1]] * padding_end
        )
        
        self.decision_scores_ = padded_scores
        
        print("TAMIS: Score computation complete.")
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
