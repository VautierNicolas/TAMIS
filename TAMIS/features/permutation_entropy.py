import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def compute_permutation_entropy(windowed_data, tau=1, dimension=5):
    """
    For each window, calculates the permutation entropy in a vectorized manner.
    This version is compatible with older NumPy versions and fixes the axis issue.
    """
    # Create the subwindows (or "chunks") for each window.
    # The shape will be (n_windows, n_subwindows, dimension)
    # 1. Create all possible overlapping windows
    all_subwindows = sliding_window_view(windowed_data, window_shape=(1, dimension))

    # 2. Manually select every 'tau'-th window and remove the unnecessary dimension
    subwindows = all_subwindows[:, ::tau, :, :].squeeze(axis=2)

    # Get the permutations for all subwindows at once
    permutations = np.argsort(np.argsort(subwindows, axis=2), axis=2)

    # Helper function to calculate entropy on a single 2D permutation matrix
    def get_entropy_for_permutation_matrix(perm_matrix):
        # The core optimization: treat each permutation array (row) as a single item
        # by creating a 'void' view. This allows np.unique to work on rows.
        void_view = np.ascontiguousarray(perm_matrix).view(
            np.dtype((np.void, perm_matrix.dtype.itemsize * perm_matrix.shape[1])))
        _, counts = np.unique(void_view, return_counts=True)

        # Calculate probabilities and entropy
        probs = counts / len(perm_matrix)
        return -np.sum(probs * np.log(probs))

    # Apply the entropy calculation to each window's matrix of permutations.
    # This loop iterates over the first axis of the `permutations` array.
    entropies = [get_entropy_for_permutation_matrix(p_matrix) for p_matrix in permutations]

    return np.array(entropies)