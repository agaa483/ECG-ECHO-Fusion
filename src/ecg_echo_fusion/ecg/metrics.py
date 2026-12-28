"""Age binning and signal-quality metrics."""

import numpy as np

from .config import BIN_EDGES, NUM_BINS


def age_to_bin_index(age):
    """
    Map numeric age to bin index (0 to NUM_BINS-1).
    Uses right-open intervals: [16,20), [20,25), etc.

    This is a critical function - it ensures consistent age binning
    throughout the entire pipeline for balanced training.
    """
    age = np.asarray(age, dtype=float)
    # Clamp ages to valid range [16, 90)
    age = np.clip(age, BIN_EDGES[0], BIN_EDGES[-1] - 1e-6)
    # np.digitize returns 1-based indices, convert to 0-based
    idx = np.digitize(age, BIN_EDGES) - 1
    return np.clip(idx, 0, NUM_BINS - 1).astype(int)


def compute_psnr(y_true, y_pred, data_range=None):
    """
    Peak Signal-to-Noise Ratio - borrowed from image processing.
    Provides additional signal quality metric for age predictions.
    Higher PSNR = better prediction quality.
    """
    if data_range is None:
        data_range = np.max(y_true) - np.min(y_true)

    mse = np.mean((y_true - y_pred) ** 2)
    if mse == 0:
        return float('inf')

    psnr = 20 * np.log10(data_range / np.sqrt(mse))
    return psnr
