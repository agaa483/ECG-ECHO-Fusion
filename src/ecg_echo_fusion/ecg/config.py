"""Shared settings and runtime setup for the ECG model."""

import numpy as np
import tensorflow as tf

# 5-year age bins, right-open: [16, 21), [21, 26), ..., [81, 86)
BIN_EDGES = np.arange(16, 91, 5)
NUM_BINS = len(BIN_EDGES) - 1

SEED = 42


def set_seeds(seed=SEED):
    """Seed NumPy and TensorFlow for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_gpu():
    """
    Use the first GPU with memory growth and mixed precision, if there is one.

    Returns True when a GPU was configured. To force CPU, set CUDA_VISIBLE_DEVICES="".
    """
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        print("No GPU detected, using CPU")
        return False

    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
    except RuntimeError as e:
        print(f"GPU configuration error, using defaults: {e}")
        return False

    print(f"Using {gpus[0].name} with mixed precision")
    return True
