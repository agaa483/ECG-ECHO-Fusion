"""Extract features from both pretrained models and cache them to disk."""

import gc
import logging
import os

import numpy as np
import pandas as pd
import torch

from .data import FusionDataset
from .models import ECGFeatureExtractor, EchoFeatureExtractor

logger = logging.getLogger(__name__)


def extract_and_cache_features(
    df: pd.DataFrame,
    cache_dir: str,
    stats_path: str,
    ecg_model_path: str,
    echo_model_path: str,
    ecg_batch_size: int = 64,
    echo_batch_size: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract features from both pretrained models for every row in df.
    Caches results to disk so subsequent runs skip extraction.

    Returns:
        ecg_feats  (N, 128)
        echo_feats (N, 1024)
        labels     (N,)
    """
    os.makedirs(cache_dir, exist_ok=True)
    ecg_cache = os.path.join(cache_dir, "ecg_features.npy")
    echo_cache = os.path.join(cache_dir, "echo_features.npy")
    label_cache = os.path.join(cache_dir, "labels.npy")
    index_cache = os.path.join(cache_dir, "index.npy")

    # Check if cache exists and matches current dataframe
    if all(os.path.exists(p) for p in [ecg_cache, echo_cache, label_cache, index_cache]):
        cached_idx = np.load(index_cache)
        if np.array_equal(cached_idx, df.index.values):
            logger.info("Loading cached features from %s", cache_dir)
            return np.load(ecg_cache), np.load(echo_cache), np.load(label_cache)

    logger.info("Extracting features (this may take a while)...")

    # ---- ECG features (TensorFlow) ----
    logger.info("Loading ECG feature extractor...")
    ecg_extractor = ECGFeatureExtractor(model_path=ecg_model_path)

    dataset = FusionDataset(df, stats_path=stats_path)

    ecg_feats_list = []
    echo_inputs = []
    labels = []

    for i in range(len(dataset)):
        try:
            ecg_signal, echo_video, age = dataset[i]
            ecg_feats_list.append(ecg_signal.numpy())
            echo_inputs.append(echo_video.numpy())
            labels.append(age.item())
        except Exception as e:
            logger.warning("Skipping index %d: %s", i, e)
            ecg_feats_list.append(None)
            echo_inputs.append(None)
            labels.append(None)

    # Filter out failed samples
    valid = [i for i in range(len(labels)) if labels[i] is not None]
    logger.info("Successfully loaded %d / %d samples", len(valid), len(dataset))

    ecg_batch = np.stack([ecg_feats_list[i] for i in valid])   # (N, 1000, 12)
    labels_arr = np.array([labels[i] for i in valid], dtype=np.float32)

    # Extract ECG features in batches
    ecg_all = []
    for start in range(0, len(ecg_batch), ecg_batch_size):
        batch = ecg_batch[start : start + ecg_batch_size]
        ecg_all.append(ecg_extractor.extract(batch))
    ecg_feats = np.concatenate(ecg_all, axis=0)  # (N, 128)
    logger.info("ECG features extracted: %s", ecg_feats.shape)

    # Free TF memory
    del ecg_extractor
    gc.collect()

    # ---- Echo features (PyTorch) ----
    logger.info("Loading Echo feature extractor...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    echo_extractor = EchoFeatureExtractor(checkpoint_path=echo_model_path, device=device)

    echo_all = []
    for start in range(0, len(valid), echo_batch_size):
        batch_indices = valid[start : start + echo_batch_size]
        batch = torch.from_numpy(
            np.stack([echo_inputs[i] for i in batch_indices])
        )
        feats = echo_extractor.extract(batch)
        echo_all.append(feats)
    echo_feats = np.concatenate(echo_all, axis=0)  # (N, 1024)
    logger.info("Echo features extracted: %s", echo_feats.shape)

    del echo_extractor
    torch.cuda.empty_cache()

    # Save cache
    np.save(ecg_cache, ecg_feats)
    np.save(echo_cache, echo_feats)
    np.save(label_cache, labels_arr)
    np.save(index_cache, df.index.values)
    logger.info("Features cached to %s", cache_dir)

    return ecg_feats, echo_feats, labels_arr
