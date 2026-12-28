"""Saliency-guided masking: mask ECG regions by gradient magnitude during training."""

import numpy as np
import tensorflow as tf


def apply_saliency_masking(batch_ecgs, saliency_mask, keep_scale=1.0, drop_scale=0.0,
                           noise_std=0.02, flip_prob=0.25, dilate_radius=0):
    """
    Apply saliency-guided augmentation for attention guidance.

    This is like intelligent dropout - instead of randomly masking parts of the signal,
    we mask based on gradient saliency. This forces the model to focus on the most
    informative parts of the ECG while being robust to less important regions.

    Args:
        batch_ecgs: Input ECG batch [B, 1000, 12]
        saliency_mask: Binary mask [1000, 12] where 1=important, 0=less important
        keep_scale: Multiplier for salient regions (usually 1.0)
        drop_scale: Multiplier for non-salient regions (usually 0.0 to zero out)
        noise_std: Add light noise to dropped regions
        flip_prob: Sometimes invert the mask to prevent overfitting
        dilate_radius: Smooth mask edges (in samples)
    """
    B, T, C = batch_ecgs.shape
    mask = saliency_mask.astype(np.float32)

    # Optional dilation to soften mask edges
    if dilate_radius > 0:
        k = 2 * dilate_radius + 1
        kernel = np.ones((k,), dtype=np.float32) / k
        m = np.copy(mask)
        for ch in range(C):
            # Simple 1D convolution for smoothing
            padded = np.pad(m[:, ch], (dilate_radius, dilate_radius), mode='edge')
            m[:, ch] = np.convolve(padded, kernel, mode='valid')
        mask = (m > 0.5).astype(np.float32)

    # Randomly flip mask to prevent overfitting to specific patterns
    if np.random.rand() < flip_prob:
        mask = 1.0 - mask

    # Apply masking to entire batch
    mask_b = np.broadcast_to(mask[None, ...], (B, T, C)).astype(np.float32)
    kept = batch_ecgs * (keep_scale * mask_b)
    dropped = batch_ecgs * (drop_scale * (1.0 - mask_b))

    # Add light noise to non-salient regions for regularization
    if noise_std and noise_std > 0:
        noise = np.random.normal(loc=0.0, scale=noise_std, size=batch_ecgs.shape).astype(np.float32)
        dropped = dropped + noise * (1.0 - mask_b)

    return kept + dropped


def compute_saliency_mask(model, X_sample, percentile_threshold=25):
    """
    Compute gradient-based saliency mask for attention guidance.

    Process:
    1. Forward pass on sample batch
    2. Compute gradients of age prediction w.r.t. input ECG
    3. Take absolute value and average across samples
    4. Create binary mask using percentile threshold

    Args:
        model: Trained model to analyze
        X_sample: ECG samples to compute gradients on
        percentile_threshold: Keep regions above this percentile (25 = top 75%)

    Returns:
        mask: Binary mask [1000, 12] where 1=salient, 0=non-salient
        avg_saliency: Raw saliency values before thresholding
    """
    batch_size = min(32, len(X_sample))
    indices = np.random.choice(len(X_sample), batch_size, replace=False)

    all_saliency = []

    for idx in indices:
        x = X_sample[idx:idx+1]
        x_tensor = tf.convert_to_tensor(x, dtype=tf.float32)

        with tf.GradientTape() as tape:
            tape.watch(x_tensor)
            outs = model(x_tensor)
            # Use age output for gradient computation
            y_pred = outs[0] if isinstance(outs, (list, tuple)) else outs

        grads = tape.gradient(y_pred, x_tensor)
        if grads is not None:
            sal = tf.abs(grads).numpy()[0]  # Shape: [1000, 12]
            all_saliency.append(sal)

    if len(all_saliency) == 0:
        print("WARNING: No gradients computed, returning uniform mask")
        return np.ones((1000, 12), dtype=np.float32), np.ones((1000, 12), dtype=np.float32)

    # Average saliency across samples
    avg_saliency = np.mean(all_saliency, axis=0)

    # Create binary mask based on percentile threshold
    threshold = np.percentile(avg_saliency, percentile_threshold)
    mask = (avg_saliency > threshold).astype(np.float32)

    print(f"Saliency mask computed: shape {mask.shape}, {np.mean(mask):.2f} fraction kept")

    return mask, avg_saliency


class SaliencyGuidedLoss(tf.keras.losses.Loss):
    """
    Wrapper for saliency-guided loss (though guidance actually happens via data masking).
    This is more of a placeholder - the real saliency guidance happens in the data generator.
    """

    def __init__(self, base_loss, name="saliency_guided_loss"):
        super().__init__(name=name)
        self.base_loss = base_loss

    def call(self, y_true, y_pred):
        return self.base_loss(y_true, y_pred)
