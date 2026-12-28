"""ECG signal processing: raw 400 Hz -> [notch] -> bandpass -> 100 Hz -> normalize."""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt


def design_bandpass_sos(low_freq, high_freq, fs, order=5):
    """
    Design SOS-based bandpass filter for stable zero-phase filtering.
    Higher order = stronger baseline drift suppression.
    """
    nyquist = fs / 2.0
    low_norm = low_freq / nyquist
    high_norm = high_freq / nyquist

    sos = butter(order, [low_norm, high_norm], btype='bandpass', output='sos')
    return sos


def design_notch_sos(center_freq, fs, q_factor=30.0):
    """
    Design notch filter for power line interference removal (50/60Hz).
    Dynamic Q-factor based on sampling rate for optimal performance.
    """
    nyquist = fs / 2.0
    w0 = center_freq / nyquist

    # Safety check - avoid frequencies too close to Nyquist
    if w0 >= 0.95:
        print(f"WARNING: Notch frequency {center_freq}Hz too close to Nyquist ({nyquist}Hz)")
        return None

    b, a = iirnotch(w0=w0, Q=q_factor)
    return (b, a)


def preprocess_ecg_optimal(ecg_400, train_stats=None, apply_notch=False, fs=400.0):
    """
    Optimal ECG preprocessing pipeline - the heart of signal quality.

    Steps:
    1. Optional notch filtering (50/60Hz power line interference)
    2. SOS bandpass filter (0.5-40Hz, order=5) - removes drift and noise
    3. Downsample 400Hz → 100Hz using resample_poly (anti-aliasing built-in)
    4. Ensure exactly 1000 samples (10 seconds at 100Hz)
    5. Z-score normalization per lead using training statistics

    CRITICAL: Filter before downsampling to avoid aliasing!
    """
    ecg_working = ecg_400.copy()

    # Step 1: Optional notch filtering for power line interference
    if apply_notch:
        for freq in [50.0, 60.0]:  # European and US power line frequencies
            q_factor = max(20.0, fs / 20.0)  # Adaptive Q-factor
            notch_coeffs = design_notch_sos(freq, fs, q_factor)

            if notch_coeffs is not None:
                b, a = notch_coeffs
                for lead in range(ecg_working.shape[1]):
                    ecg_working[:, lead] = filtfilt(b, a, ecg_working[:, lead])

    # Step 2: Bandpass filter (0.5-40Hz) - removes baseline drift and high-freq noise
    sos = design_bandpass_sos(low_freq=0.5, high_freq=40.0, fs=fs, order=5)

    ecg_filtered = np.zeros_like(ecg_working)
    for lead in range(ecg_working.shape[1]):
        ecg_filtered[:, lead] = sosfiltfilt(sos, ecg_working[:, lead])

    # Step 3: Efficient downsampling using resample_poly (400Hz → 100Hz)
    downsample_factor = int(fs / 100)
    ecg_100 = resample_poly(ecg_filtered, up=1, down=downsample_factor, axis=0)

    # Step 4: Ensure exactly 1000 samples (10 seconds at 100Hz)
    if ecg_100.shape[0] != 1000:
        if ecg_100.shape[0] > 1000:
            ecg_100 = ecg_100[:1000]
        else:
            # Pad with edge values if too short
            pad_needed = 1000 - ecg_100.shape[0]
            ecg_100 = np.pad(ecg_100, ((0, pad_needed), (0, 0)), mode='edge')

    # Step 5: Z-score normalization per lead using training statistics
    if train_stats is not None:
        mean = train_stats['mean']
        std = train_stats['std']
        ecg_normalized = (ecg_100 - mean) / std
    else:
        ecg_normalized = ecg_100

    return ecg_normalized.astype(np.float32)
