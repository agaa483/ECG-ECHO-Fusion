import h5py
import numpy as np
import pandas as pd
import pytest

from ecg_echo_fusion.ecg.config import NUM_BINS
from ecg_echo_fusion.ecg.dataset import CODE15DatasetFinal
from ecg_echo_fusion.ecg.metrics import age_to_bin_index, compute_psnr
from ecg_echo_fusion.ecg.model import build_model
from ecg_echo_fusion.ecg.preprocessing import preprocess_ecg_optimal
from ecg_echo_fusion.ecg.saliency import apply_saliency_masking


@pytest.fixture
def dataset(tmp_path):
    """A tiny synthetic CODE-15 dataset: 300 patients with one ECG each."""
    rng = np.random.default_rng(0)
    n = 300
    with h5py.File(tmp_path / "exams_part0.hdf5", "w") as f:
        f["exam_id"] = np.arange(n)
        f["tracings"] = rng.normal(size=(n, 4096, 12)).astype(np.float32)
    meta = tmp_path / "exams.csv"
    pd.DataFrame({
        "exam_id": np.arange(n),
        "patient_id": np.arange(n) + 1000,
        "age": 16 + np.arange(n) % 70,
        "trace_file": "exams_part0.hdf5",
    }).to_csv(meta, index=False)
    return CODE15DatasetFinal(str(tmp_path), str(meta))


def test_age_bins():
    assert age_to_bin_index(16) == 0
    assert age_to_bin_index(20.9) == 0
    assert age_to_bin_index(21) == 1
    assert age_to_bin_index(120) == NUM_BINS - 1


def test_psnr_is_infinite_for_perfect_predictions():
    ages = np.array([20.0, 40.0, 60.0])
    assert compute_psnr(ages, ages) == float("inf")


@pytest.mark.parametrize("n_samples", [2000, 4096])
def test_preprocessing_returns_ten_seconds_at_100hz(n_samples):
    ecg = np.random.default_rng(0).normal(size=(n_samples, 12))
    out = preprocess_ecg_optimal(ecg)
    assert out.shape == (1000, 12)
    assert out.dtype == np.float32


def test_saliency_masking_keeps_only_salient_regions():
    mask = np.zeros((1000, 12))
    mask[:500] = 1
    out = apply_saliency_masking(np.ones((2, 1000, 12)), mask, noise_std=0, flip_prob=0)
    assert (out[:, :500] == 1).all()
    assert (out[:, 500:] == 0).all()


def test_model_output_shapes():
    age, bins = build_model()(np.zeros((2, 1000, 12), dtype=np.float32))
    assert age.shape == (2, 1)
    assert bins.shape == (2, NUM_BINS)


def test_splits_do_not_share_patients(dataset):
    train, val, test = (set(d["patient_id"]) for d in dataset.prepare_stratified_patient_splits())
    assert not (train & val or train & test or val & test)
    assert len(train | val | test) == 300


def test_generator_yields_full_batches(dataset):
    train, _, _ = dataset.prepare_stratified_patient_splits()
    dataset.compute_train_normalization_stats(train, sample_size=20)
    dataset.compute_age_weights_from_train(train)
    generator, _ = dataset.create_weighted_data_generator(train, batch_size=24)
    ecgs, labels, weights = next(generator())
    assert ecgs.shape == (24, 1000, 12)
    assert labels["age_output"].shape == weights["age_output"].shape == (24,)
