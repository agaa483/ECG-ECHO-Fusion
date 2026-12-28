import numpy as np
import torch
from torch.utils.data import DataLoader

from ecg_echo_fusion.ecg.model import build_model
from ecg_echo_fusion.fusion.data import PrecomputedFeatureDataset
from ecg_echo_fusion.fusion.models import ECGFeatureExtractor, FusionModel
from ecg_echo_fusion.fusion.train import evaluate, train_one_epoch


def test_fusion_model_predicts_one_age_per_sample():
    out = FusionModel()(torch.zeros(4, 128), torch.zeros(4, 1024))
    assert out.shape == (4,)


def test_training_step_and_evaluation():
    rng = np.random.default_rng(0)
    data = PrecomputedFeatureDataset(
        rng.normal(size=(16, 128)), rng.normal(size=(16, 1024)), rng.uniform(20, 80, 16)
    )
    loader = DataLoader(data, batch_size=8)
    model = FusionModel()
    optimizer = torch.optim.Adam(model.parameters())
    loss = train_one_epoch(model, loader, optimizer, torch.nn.MSELoss(), torch.device("cpu"))
    metrics = evaluate(model, loader, torch.device("cpu"))
    assert np.isfinite(loss)
    assert metrics["preds"].shape == (16,)


def test_ecg_extractor_reads_128_features_from_checkpoint(tmp_path):
    path = tmp_path / "ecg.h5"
    build_model().save(path)
    features = ECGFeatureExtractor(str(path)).extract(np.zeros((2, 1000, 12), dtype=np.float32))
    assert features.shape == (2, 128)
